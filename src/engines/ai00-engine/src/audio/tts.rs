//! Qwen3-TTS native server (talker + predictor + assets + code2wav), mirroring the desk `TtsEngine`.
//!
//! `POST /v1/tts` takes a JSON request (`text`, optional `instruct`, `voice` payload from a preset speaker file,
//! sampler params and `stream`) and returns raw little-endian f32 24 kHz mono PCM (chunked when `stream=true`).

use super::code2wav::{C2wState, Code2Wav, Code2WavDev};
use super::http::{read_request, respond, respond_error, respond_json};
use super::llm::TextLlm;
use super::f32_vec;
use crate::backend::{Backend, Buf, GpuTensor};
use crate::gguf::Gguf;
use crate::ops::Sampler;
use crate::quant::GgmlType;
use crate::weights::Tensor;
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};

const PAD: i32 = 2148;
const BOS: i32 = 2149;
const EOS: i32 = 2150;
const BOS_TOKEN: usize = 151672;
const EOS_TOKEN: usize = 151673;
const THINK: i32 = 2154;
const THINK_BOS: i32 = 2156;
const THINK_EOS: i32 = 2157;
const TEXT_AUDIO_MARKER: usize = 151671;
const LANG_EN: usize = 2055;
const MAX_STEPS: usize = 512;
const MIN_NEW_TOKENS: usize = 2;
const MAX_REPEATED_FRAMES: usize = 5;
const ACOUSTIC_STUCK_WINDOW_FRAMES: usize = 8;
const ACOUSTIC_STUCK_COLUMNS_THRESHOLD: usize = 8;
const MAX_REPEATED_SEMANTIC_FRAMES: usize = 12;
const SEMANTIC_WINDOW_FRAMES: usize = 20;
const SEMANTIC_MIN_DISTINCT: usize = 3;

pub struct TtsOptions {
    pub addr: String,
    pub model_dir: PathBuf,
    pub quant: String,
    pub gpu: bool,
    pub ctx: usize,
}

#[derive(Deserialize, Default)]
struct VoiceReq {
    #[serde(default)]
    ref_text: String,
    #[serde(default)]
    audio_codes: Vec<i32>,
    #[serde(default)]
    speaker_embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct TtsRequest {
    text: String,
    #[serde(default)]
    instruct: Option<String>,
    #[serde(default)]
    voice: VoiceReq,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    sub_seed: Option<u64>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    penalty_last_n: Option<i32>,
    #[serde(default)]
    stream: bool,
}

struct Assets {
    /// Leaked asset GGUF (the GPU text embedding table uploads a view of its `text_embd` bytes).
    g: &'static Gguf,
    tts_pad: Vec<f32>,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    codec: Vec<Vec<f32>>,
    text: Vec<f32>,
}

fn flat_tensor(g: &Gguf, name: &str, expect_len: usize) -> Result<Vec<f32>> {
    let v = f32_vec(g, name).with_context(|| format!("assets: cannot read {name}"))?;
    ensure!(v.len() >= expect_len, "assets: {name} has {} values, need {expect_len}", v.len());
    Ok(v)
}

impl Assets {
    fn load(path: &Path) -> Result<Self> {
        let g: &'static Gguf = Box::leak(Box::new(Gguf::open(path).with_context(|| format!("opening assets {}", path.display()))?));
        let proj_w = flat_tensor(g, "proj.weight", 1024 * 2048)?;
        let proj_b = flat_tensor(g, "proj.bias", 1024)?;
        let text = flat_tensor(g, "text_embd", 151936 * 2048)?;
        let mut codec = Vec::with_capacity(16);
        codec.push(flat_tensor(g, "codec_embd.0", 3072 * 2048)?);
        for q in 1..16 {
            codec.push(flat_tensor(g, &format!("codec_embd.{q}"), 2048 * 2048)?);
        }
        let tts_pad = text[TEXT_AUDIO_MARKER * 2048..(TEXT_AUDIO_MARKER + 1) * 2048].to_vec();
        Ok(Self { g, tts_pad, proj_w, proj_b, codec, text })
    }

    fn text_emb(&self, id: usize) -> Vec<f32> {
        if id * 2048 + 2048 <= self.text.len() {
            self.text[id * 2048..(id + 1) * 2048].to_vec()
        } else {
            let mut r = vec![0f32; 2048];
            for (i, v) in r.iter_mut().enumerate() {
                *v = ((id * 17 + i) as f32 % 2.0) - 1.0;
            }
            r
        }
    }

    fn codec_emb(&self, q: usize, code: i32) -> Vec<f32> {
        if q < self.codec.len() {
            let emb = &self.codec[q];
            let start = code.max(0) as usize * 2048;
            if start + 2048 <= emb.len() {
                return emb[start..start + 2048].to_vec();
            }
        }
        vec![0f32; 2048]
    }

    /// `y[o] = bias[o] + sum_i W[o][i] * x[i]` (`W` is `[1024][2048]` row-major).
    fn project(&self, x2048: &[f32]) -> Vec<f32> {
        let n_out = self.proj_b.len().min(1024);
        let mut out = vec![0f32; n_out];
        crate::weights::sgemm_nt(&x2048[..2048], &self.proj_w[..n_out * 2048], &mut out, 1, n_out, 2048, n_out, 1.0);
        for (o, v) in out.iter_mut().enumerate() {
            *v += self.proj_b[o];
        }
        out
    }

    fn codec_emb_1024(&self, q: usize, code: i32) -> Vec<f32> {
        self.project(&self.codec_emb(q, code))
    }
}

fn encode(hf: &tokenizers::Tokenizer, s: &str) -> Result<Vec<u32>> {
    let enc = hf.encode(s, false).map_err(|e| anyhow::anyhow!("TTS tokenizer: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn find_quant_file(dir: &Path, quant: &str, name: &str) -> Result<PathBuf> {
    let ql = quant.to_ascii_lowercase();
    let alias = match ql.as_str() {
        "q4km" | "q4_k_m" => "q4_k_m",
        "q5km" | "q5_k_m" => "q5_k_m",
        "q8_0" => "q8_0",
        _ => ql.as_str(),
    };
    let cands = [
        dir.join(format!("gguf_{alias}")).join(name),
        dir.join(format!("gguf_{}", alias.to_uppercase())).join(name),
        dir.join("gguf").join(name),
        dir.join(name),
    ];
    cands.iter().find(|p| p.is_file()).cloned().with_context(|| format!("TTS model file {name} not found under {}", dir.display()))
}

fn find_mmproj(dir: &Path) -> Result<PathBuf> {
    for sub in ["mtmd", "", "mmproj"] {
        let d = if sub.is_empty() { dir.to_path_buf() } else { dir.join(sub) };
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                let p = e.path();
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if p.is_file() && n.ends_with(".gguf") && (n.contains("Qwen3-TTS") || n.contains("qwen3-tts") || n.starts_with("mmproj")) {
                    return Ok(p);
                }
            }
        }
    }
    bail!("TTS mmproj (qwen3tts_gen) not found under {}", dir.display())
}

fn add_block(assets: &Assets, hf: &tokenizers::Tokenizer, text: &str, voice: &VoiceReq, instruct: Option<&str>, clone_body: Option<Vec<Vec<f32>>>) -> Result<Vec<Vec<f32>>> {
    let text_ids = encode(hf, text)?;
    ensure!(!text_ids.is_empty(), "text is empty or contains only unsupported characters");
    let marker = assets.text_emb(TEXT_AUDIO_MARKER);
    let mut embeds: Vec<Vec<f32>> = Vec::new();
    if let Some(ins) = instruct.map(str::trim).filter(|s| !s.is_empty()) {
        for id in [151644usize, 872, 198] {
            embeds.push(assets.text_emb(id));
        }
        for id in encode(hf, ins)? {
            embeds.push(assets.text_emb(id as usize));
        }
        for id in [151645usize, 198] {
            embeds.push(assets.text_emb(id));
        }
    }
    for id in [151644usize, 77091, 198] {
        embeds.push(assets.text_emb(id));
    }
    for cid in [THINK, THINK_BOS, LANG_EN as i32, THINK_EOS] {
        let e = assets.codec_emb(0, cid);
        embeds.push(marker.iter().zip(&e).map(|(a, b)| a + b).collect());
    }
    ensure!(voice.speaker_embedding.len() >= 2048, "voice.speaker_embedding must have 2048 values");
    let se = &voice.speaker_embedding[..2048];
    embeds.push(marker.iter().zip(se).map(|(a, b)| a + b).collect());

    if let Some(body) = clone_body {
        embeds.extend(body);
    } else {
        let text_pool_ids = text_ids;
        let pad_0 = assets.codec_emb(0, PAD);
        let add_pad = |id: usize| -> Vec<f32> { assets.text_emb(id).iter().zip(&pad_0).map(|(a, b)| a + b).collect() };
        embeds.push(add_pad(BOS_TOKEN));
        for &id in &text_pool_ids {
            embeds.push(add_pad(id as usize));
        }
        embeds.push(add_pad(EOS_TOKEN));
        let bos_e = assets.codec_emb(0, BOS);
        embeds.push(marker.iter().zip(&bos_e).map(|(a, b)| a + b).collect());
    }
    Ok(embeds)
}

fn build_prompt(assets: &Assets, hf: &tokenizers::Tokenizer, text: &str, voice: &VoiceReq, instruct: Option<&str>) -> Result<Vec<Vec<f32>>> {
    if voice.audio_codes.is_empty() {
        return add_block(assets, hf, text, voice, instruct, None);
    }
    let text_ids = encode(hf, text)?;
    ensure!(!text_ids.is_empty(), "text is empty or contains only unsupported characters");
    let ref_ids = encode(hf, &voice.ref_text)?;
    let mut text_pool_ids: Vec<u32> = ref_ids;
    text_pool_ids.extend(text_ids);
    text_pool_ids.push(EOS_TOKEN as u32);
    let text_pool: Vec<Vec<f32>> = text_pool_ids.iter().map(|&id| assets.text_emb(id as usize)).collect();
    let mut audio_pool: Vec<Vec<f32>> = vec![assets.codec_emb(0, BOS)];
    let n_steps = voice.audio_codes.len() / 16;
    for step in 0..n_steps {
        let mut sum = vec![0f32; 2048];
        for q in 0..16 {
            let e = assets.codec_emb(q, voice.audio_codes[step * 16 + q]);
            for i in 0..2048 {
                sum[i] += e[i];
            }
        }
        audio_pool.push(sum);
    }
    let max_len = text_pool.len().max(audio_pool.len());
    let mut body = Vec::with_capacity(max_len);
    for i in 0..max_len {
        let tv = text_pool.get(i).unwrap_or(&assets.tts_pad);
        let av = audio_pool.get(i).unwrap_or(&assets.tts_pad);
        body.push(tv.iter().zip(av).map(|(a, b)| a + b).collect());
    }
    add_block(assets, hf, text, voice, instruct, Some(body))
}

#[derive(Default)]
struct PlanBuilder {
    plan: Vec<[i32; 4]>,
    map: std::collections::HashMap<usize, u32>,
    unique: Vec<u32>,
}

impl PlanBuilder {
    /// Slot 0 is the tts_pad/marker row (`text_embd[TEXT_AUDIO_MARKER]`); every other text token gets its own slot.
    fn slot(&mut self, id: usize) -> i32 {
        if id == TEXT_AUDIO_MARKER {
            return 0;
        }
        if let Some(&s) = self.map.get(&id) {
            return s as i32;
        }
        self.unique.push(id as u32);
        let s = self.unique.len() as u32;
        self.map.insert(id, s);
        s as i32
    }

    /// A pure text row (no audio component): audio kind 4.
    fn push_text(&mut self, id: usize) {
        self.push_row(Some(id), 4, 0);
    }

    fn push_row(&mut self, text: Option<usize>, kind: i32, arg: i32) {
        let s = text.map_or(0, |id| self.slot(id));
        self.plan.push([s, kind, arg, 0]);
    }
}

/// Plan for the GPU prompt builder; mirrors `build_prompt` row by row.
fn add_block_plan(pb: &mut PlanBuilder, hf: &tokenizers::Tokenizer, text: &str, voice: &VoiceReq, instruct: Option<&str>, voice_body: Option<(&[u32], usize)>) -> Result<()> {
    let text_ids = encode(hf, text)?;
    ensure!(!text_ids.is_empty(), "text is empty or contains only unsupported characters");
    if let Some(ins) = instruct.map(str::trim).filter(|s| !s.is_empty()) {
        for id in [151644usize, 872, 198] {
            pb.push_text(id);
        }
        for id in encode(hf, ins)? {
            pb.push_text(id as usize);
        }
        for id in [151645usize, 198] {
            pb.push_text(id);
        }
    }
    for id in [151644usize, 77091, 198] {
        pb.push_text(id);
    }
    for cid in [THINK, THINK_BOS, LANG_EN as i32, THINK_EOS] {
        pb.push_row(None, 1, cid);
    }
    ensure!(voice.speaker_embedding.len() >= 2048, "voice.speaker_embedding must have 2048 values");
    pb.push_row(None, 3, 0);
    if let Some((text_pool_ids, n_steps)) = voice_body {
        let max_len = text_pool_ids.len().max(1 + n_steps);
        for i in 0..max_len {
            let tid = text_pool_ids.get(i).map(|&id| id as usize);
            let (kind, arg) = if i == 0 {
                (1, BOS)
            } else if i <= n_steps {
                (2, (i - 1) as i32)
            } else {
                (0, 0)
            };
            pb.push_row(tid, kind, arg);
        }
    } else {
        pb.push_row(Some(BOS_TOKEN), 1, PAD);
        for &id in &text_ids {
            pb.push_row(Some(id as usize), 1, PAD);
        }
        pb.push_row(Some(EOS_TOKEN), 1, PAD);
        pb.push_row(None, 1, BOS);
    }
    Ok(())
}

fn build_prompt_plan(hf: &tokenizers::Tokenizer, text: &str, voice: &VoiceReq, instruct: Option<&str>) -> Result<(Vec<[i32; 4]>, Vec<u32>)> {
    let mut pb = PlanBuilder::default();
    if voice.audio_codes.is_empty() {
        add_block_plan(&mut pb, hf, text, voice, instruct, None)?;
        return Ok((pb.plan, pb.unique));
    }
    let text_ids = encode(hf, text)?;
    ensure!(!text_ids.is_empty(), "text is empty or contains only unsupported characters");
    let mut text_pool_ids = encode(hf, &voice.ref_text)?;
    text_pool_ids.extend(text_ids);
    text_pool_ids.push(EOS_TOKEN as u32);
    let n_steps = voice.audio_codes.len() / 16;
    add_block_plan(&mut pb, hf, text, voice, instruct, Some((&text_pool_ids, n_steps)))?;
    Ok((pb.plan, pb.unique))
}

/// Device-resident Qwen3-TTS talker prompt builder: text `text_embd` table (Q8_0), codec table pointers, the text
/// rows needed by one request, the plan, voice codes, speaker row and the assembled prompt buffer.
struct TtsPromptGpu {
    text_emb: GpuTensor,
    codec_ptrs: Buf,
    prompt_buf: Buf,
    compact_buf: Buf,
    plan_buf: Buf,
    voice_buf: Buf,
    speaker_buf: Buf,
    max_rows: usize,
}

impl TtsPromptGpu {
    fn build(be: &dyn Backend, assets: &Assets, codec: &[GpuTensor], ctx: usize) -> Result<Self> {
        ensure!(ctx > 1 && codec.len() == 16, "tts prompt GPU: bad shape");
        let raw = super::tensor(assets.g, "text_embd").context("tts assets: text_embd")?;
        let total = raw.cols * raw.rows;
        ensure!(total % 2048 == 0 && total / 2048 > TEXT_AUDIO_MARKER, "tts assets: text_embd shape");
        // The assets file stores a flat PyTorch row-major stream; 2048-wide rows keep the Q8_0 blocks aligned.
        let rows = total / 2048;
        let text_t = Tensor { ty: raw.ty, cols: 2048, rows, data: raw.data, scale: raw.scale };
        let text_emb = be.upload(&text_t).context("tts: upload text_embd")?;
        ensure!(text_emb.cols == 2048 && text_emb.rows == rows, "tts: text_embd layout");
        let ptrs: Vec<u64> = codec.iter().map(|t| t.ptr).collect();
        let codec_ptrs = be.alloc(ptrs.len() * 8)?;
        // SAFETY: u64 has no padding; hosts are little-endian.
        let pbytes = unsafe { std::slice::from_raw_parts(ptrs.as_ptr().cast::<u8>(), ptrs.len() * 8) };
        be.htod(pbytes, &codec_ptrs, 0)?;
        let max_rows = ctx;
        let prompt_buf = be.alloc(max_rows * 2048 * 4)?;
        let compact_buf = be.alloc(max_rows * 2048 * 4)?;
        let plan_buf = be.alloc(max_rows * 16)?;
        let voice_buf = be.alloc(max_rows * 16 * 4)?;
        let speaker_buf = be.alloc(2048 * 4)?;
        // compact row 0 is the tts_pad / marker row.
        be.dequant(&text_emb.row_view(TEXT_AUDIO_MARKER), 1, compact_buf.addr())?;
        Ok(Self { text_emb, codec_ptrs, prompt_buf, compact_buf, plan_buf, voice_buf, speaker_buf, max_rows })
    }

    /// Queue the prompt assembly for `req` on the backend's stream and return the prompt row count.
    fn prepare_prompt(&self, be: &dyn Backend, hf: &tokenizers::Tokenizer, req: &TtsRequest) -> Result<usize> {
        let (plan, unique) = build_prompt_plan(hf, &req.text, &req.voice, req.instruct.as_deref())?;
        let rows = plan.len();
        ensure!(rows > 0, "empty TTS prompt");
        ensure!(rows <= self.max_rows && unique.len() < self.max_rows, "TTS prompt too long: {rows} tokens (ctx {})", self.max_rows);
        ensure!(req.voice.speaker_embedding.len() >= 2048, "voice.speaker_embedding must have 2048 values");
        let flat: Vec<i32> = plan.iter().flatten().copied().collect();
        be.put(&flat, &self.plan_buf, 0)?;
        be.put(&req.voice.speaker_embedding[..2048], &self.speaker_buf, 0)?;
        let n_steps = req.voice.audio_codes.len() / 16;
        if n_steps > 0 {
            ensure!(n_steps <= self.max_rows, "voice audio_codes too long");
            be.put(&req.voice.audio_codes[..n_steps * 16], &self.voice_buf, 0)?;
        }
        for (i, &tok) in unique.iter().enumerate() {
            let row = i + 1;
            let id = tok as usize;
            if id < self.text_emb.rows {
                be.dequant(&self.text_emb.row_view(id), 1, self.compact_buf.addr() + (row * 2048 * 4) as u64)?;
            } else {
                let fake: Vec<f32> = (0..2048).map(|j| ((id * 17 + j) as f32 % 2.0) - 1.0).collect();
                be.put(&fake, &self.compact_buf, row * 2048)?;
            }
        }
        be.tts_prompt_embed(self.compact_buf.addr(), self.plan_buf.addr(), rows, 2048, self.voice_buf.addr(), self.codec_ptrs.addr(), 3072, 2048, self.speaker_buf.addr(), self.prompt_buf.addr())?;
        Ok(rows)
    }
}

pub struct TtsServer {
    assets: Assets,
    tokenizer: tokenizers::Tokenizer,
    talker: TextLlm,
    predictor: TextLlm,
    c2w: Code2Wav,
    c2w_state: C2wState,
    ctx: usize,
    /// Device-resident embeddings/projection/scratch; `None` keeps the host-embedding path.
    dev: Option<TtsDev>,
    /// GPU code2wav decoder; `None` keeps the CPU decoder.
    c2w_dev: Option<Code2WavDev>,
    /// Streaming decode window schedule in frames: the first packets use small windows so audio starts early,
    /// then 72-frame windows amortize the decoder's fixed cost. `STRATA_TTS_FIRST_WINDOW=N` overrides the schedule
    /// with `[N, 72, 72, ...]` (72 keeps the old always-72 framing).
    window_schedule: Vec<usize>,
    win_idx: usize,
    pub name: String,
}

/// Device-resident TTS generation assets and scratch: codec embedding tables, the output projection, tts_pad and the
/// buffers for hidden normalization, codec row gathers, predictor inputs and talker feedback. With it, per-frame
/// embeddings and hidden states stay in VRAM (only the sampled token ids come back to the CPU).
struct TtsDev {
    be_t: Box<dyn Backend>,
    be_p: Box<dyn Backend>,
    proj: GpuTensor,
    proj_b: Buf,
    codec: Vec<GpuTensor>,
    tts_pad: Buf,
    talker_norm_w: Buf,
    hidden_norm: Buf,
    tmp: Buf,
    feedback: Buf,
    pred_in: Buf,
    /// Device token ids of the predictor's 15 codebooks, written by the GPU sampling chain without host waits.
    pred_codes: Buf,
    /// GPU talker prompt builder; `None` falls back to the host prompt path.
    prompt: Option<TtsPromptGpu>,
}

impl TtsDev {
    fn build(talker: &TextLlm, predictor: &TextLlm, assets: &Assets, ctx: usize) -> Result<Option<Self>> {
        if !(talker.device_embeds_ok() && predictor.device_embeds_ok()) {
            return Ok(None);
        }
        let (Some(tb), Some(pb)) = (talker.gpu_backend(), predictor.gpu_backend()) else {
            return Ok(None);
        };
        let (Ok(be_t), Ok(be_p)) = (tb.share(), pb.share()) else {
            return Ok(None);
        };
        fn upload(be: &dyn Backend, v: &[f32], rows: usize, cols: usize) -> Result<GpuTensor> {
            ensure!(v.len() >= rows * cols, "tts upload: {} values < {rows}x{cols}", v.len());
            let v = &v[..rows * cols];
            let buf = be.alloc(rows * cols * 4)?;
            // SAFETY: f32 has no padding; hosts are little-endian.
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
            be.htod(bytes, &buf, 0)?;
            Ok(GpuTensor::new(GgmlType::F32, rows, cols, buf))
        }
        fn upload_buf(be: &dyn Backend, v: &[f32]) -> Result<Buf> {
            let buf = be.alloc(v.len() * 4)?;
            // SAFETY: f32 has no padding; hosts are little-endian.
            let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
            be.htod(bytes, &buf, 0)?;
            Ok(buf)
        }
        let proj = upload(be_t.as_ref(), &assets.proj_w, 1024, 2048)?;
        let proj_b = upload_buf(be_t.as_ref(), &assets.proj_b[..1024])?;
        let mut codec = Vec::with_capacity(16);
        codec.push(upload(be_t.as_ref(), &assets.codec[0], 3072, 2048)?);
        for q in 1..16 {
            codec.push(upload(be_t.as_ref(), &assets.codec[q], 2048, 2048)?);
        }
        let tts_pad = upload_buf(be_t.as_ref(), &assets.tts_pad[..2048])?;
        let talker_norm_w = upload_buf(be_t.as_ref(), talker.out_norm())?;
        let hidden_norm = be_t.alloc(2048 * 4)?;
        let tmp = be_t.alloc(2048 * 4)?;
        let feedback = be_t.alloc(2048 * 4)?;
        let pred_in = be_t.alloc(2 * 1024 * 4)?;
        let pred_codes = be_t.alloc(16 * 4)?;
        let prompt = match TtsPromptGpu::build(be_t.as_ref(), assets, &codec, ctx) {
            Ok(p) => Some(p),
            Err(e) => {
                crate::say!("TTS prompt on GPU unavailable ({e:#}); keeping the host prompt");
                None
            }
        };
        be_t.sync()?;
        let codec_mib = (3072 + 15 * 2048) * 2048 * 4 / (1 << 20);
        crate::say!("TTS device assets uploaded: codec={codec_mib} MiB, proj={} MiB, prompt_gpu={}", 1024 * 2048 * 4 / (1 << 20), prompt.is_some());
        Ok(Some(Self { be_t, be_p, proj, proj_b, codec, tts_pad, talker_norm_w, hidden_norm, tmp, feedback, pred_in, pred_codes, prompt }))
    }

    /// Gather codec row for codebook `q` using a token id stored in device buffer `codes` at byte offset `code_off`
    /// (out-of-range codes give zeros, like `Assets::codec_emb`); no host round trip.
    fn gather_codec_codeid(&self, be: &dyn Backend, q: usize, codes: &Buf, code_off: usize, dst: &Buf) -> Result<()> {
        let table = &self.codec[q];
        be.gather_row_by_code(table.ptr, table.rows, codes.addr() + code_off as u64, dst.addr(), table.cols)
    }

    /// Gather codec row `code` of codebook `q` into `dst[..2048]` (zeros when out of range, like `Assets::codec_emb`).
    fn gather_codec(&self, be: &dyn Backend, q: usize, code: i32, dst: &Buf) -> Result<()> {
        let table = &self.codec[q];
        if code >= 0 && (code as usize) < table.rows {
            be.dequant(&table.row_view(code as usize), 1, dst.addr())?;
        } else {
            be.memset(dst)?;
        }
        Ok(())
    }

    /// `dst[..1024] = proj * src + proj_b` (all buffers on the device).
    fn project(&self, be: &dyn Backend, src: &Buf, dst_addr: u64) -> Result<()> {
        be.gemv(&self.proj, src.addr(), dst_addr)?;
        be.bias_add(dst_addr, self.proj_b.addr(), 1, 1024)
    }
}

impl TtsServer {
    pub fn load(opts: &TtsOptions) -> Result<Self> {
        let talker_path = find_quant_file(&opts.model_dir, &opts.quant, "qwen3_tts_talker.gguf")?;
        let predictor_path = find_quant_file(&opts.model_dir, &opts.quant, "qwen3_tts_predictor.gguf")?;
        let assets_path = find_quant_file(&opts.model_dir, &opts.quant, "qwen3_assets.gguf")?;
        let mmproj_path = find_mmproj(&opts.model_dir)?;
        let tok_path = [
            opts.model_dir.join("tokenizer").join("tokenizer.json"),
            opts.model_dir.join("tokenizer.json"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .with_context(|| format!("TTS tokenizer.json not found under {}", opts.model_dir.display()))?;
        crate::say!(
            "loading TTS: talker={} predictor={} assets={} mmproj={}",
            talker_path.display(),
            predictor_path.display(),
            assets_path.display(),
            mmproj_path.display()
        );
        let assets = Assets::load(&assets_path)?;
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| anyhow::anyhow!("loading {}: {e}", tok_path.display()))?;
        let tg: &'static Gguf = Box::leak(Box::new(Gguf::open(&talker_path).with_context(|| format!("opening {}", talker_path.display()))?));
        let pg: &'static Gguf = Box::leak(Box::new(Gguf::open(&predictor_path).with_context(|| format!("opening {}", predictor_path.display()))?));
        let ctx = opts.ctx.max(2048);
        let talker = TextLlm::load(tg, opts.gpu, ctx, 2048)?;
        let mut predictor = TextLlm::load(pg, opts.gpu, 512, 256)?;
        crate::say!(
            "TTS talker/predictor loaded (gpu={}/{}, sampling={}/{})",
            talker.is_gpu(),
            predictor.is_gpu(),
            if talker.sampling_on_gpu() { "gpu" } else { "cpu" },
            if predictor.sampling_on_gpu() { "gpu" } else { "cpu" }
        );
        let c2w = Code2Wav::open(&mmproj_path)?;
        let c2w_state = C2wState::new(&c2w);
        crate::say!("TTS code2wav loaded");
        let dev = match TtsDev::build(&talker, &predictor, &assets, ctx) {
            Ok(d) => d,
            Err(e) => {
                crate::say!("TTS device assets unavailable ({e:#}); keeping host embeddings");
                None
            }
        };
        crate::say!("TTS on-GPU embeddings/hidden: {}", dev.is_some());
        if dev.is_some() {
            match predictor.enable_head_slice(2048) {
                Ok(()) => crate::say!("TTS predictor head slice: 2048 rows/step"),
                Err(e) => crate::say!("TTS predictor head slice unavailable ({e:#}); keeping the full head"),
            }
        }
        let force_c2w_cpu = std::env::var_os("STRATA_C2W_CPU").is_some_and(|v| v != "0");
        let c2w_dev = if force_c2w_cpu {
            None
        } else {
            match dev.as_ref() {
                Some(d) => match d.be_p.share().and_then(|be| Code2WavDev::build(&c2w, be)) {
                    Ok(g) => Some(g),
                    Err(e) => {
                        crate::say!("TTS code2wav GPU unavailable ({e:#}); keeping the CPU decoder");
                        None
                    }
                },
                None => None,
            }
        };
        crate::say!("TTS on-GPU code2wav: {}", c2w_dev.is_some());
        let window_schedule = match std::env::var("STRATA_TTS_FIRST_WINDOW").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(n) => vec![n.clamp(1, 72)],
            None => vec![8, 16, 32],
        };
        Ok(Self {
            assets,
            tokenizer,
            talker,
            predictor,
            c2w,
            c2w_state,
            ctx,
            dev,
            c2w_dev,
            window_schedule,
            win_idx: 0,
            name: "qwen3-tts".to_string(),
        })
    }

    fn decode_windows<F: FnMut(&[f32]) -> Result<()>>(&mut self, all_codes: &[i32], decoded_frames: &mut usize, flush_tail: bool, out_audio: &mut Vec<f32>, emit: &mut F) -> Result<()> {
        let total_frames = all_codes.len() / 16;
        loop {
            let avail = total_frames - *decoded_frames;
            let want = self.window_schedule.get(self.win_idx).copied().unwrap_or(72);
            let take = if avail >= want { want } else if flush_tail && avail > 0 { avail } else { 0 };
            if take == 0 {
                break;
            }
            self.win_idx += 1;
            let start = *decoded_frames * 16;
            let samples = if let Some(g) = self.c2w_dev.as_mut() {
                g.decode_window(&all_codes[start..start + take * 16], take)?
            } else {
                self.c2w.decode_window(&mut self.c2w_state, &all_codes[start..start + take * 16], take)?
            };
            emit(&samples)?;
            out_audio.extend_from_slice(&samples);
            *decoded_frames += take;
        }
        Ok(())
    }

    fn synthesize<F: FnMut(&[f32]) -> Result<()>>(&mut self, req: &TtsRequest, mut emit: F) -> Result<Vec<f32>> {
        let t_syn = std::time::Instant::now();
        // The talker prompt is assembled on the GPU from the device text/codec tables unless unavailable or the
        // host prompt path is forced for A/B checks.
        let gpu_prompt = self.dev.as_ref().and_then(|d| d.prompt.as_ref()).is_some()
            && std::env::var_os("STRATA_TTS_CPU_PROMPT").is_none_or(|v| v == "0");
        let mut prompt: Vec<Vec<f32>> = Vec::new();
        let n_prompt = if gpu_prompt {
            let dev = self.dev.as_ref().unwrap();
            dev.prompt.as_ref().unwrap().prepare_prompt(dev.be_t.as_ref(), &self.tokenizer, req)?
        } else {
            prompt = build_prompt(&self.assets, &self.tokenizer, &req.text, &req.voice, req.instruct.as_deref())?;
            prompt.len()
        };
        let prompt_time = t_syn.elapsed();
        ensure!(n_prompt > 0, "empty TTS prompt");
        ensure!(n_prompt < self.ctx, "TTS prompt too long: {n_prompt} tokens (ctx {})", self.ctx);
        let ids = vec![0u32; n_prompt];
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
        });
        let pred_seed = req.sub_seed.unwrap_or(seed);
        let mut ts = Sampler::greedy();
        ts.temp = req.temperature.unwrap_or(0.9);
        ts.top_k = req.top_k.unwrap_or(50);
        ts.top_p = req.top_p.unwrap_or(1.0);
        ts.min_p = req.min_p.unwrap_or(0.0);
        ts.repeat = req.repeat_penalty.unwrap_or(1.05);
        ts.frequency = req.frequency_penalty.unwrap_or(0.0);
        ts.presence = req.presence_penalty.unwrap_or(0.0);
        ts.last_n = req.penalty_last_n.unwrap_or(128);
        ts.rng = crate::ops::seed(Some(seed));
        let mut ps = Sampler::greedy();
        ps.temp = 0.5;
        ps.top_k = 50;
        ps.top_p = 1.0;
        ps.min_p = 0.0;
        ps.repeat = 1.0;
        ps.frequency = 0.0;
        ps.presence = 0.0;
        ps.last_n = 0;
        ps.rng = crate::ops::seed(Some(pred_seed));
        let mut talk_smp = self.talker.audio_sampler(ts, 0, 2048, -1)?;
        let mut pred_smp = self.predictor.audio_sampler(ps, 0, 2048, -1)?;

        let dev_mode = self.dev.is_some();
        // The predictor's 2-row prefill runs as one batched forward unless disabled for A/B checks.
        let batch_pred = std::env::var_os("STRATA_TTS_NO_PREFILL_BATCH").is_none_or(|v| v == "0");
        self.talker.reset()?;
        let t_pre = std::time::Instant::now();
        let (mut next_code, mut hidden) = if gpu_prompt {
            let dev = self.dev.as_ref().unwrap();
            let pg = dev.prompt.as_ref().unwrap();
            self.talker.prefill_embeds_dev_next(&pg.prompt_buf, 0, &ids, &mut talk_smp, false)?
        } else {
            self.talker.prefill_embeds_next(&prompt, &ids, &mut talk_smp, !dev_mode)?
        };
        let prefill_time = t_pre.elapsed();
        self.c2w_state.reset(&self.c2w);
        if let Some(g) = self.c2w_dev.as_mut() { g.reset()?; }
        self.win_idx = 0;
        let t_gen = std::time::Instant::now();
        let mut dec_loop = std::time::Duration::ZERO;
        let mut pred_time = std::time::Duration::ZERO;
        let mut talk_time = std::time::Duration::ZERO;
        let mut all_codes: Vec<i32> = Vec::new();
        let mut talker_history: Vec<i32> = Vec::new();
        let mut decoded_frames = 0usize;
        let mut out_audio: Vec<f32> = Vec::new();
        let mut previous_acoustic: Option<Vec<i32>> = None;
        let mut consecutive_repeated = 0usize;
        let mut acoustic_history: Vec<Vec<i32>> = Vec::new();
        let mut previous_semantic: Option<i32> = None;
        let mut consecutive_semantic = 0usize;

        for step in 0..MAX_STEPS {
            let code0 = next_code as i32;
            talker_history.push(code0);
            if code0 == EOS || code0 == 151673 {
                break;
            }
            if previous_semantic == Some(code0) {
                consecutive_semantic += 1;
            } else {
                previous_semantic = Some(code0);
                consecutive_semantic = 1;
            }
            let window_stuck = if talker_history.len() >= SEMANTIC_WINDOW_FRAMES {
                let start = talker_history.len() - SEMANTIC_WINDOW_FRAMES;
                let mut distinct: Vec<i32> = talker_history[start..].to_vec();
                distinct.sort_unstable();
                distinct.dedup();
                distinct.len() < SEMANTIC_MIN_DISTINCT
            } else {
                false
            };
            if consecutive_semantic >= MAX_REPEATED_SEMANTIC_FRAMES || window_stuck {
                crate::say!("TTS semantic loop at step {step}");
                break;
            }
            all_codes.push(code0);

            // Predictor: [proj(talker hidden), codec(0, code0)] -> 15 acoustic codebooks.
            let t_pred = std::time::Instant::now();
            let mut step_embeds: Vec<Vec<f32>> = Vec::new();
            let mut acoustic: Vec<i32> = Vec::with_capacity(15);
            let chain = self.dev.is_some() && self.predictor.head_sliced() && batch_pred;
            if chain {
                let dev = self.dev.as_ref().unwrap();
                // Hidden stays in VRAM: normalize and project there, gather codec(0, code0) there, and start the
                // device talker feedback buffer with tts_pad + codec(0, code0).
                self.talker.hidden_normed_into(&dev.talker_norm_w, &dev.hidden_norm)?;
                dev.be_t.gemv(&dev.proj, dev.hidden_norm.addr(), dev.pred_in.addr())?;
                dev.be_t.bias_add(dev.pred_in.addr(), dev.proj_b.addr(), 1, 1024)?;
                dev.gather_codec(dev.be_t.as_ref(), 0, code0, &dev.tmp)?;
                dev.project(dev.be_t.as_ref(), &dev.tmp, dev.pred_in.addr() + 1024 * 4)?;
                dev.be_t.dtod(&dev.tts_pad, 0, &dev.feedback, 0, 2048 * 4)?;
                dev.be_t.add(dev.feedback.addr(), dev.tmp.addr(), 2048)?;
                dev.be_t.sync()?; // `pred_in` is read on the predictor's stream
                self.predictor.reset()?;
                self.predictor.set_head_slice(0)?;
                // Whole codebook chain queued on the predictor stream: the 2-row prefill samples row 1 into
                // pred_codes[0], then each step gathers codec row by the device code id, projects, runs one forward
                // and samples into pred_codes[q-1]. No host wait or host embedding/hidden copy between steps.
                pred_smp.set_window(2048, 2048, -1);
                self.predictor.forward_dev2(&dev.pred_in, 0)?;
                self.predictor.sample_dev_into(&mut pred_smp, 2048, 2048, -1, &dev.pred_codes, 0)?;
                pred_smp.set_window(0, 2048, -1);
                for q in 1..15 {
                    dev.gather_codec_codeid(dev.be_p.as_ref(), q, &dev.pred_codes, (q - 1) * 4, &dev.tmp)?;
                    dev.be_p.add(dev.feedback.addr(), dev.tmp.addr(), 2048)?;
                    dev.project(dev.be_p.as_ref(), &dev.tmp, dev.pred_in.addr())?;
                    self.predictor.set_head_slice(q * 2048)?;
                    self.predictor.forward_dev_step(&dev.pred_in, 0, 0)?;
                    self.predictor.sample_dev_into(&mut pred_smp, 0, 2048, -1, &dev.pred_codes, q * 4)?;
                }
                dev.gather_codec_codeid(dev.be_p.as_ref(), 15, &dev.pred_codes, 14 * 4, &dev.tmp)?;
                dev.be_p.add(dev.feedback.addr(), dev.tmp.addr(), 2048)?;
                dev.be_p.sync()?;
                let codes: Vec<i32> = dev.be_p.get::<i32>(&dev.pred_codes, 0, 15)?;
                for &c in &codes {
                    all_codes.push(c);
                    acoustic.push(c);
                }
            } else {
                let mut code_q;
                if let Some(dev) = self.dev.as_ref() {
                    self.talker.hidden_normed_into(&dev.talker_norm_w, &dev.hidden_norm)?;
                    dev.be_t.gemv(&dev.proj, dev.hidden_norm.addr(), dev.pred_in.addr())?;
                    dev.be_t.bias_add(dev.pred_in.addr(), dev.proj_b.addr(), 1, 1024)?;
                    dev.gather_codec(dev.be_t.as_ref(), 0, code0, &dev.tmp)?;
                    dev.project(dev.be_t.as_ref(), &dev.tmp, dev.pred_in.addr() + 1024 * 4)?;
                    dev.be_t.dtod(&dev.tts_pad, 0, &dev.feedback, 0, 2048 * 4)?;
                    dev.be_t.add(dev.feedback.addr(), dev.tmp.addr(), 2048)?;
                    dev.be_t.sync()?;
                    self.predictor.reset()?;
                    if self.predictor.head_sliced() {
                        self.predictor.set_head_slice(0)?;
                    }
                    pred_smp.set_window(0, 2048, -1);
                    code_q = self.predictor.prefill_embeds_dev_next(&dev.pred_in, 0, &[0, 0], &mut pred_smp, false)?.0;
                } else {
                    let m_hidden = hidden.clone();
                    let m_h_1024 = self.assets.project(&m_hidden);
                    let c0_1024 = self.assets.codec_emb_1024(0, code0);
                    self.predictor.reset()?;
                    pred_smp.set_window(0, 2048, -1);
                    code_q = self.predictor.prefill_embeds_next(&[m_h_1024, c0_1024], &[0, 0], &mut pred_smp, false)?.0;
                    step_embeds.push(self.assets.codec_emb(0, code0));
                }
                for q in 1..16 {
                    let code_qi = code_q as i32;
                    all_codes.push(code_qi);
                    acoustic.push(code_qi);
                    if let Some(dev) = self.dev.as_ref() {
                        dev.gather_codec(dev.be_p.as_ref(), q, code_qi, &dev.tmp)?;
                        dev.be_p.add(dev.feedback.addr(), dev.tmp.addr(), 2048)?;
                        if q < 15 {
                            dev.project(dev.be_p.as_ref(), &dev.tmp, dev.pred_in.addr())?;
                            if self.predictor.head_sliced() {
                                self.predictor.set_head_slice(q * 2048)?;
                                pred_smp.set_window(0, 2048, -1);
                            } else {
                                pred_smp.set_window(q * 2048, 2048, -1);
                            }
                            code_q = self.predictor.step_embed_dev_next(&dev.pred_in, 0, 0, &mut pred_smp, false)?.0;
                        }
                    } else {
                        let emb = self.assets.codec_emb(q, code_qi);
                        step_embeds.push(emb);
                        if q < 15 {
                            let e1024 = self.assets.codec_emb_1024(q, code_qi);
                            pred_smp.set_window(q * 2048, 2048, -1);
                            let (next_q, _) = self.predictor.step_embed_next(&e1024, 0, &mut pred_smp, false)?;
                            code_q = next_q;
                        }
                    }
                }
            }
            pred_time += t_pred.elapsed();
            let is_repeated = previous_acoustic.as_ref() == Some(&acoustic);
            if is_repeated {
                consecutive_repeated += 1;
            } else {
                consecutive_repeated = 0;
            }
            previous_acoustic = Some(acoustic.clone());
            acoustic_history.push(acoustic.clone());
            if acoustic_history.len() > ACOUSTIC_STUCK_WINDOW_FRAMES {
                acoustic_history.remove(0);
            }
            let stuck_columns = if acoustic_history.len() == ACOUSTIC_STUCK_WINDOW_FRAMES {
                let first = &acoustic_history[0];
                (0..15).filter(|&col| acoustic_history[1..].iter().all(|f| f[col] == first[col])).count()
            } else {
                0
            };
            if consecutive_repeated >= MAX_REPEATED_FRAMES || stuck_columns >= ACOUSTIC_STUCK_COLUMNS_THRESHOLD {
                crate::say!("TTS acoustic loop at step {step} (repeated={consecutive_repeated}, stuck_columns={stuck_columns})");
                break;
            }

            // Decode completed windows (first window is small for latency, then 72-frame windows).
            let t_dec = std::time::Instant::now();
            self.decode_windows(&all_codes, &mut decoded_frames, false, &mut out_audio, &mut emit)?;
            dec_loop += t_dec.elapsed();

            // Feedback embedding for the talker: sum of 16 codec embeddings + tts_pad.
            let t_talk = std::time::Instant::now();
            let next_allow_eos = step + 1 >= MIN_NEW_TOKENS;
            talk_smp.set_window(0, 2048, if next_allow_eos { EOS } else { -1 });
            if let Some(dev) = self.dev.as_ref() {
                dev.be_p.sync()?; // the feedback written on the predictor's stream is read on the talker's
                next_code = self.talker.step_embed_dev_next(&dev.feedback, 0, 0, &mut talk_smp, false)?.0;
            } else {
                let mut feedback = vec![0f32; 2048];
                for emb in &step_embeds {
                    for (i, v) in emb.iter().enumerate() {
                        feedback[i] += *v;
                    }
                }
                for (i, v) in self.assets.tts_pad.iter().enumerate() {
                    feedback[i] += *v;
                }
                let (next0, h) = self.talker.step_embed_next(&feedback, 0, &mut talk_smp, true)?;
                next_code = next0;
                hidden = h;
            }
            talk_time += t_talk.elapsed();
        }
        let gen_loop = t_gen.elapsed();
        let t_tail = std::time::Instant::now();
        self.decode_windows(&all_codes, &mut decoded_frames, true, &mut out_audio, &mut emit)?;
        let dec_tail = t_tail.elapsed();
        let frames_gen = all_codes.len() / 16;
        let gen_ms = (gen_loop.saturating_sub(dec_loop)).as_secs_f64() * 1000.0;
        let dec_ms = (dec_loop + dec_tail).as_secs_f64() * 1000.0;
        crate::say!(
            "TTS timing: prompt={} tok ({:.0}ms), prefill/first-token={:.0}ms, gen {} frames {:.0}ms ({:.1} ms/frame; talker {:.1}, predictor {:.1}), code2wav {:.0}ms, total={:.0}ms",
            n_prompt,
            prompt_time.as_secs_f64() * 1000.0,
            prefill_time.as_secs_f64() * 1000.0,
            frames_gen,
            gen_ms,
            if frames_gen > 0 { gen_ms / frames_gen as f64 } else { 0.0 },
            talk_time.as_secs_f64() * 1000.0 / frames_gen.max(1) as f64,
            pred_time.as_secs_f64() * 1000.0 / frames_gen.max(1) as f64,
            dec_ms,
            t_syn.elapsed().as_secs_f64() * 1000.0
        );
        Ok(out_audio)
    }
}

fn write_chunk(stream: &mut TcpStream, samples: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    write!(stream, "{:X}\r\n", bytes.len())?;
    stream.write_all(&bytes)?;
    stream.write_all(b"\r\n")?;
    stream.flush()?;
    Ok(())
}

fn handle(server: &mut TtsServer, stream: &mut TcpStream) -> Result<()> {
    let req = read_request(stream)?;
    let path = req.path.trim_end_matches('/');
    if req.method == "GET" && path == "/health" {
        return respond_json(stream, "200 OK", &serde_json::json!({"status": "ok", "model": server.name}));
    }
    if req.method == "POST" && path == "/v1/tts" {
        let body: TtsRequest = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => {
                respond_error(stream, "400 Bad Request", &format!("bad JSON: {e}"));
                return Ok(());
            }
        };
        let t0 = std::time::Instant::now();
        if body.stream {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\nX-Sample-Rate: 24000\r\nConnection: close\r\n\r\n";
            stream.write_all(head.as_bytes())?;
            stream.flush()?;
            // Single-threaded handler: the raw pointer is only used during synthesize, with no other live borrow.
            let ptr = stream as *mut TcpStream;
            let res = server.synthesize(&body, |samples| {
                // SAFETY: sole owner of `stream` for the duration of this call.
                write_chunk(unsafe { &mut *ptr }, samples)
            });
            match res {
                Ok(audio) => {
                    let _ = write!(stream, "0\r\n\r\n");
                    let _ = stream.flush();
                    crate::say!("TTS stream: {} samples in {:.2}s", audio.len(), t0.elapsed().as_secs_f64());
                }
                Err(e) => crate::say!("TTS stream failed: {e:#}"),
            }
            return Ok(());
        }
        match server.synthesize(&body, |_| Ok(())) {
            Ok(audio) => {
                let mut bytes = Vec::with_capacity(audio.len() * 4);
                for s in &audio {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
                crate::say!("TTS: {} samples in {:.2}s", audio.len(), t0.elapsed().as_secs_f64());
                respond(stream, "200 OK", "application/octet-stream", &bytes)
            }
            Err(e) => {
                respond_error(stream, "500 Internal Server Error", &format!("{e:#}"));
                Ok(())
            }
        }
    } else {
        respond_error(stream, "404 Not Found", "not found");
        Ok(())
    }
}

pub fn run(opts: TtsOptions) -> Result<()> {
    let mut server = TtsServer::load(&opts)?;
    let listener = TcpListener::bind(&opts.addr).with_context(|| format!("cannot listen on {}", opts.addr))?;
    crate::say!("TTS server listening on http://{}/", listener.local_addr()?);
    for conn in listener.incoming() {
        let Ok(mut stream) = conn else { continue };
        let _ = stream.set_nodelay(true);
        if let Err(e) = handle(&mut server, &mut stream) {
            crate::say!("TTS request failed: {e:#}");
        }
    }
    Ok(())
}
