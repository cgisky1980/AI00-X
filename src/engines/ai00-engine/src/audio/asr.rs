//! Qwen3-ASR server: Qwen3-VL text model + Qwen3a audio encoder, mirroring the desk `AsrEngine`
//! (prompt, greedy/repeat-penalty decoding, loop retry and text clean-up).
//!
//! `POST /v1/asr[?language=English]` takes raw little-endian f32 16 kHz mono PCM and returns `{"text": "..."}`.

use super::http::read_request;
use super::llm::TextLlm;
use super::mel;
use super::qwen3a::Qwen3a;
use crate::gguf::Gguf;
use crate::ops::Sampler;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, ensure};
use std::net::TcpListener;
use std::path::{Path, PathBuf};

pub struct AsrOptions {
    pub addr: String,
    pub model_dir: PathBuf,
    pub model: Option<PathBuf>,
    pub mmproj: Option<PathBuf>,
    pub gpu: bool,
    pub ctx: usize,
}

const TEXT_CANDIDATES: &[&str] = &["Qwen3-ASR-0.6B-Q8_0.gguf", "Qwen3-ASR-0.6B-BF16.gguf", "Qwen3-ASR-1.7B-Q8_0.gguf"];
const MMPROJ_CANDIDATES: &[&str] =
    &["mmproj-Qwen3-ASR-0.6B-Q8_0.gguf", "mmproj-Qwen3-ASR-0.6B-BF16.gguf", "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"];

fn pick(dir: &Path, given: Option<PathBuf>, names: &[&str], what: &str) -> Result<PathBuf> {
    if let Some(p) = given {
        ensure!(p.is_file(), "{what} not found: {}", p.display());
        return Ok(p);
    }
    names.iter().map(|n| dir.join(n)).find(|p| p.is_file())
        .with_context(|| format!("{what} not found in {} (expected {})", dir.display(), names.join(" / ")))
}

struct Specials {
    im_start: u32,
    im_end: u32,
    audio_start: u32,
    audio_end: u32,
    asr_text: u32,
}

pub struct AsrServer {
    llm: TextLlm,
    tok: Tokenizer,
    enc: Qwen3a,
    sp: Specials,
    ctx: usize,
    /// Encoder embeddings are written straight into a device prompt buffer and token embeddings come from a device
    /// copy of `token_embd.weight` (no host round trips during prefill/decode).
    dev_embeds: bool,
    pub name: String,
}

impl AsrServer {
    pub fn load(opts: &AsrOptions) -> Result<Self> {
        let text_path = pick(&opts.model_dir, opts.model.clone(), TEXT_CANDIDATES, "Qwen3-ASR text GGUF")?;
        let mmproj_path = pick(&opts.model_dir, opts.mmproj.clone(), MMPROJ_CANDIDATES, "Qwen3-ASR mmproj")?;
        crate::say!("loading {} + {}", text_path.display(), mmproj_path.display());
        let g: &'static Gguf = Box::leak(Box::new(Gguf::open(&text_path).with_context(|| format!("opening {}", text_path.display()))?));
        let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("").to_string();
        ensure!(arch == "qwen3vl" || arch == "qwen3", "ASR text model: unsupported architecture '{arch}'");
        let tok = Tokenizer::from_gguf(g).context("ASR tokenizer")?;
        let find = |s: &str| tok.token_id(s).with_context(|| format!("ASR vocab lacks special token {s}"));
        let sp = Specials {
            im_start: find("<|im_start|>")?,
            im_end: find("<|im_end|>")?,
            audio_start: find("<|audio_start|>")?,
            audio_end: find("<|audio_end|>")?,
            asr_text: find("<asr_text>").or_else(|_| find("<|asr_text|>")).unwrap_or(u32::MAX),
        };
        let ctx = opts.ctx.max(2048);
        let mut llm = TextLlm::load(g, opts.gpu, ctx, 2048)?;
        crate::say!("ASR text model loaded (gpu={}, sampling={})", llm.is_gpu(), if llm.sampling_on_gpu() { "gpu" } else { "cpu" });
        let enc = Qwen3a::open(&mmproj_path, opts.gpu)?;
        let dev_embeds = llm.device_embeds_ok() && enc.gpu_device_output() && enc.output_dim() == llm.n_embd();
        if dev_embeds {
            llm.preload_token_emb().context("ASR: upload token embeddings")?;
        }
        crate::say!(
            "ASR audio encoder loaded: {} layers, {} dim, {} heads (device_embeds={})",
            enc.n_layer, enc.n_embd, enc.n_head, dev_embeds
        );
        let name = text_path.file_stem().and_then(|s| s.to_str()).unwrap_or("qwen3-asr").to_string();
        Ok(Self { llm, tok, enc, sp, ctx, dev_embeds, name })
    }

    /// Tokenize `s`, turning the ASR special markers into their ids.
    fn encode_special(&self, s: &str) -> Vec<u32> {
        let marks: [(&str, u32); 4] = [
            ("<|im_start|>", self.sp.im_start),
            ("<|im_end|>", self.sp.im_end),
            ("<|audio_start|>", self.sp.audio_start),
            ("<|audio_end|>", self.sp.audio_end),
        ];
        let mut out = Vec::new();
        let mut rest = s;
        while !rest.is_empty() {
            let hit = marks.iter().filter_map(|&(m, id)| rest.find(m).map(|p| (p, m, id))).min_by_key(|&(p, ..)| p);
            match hit {
                Some((p, m, id)) => {
                    if p > 0 {
                        out.extend(self.tok.encode(&rest[..p]).unwrap_or_default());
                    }
                    out.push(id);
                    rest = &rest[p + m.len()..];
                }
                None => {
                    out.extend(self.tok.encode(rest).unwrap_or_default());
                    break;
                }
            }
        }
        out
    }

    fn prompt_ids(&self, n_audio: usize, language: Option<&str>) -> Result<(Vec<u32>, usize)> {
        let mut ids = self.encode_special("<|im_start|>user\n");
        ids.push(self.sp.audio_start);
        let audio_at = ids.len();
        ids.extend(std::iter::repeat_n(0u32, n_audio));
        ids.push(self.sp.audio_end);
        let mut after = String::from("<|im_end|>\n<|im_start|>assistant\n");
        if let Some(lang) = language.map(str::trim).filter(|l| !l.is_empty()) {
            after.push_str(&format!("language {lang}"));
        }
        ids.extend(self.encode_special(&after));
        ensure!(ids.len() < self.ctx, "ASR prompt too long: {} tokens (ctx {})", ids.len(), self.ctx);
        Ok((ids, audio_at))
    }

    pub fn transcribe_pcm(&mut self, pcm: &[f32], language: Option<&str>) -> Result<String> {
        ensure!(!pcm.is_empty(), "empty audio");
        let t_all = std::time::Instant::now();
        let gpu_pcm = self.dev_embeds && self.enc.gpu_mel_ok();
        let (ids, audio_start, prompt_dev, tok_dev, audio_embs, t_mel) = if gpu_pcm {
            // Whole front end on the GPU: Whisper log-mel + all encoder windows write straight into the device
            // prompt buffer; no host mel is computed or uploaded.
            let n_audio_total = mel::qwen3a_audio_tokens(pcm.len());
            ensure!(n_audio_total > 0, "ASR: no audio tokens");
            let (ids, audio_start) = self.prompt_ids(n_audio_total, language)?;
            let ne = self.llm.n_embd();
            let prompt = self.llm.alloc_dev(ids.len() * ne * 4)?.context("ASR: device prompt buffer")?;
            for (i, &id) in ids.iter().enumerate() {
                if i >= audio_start && i < audio_start + n_audio_total {
                    continue;
                }
                self.llm.token_embed_dev(id, &prompt, i * ne * 4)?;
            }
            let done = self.enc.encode_pcm_dev(pcm, &prompt, audio_start * ne * 4)?;
            ensure!(done == n_audio_total, "ASR: encoder produced {done} audio tokens, expected {n_audio_total}");
            let tok = self.llm.alloc_dev(ne * 4)?.context("ASR: device token buffer")?;
            (ids, audio_start, Some(prompt), Some(tok), Vec::new(), 0.0)
        } else {
            let wins = mel::qwen3a_windows(pcm);
            let t_mel = t_all.elapsed().as_secs_f64();
            let n_audio_total: usize = wins
                .iter()
                .map(|w| mel::qwen3a_tokens_for_frames(w.n_frames).min(w.n_frames.div_ceil(100) * 13))
                .sum();
            if self.dev_embeds {
                let (ids, audio_start) = self.prompt_ids(n_audio_total, language)?;
                let ne = self.llm.n_embd();
                let prompt = self.llm.alloc_dev(ids.len() * ne * 4)?.context("ASR: device prompt buffer")?;
                for (i, &id) in ids.iter().enumerate() {
                    if i >= audio_start && i < audio_start + n_audio_total {
                        continue;
                    }
                    self.llm.token_embed_dev(id, &prompt, i * ne * 4)?;
                }
                let mut done = 0usize;
                for w in &wins {
                    done += self.enc.encode_window_dev(w, &prompt, (audio_start + done) * ne * 4)?;
                }
                ensure!(done == n_audio_total, "ASR: encoder produced {done} audio tokens, expected {n_audio_total}");
                let tok = self.llm.alloc_dev(ne * 4)?.context("ASR: device token buffer")?;
                (ids, audio_start, Some(prompt), Some(tok), Vec::new(), t_mel)
            } else {
                let mut audio_embs: Vec<Vec<f32>> = Vec::new();
                for w in &wins {
                    audio_embs.extend(self.enc.encode_window(w)?);
                }
                let (ids, audio_start) = self.prompt_ids(audio_embs.len(), language)?;
                (ids, audio_start, None, None, audio_embs, t_mel)
            }
        };
        let t_enc = t_all.elapsed().as_secs_f64();
        let mut embs = Vec::new();
        if prompt_dev.is_none() {
            embs.reserve(ids.len());
            for (i, &id) in ids.iter().enumerate() {
                if i >= audio_start && i < audio_start + audio_embs.len() {
                    embs.push(audio_embs[i - audio_start].clone());
                } else {
                    embs.push(self.llm.embed_token(id));
                }
            }
        }
        let eos = self.tok.eos_ids();
        let mut output = String::new();
        for attempt in 0..=2u32 {
            let temp = if attempt == 0 { 0.0 } else { 0.2 + attempt as f32 * 0.2 };
            let penalty = 1.15 + attempt as f32 * 0.1;
            let mut smp = Sampler::greedy();
            smp.temp = temp;
            smp.repeat = penalty;
            smp.last_n = 64;
            smp.rng = crate::ops::seed(Some(42));
            let mut sampler = self.llm.audio_sampler(smp, 0, self.llm.n_vocab(), -1)?;
            self.llm.reset()?;
            let t_pre = std::time::Instant::now();
            let mut next = if let Some(prompt) = &prompt_dev {
                self.llm.prefill_embeds_dev_next(prompt, 0, &ids, &mut sampler, false)?.0
            } else {
                self.llm.prefill_embeds_next(&embs, &ids, &mut sampler, false)?.0
            };
            let pre_s = t_pre.elapsed().as_secs_f64();
            let mut tokens: Vec<u32> = Vec::new();
            let mut last_token = u32::MAX;
            let mut repeat_count = 0usize;
            let mut loop_detected = false;
            for _ in 0..512 {
                if eos.contains(&next) || next == self.sp.im_end {
                    break;
                }
                if next == last_token {
                    repeat_count += 1;
                    if repeat_count > 5 {
                        let keep = tokens.len().saturating_sub(repeat_count);
                        tokens.truncate(keep);
                        loop_detected = true;
                        break;
                    }
                } else {
                    repeat_count = 0;
                }
                last_token = next;
                tokens.push(next);
                if let Some(at) = detect_short_loop(&tokens) {
                    tokens.truncate(at);
                    loop_detected = true;
                    break;
                }
                next = if let Some(tok) = &tok_dev {
                    self.llm.token_embed_dev(next, tok, 0)?;
                    self.llm.step_embed_dev_next(tok, 0, next, &mut sampler, false)?.0
                } else {
                    let emb = self.llm.embed_token(next);
                    self.llm.step_embed_next(&emb, next, &mut sampler, false)?.0
                };
            }
            crate::say!(
                "ASR timing: mel={:.0}ms encode={:.0}ms prefill={:.0}ms decode={:.0}ms tokens={}",
                t_mel * 1000.0,
                (t_enc - t_mel) * 1000.0,
                pre_s * 1000.0,
                t_pre.elapsed().as_secs_f64() * 1000.0 - pre_s * 1000.0,
                tokens.len()
            );
            let raw = self.tok.decode(&tokens).unwrap_or_default();
            output = clean_text(&raw, self.sp.asr_text);
            if !loop_detected {
                break;
            }
            crate::say!("ASR loop detected on attempt {attempt} (temp={temp:.2}, penalty={penalty:.2}), retrying");
        }
        Ok(dedup_repetitions(&output))
    }
}

fn detect_short_loop(tokens: &[u32]) -> Option<usize> {
    let n = tokens.len();
    if n < 6 {
        return None;
    }
    for period in [2usize, 3] {
        if n >= period * 3 {
            let last = &tokens[n - period * 3..];
            let pattern = &last[..period];
            if last.chunks_exact(period).all(|c| c == pattern) {
                return Some(n - period * 3);
            }
        }
    }
    None
}

fn clean_text(text: &str, asr_text_id: u32) -> String {
    let _ = asr_text_id;
    let mut cleaned = text
        .replace("====解码有误，强制熔断====", "")
        .replace("<|im_start|>", "")
        .replace("<|im_end|>", "")
        .replace("<|audio_start|>", "")
        .replace("<|audio_end|>", "")
        .replace("<|asr_text|>", "")
        .replace("<asr_text>", "");
    let prefixes = ["system", "user", "assistant", "language Chinese", "language English", "You are a helpful assistant."];
    loop {
        let trimmed = cleaned.trim_start().to_string();
        let mut changed = false;
        for p in prefixes {
            if let Some(rest) = trimmed.strip_prefix(p) {
                cleaned = rest.trim_start().to_string();
                changed = true;
                break;
            }
        }
        if !changed {
            cleaned = trimmed;
            break;
        }
    }
    cleaned.trim().to_string()
}

fn compress_repeats(chars: &[char], unit_len: usize, min_repeats: usize) -> Vec<char> {
    if chars.len() < unit_len * min_repeats {
        return chars.to_vec();
    }
    let mut out = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        if i + unit_len * min_repeats <= chars.len() {
            let unit = &chars[i..i + unit_len];
            let mut repeats = 1;
            while i + (repeats + 1) * unit_len <= chars.len() && &chars[i + repeats * unit_len..i + (repeats + 1) * unit_len] == unit {
                repeats += 1;
            }
            if repeats >= min_repeats {
                out.extend_from_slice(unit);
                i += repeats * unit_len;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn compress_single_char_repeats(chars: &[char], min_repeats: usize) -> Vec<char> {
    let mut out = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let mut count = 1;
        while i + count < chars.len() && chars[i + count] == c {
            count += 1;
        }
        if count >= min_repeats {
            out.push(c);
        } else {
            out.extend(std::iter::repeat_n(c, count));
        }
        i += count;
    }
    out
}

fn dedup_repetitions(text: &str) -> String {
    let mut result: Vec<char> = text.chars().collect();
    for unit_len in (2..=4).rev() {
        let min_repeats = if unit_len >= 3 { 2 } else { 3 };
        result = compress_repeats(&result, unit_len, min_repeats);
    }
    compress_single_char_repeats(&result, 4).into_iter().collect()
}

fn handle(server: &mut AsrServer, stream: &mut std::net::TcpStream) -> Result<()> {
    let req = read_request(stream)?;
    let path = req.path.trim_end_matches('/');
    let respond = |stream: &mut std::net::TcpStream, status: &str, v: serde_json::Value| super::http::respond_json(stream, status, &v);
    if req.method == "GET" && path == "/health" {
        return respond(stream, "200 OK", serde_json::json!({"status": "ok", "model": server.name}));
    }
    if req.method == "POST" && path == "/v1/asr" {
        if req.body.len() % 4 != 0 {
            return respond(stream, "400 Bad Request", serde_json::json!({"error": "PCM body must be f32 little-endian"}));
        }
        let pcm: Vec<f32> = req
            .body
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let lang = req.query.get("language").map(String::as_str);
        let t0 = std::time::Instant::now();
        match server.transcribe_pcm(&pcm, lang) {
            Ok(text) => {
                crate::say!("ASR: {} samples -> {} chars in {:.2}s", pcm.len(), text.chars().count(), t0.elapsed().as_secs_f64());
                respond(stream, "200 OK", serde_json::json!({"text": text, "elapsed_ms": t0.elapsed().as_millis() as u64}))
            }
            Err(e) => respond(stream, "500 Internal Server Error", serde_json::json!({"error": format!("{e:#}")})),
        }
    } else {
        respond(stream, "404 Not Found", serde_json::json!({"error": "not found"}))
    }
}

pub fn run(opts: AsrOptions) -> Result<()> {
    let mut server = AsrServer::load(&opts)?;
    let listener = TcpListener::bind(&opts.addr).with_context(|| format!("cannot listen on {}", opts.addr))?;
    crate::say!("ASR server listening on http://{}/ (model {})", listener.local_addr()?, server.name);
    for conn in listener.incoming() {
        let Ok(mut stream) = conn else { continue };
        let _ = stream.set_nodelay(true);
        if let Err(e) = handle(&mut server, &mut stream) {
            crate::say!("ASR request failed: {e:#}");
        }
    }
    Ok(())
}
