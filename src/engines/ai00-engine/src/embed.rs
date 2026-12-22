//! EmbeddingGemma 2 (gemma-embedding2, bidirectional mean-pooled embeddings) + Gemma4V image projector,
//! served over the OpenAI `/v1/embeddings` shape for the desktop's text/image memory index.
//! Mirrors llama.cpp `models/gemma-embedding2.cpp` graph math and `mtmd` multimodal prompt layout.

use crate::audio::http;
use crate::deepseek::mat::{Mat, matvec_rows, vec_f32};
use crate::deepseek::ops::{rms_norm, rms_norm_w};
use crate::gguf::Gguf;
use crate::tokenizer::Tokenizer;
use crate::vision::VisionProjector;
use anyhow::{Context, Result, anyhow, ensure};
use base64::Engine as _;
use rayon::prelude::*;
use serde_json::{Value as Json, json};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub struct EmbedOptions {
    pub model: PathBuf,
    pub mmproj: Option<PathBuf>,
    pub addr: String,
    pub marker: Option<String>,
}

struct EmbedConfig {
    n_layer: usize,
    n_embd: usize,
    n_out: usize,
    n_head: usize,
    n_kv: Vec<usize>,
    swa: Vec<bool>,
    hd_swa: usize,
    hd_full: usize,
    base_swa: f32,
    base_full: f32,
    window: usize,
    eps: f32,
}

impl EmbedConfig {
    fn from_gguf(g: &Gguf) -> Result<EmbedConfig> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == "gemma-embedding2", "architecture '{arch}' is not gemma-embedding2");
        let k = |s: &str| format!("gemma-embedding2.{s}");
        let u = |s: &str| -> Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let n_layer = u("block_count")?;
        let arr = |s: &str| -> Result<Vec<usize>> {
            let v = g.get(&k(s))?;
            match v.as_arr() {
                Some(a) => a.iter().map(|v| v.as_u64().map(|x| x as usize).with_context(|| k(s))).collect(),
                None => Ok(vec![v.as_u64().with_context(|| k(s))? as usize; n_layer]),
            }
        };
        let swa: Vec<bool> = arr("attention.sliding_window_pattern")?.into_iter().map(|b| b != 0).collect();
        let n_kv = arr("attention.head_count_kv")?;
        ensure!(swa.len() == n_layer && n_kv.len() == n_layer, "per-layer arrays do not match block_count");
        Ok(EmbedConfig {
            n_layer,
            n_embd: u("embedding_length")?,
            n_out: u("embedding_length_out")?,
            n_head: u("attention.head_count")?,
            n_kv,
            swa,
            hd_swa: u("attention.key_length_swa")?,
            hd_full: u("attention.key_length")?,
            base_swa: f("rope.freq_base_swa")?,
            base_full: f("rope.freq_base")?,
            window: u("attention.sliding_window")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
        })
    }

    fn hd(&self, il: usize) -> usize {
        if self.swa[il] { self.hd_swa } else { self.hd_full }
    }
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wq: Mat<'a>,
    wk: Mat<'a>,
    wv: Mat<'a>,
    wo: Mat<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Mat<'a>,
    up: Mat<'a>,
    down: Mat<'a>,
    post_ffw_norm: Vec<f32>,
    inp_gate: Mat<'a>,
    proj: Mat<'a>,
    post_norm: Vec<f32>,
    out_scale: f32,
}

struct EmbedModel<'a> {
    cfg: EmbedConfig,
    tok_embd: Mat<'a>,
    per_layer_model_proj: Mat<'a>,
    per_layer_proj_norm: Vec<f32>,
    out_norm: Vec<f32>,
    out_proj: Mat<'a>,
    layers: Vec<Layer<'a>>,
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044715 * x * x)).tanh())
}

fn rope_table(pos: usize, n_rot: usize, base: f32) -> Vec<(f32, f32)> {
    (0..n_rot / 2).map(|i| {
        let theta = pos as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
        theta.sin_cos()
    }).collect()
}

fn rope_by(x: &mut [f32], table: &[(f32, f32)]) {
    let h = table.len();
    for (i, &(s, c)) in table.iter().enumerate() {
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * c - b * s;
        x[i + h] = a * s + b * c;
    }
}

fn mv(m: &Mat, x: &[f32], nt: usize) -> Vec<f32> {
    if nt > 1 {
        return matvec_rows(m, &x.chunks_exact(m.cols).collect::<Vec<_>>());
    }
    let mut y = vec![0f32; m.rows];
    m.matvec(x, &mut y);
    y
}

enum InputRow {
    Token(u32),
    Emb(Vec<f32>),
}

impl<'a> EmbedModel<'a> {
    fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = EmbedConfig::from_gguf(g)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            layers.push(Layer {
                attn_norm: v("attn_norm.weight")?,
                wq: m("attn_q.weight")?,
                wk: m("attn_k.weight")?,
                wv: m("attn_v.weight")?,
                wo: m("attn_output.weight")?,
                q_norm: v("attn_q_norm.weight")?,
                k_norm: v("attn_k_norm.weight")?,
                post_attn_norm: v("post_attention_norm.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                gate: m("ffn_gate.weight")?,
                up: m("ffn_up.weight")?,
                down: m("ffn_down.weight")?,
                post_ffw_norm: v("post_ffw_norm.weight")?,
                inp_gate: m("inp_gate.weight")?,
                proj: m("proj.weight")?,
                post_norm: v("post_norm.weight")?,
                out_scale: v("layer_output_scale.weight")?[0],
            });
        }
        Ok(Self {
            tok_embd: Mat::load(g, "token_embd.weight")?,
            per_layer_model_proj: Mat::load(g, "per_layer_model_proj.weight")?,
            per_layer_proj_norm: vec_f32(g, "per_layer_proj_norm.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_proj: Mat::load(g, "output.weight")?,
            layers,
            cfg,
        })
    }

    fn embed_rows(&self, rows: &[InputRow]) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let (n, nl, eps) = (cfg.n_embd, cfg.n_layer, cfg.eps);
        let nt = rows.len();
        ensure!(nt > 0, "empty prompt");
        let tok_scale = (n as f32).sqrt();
        let mut x0 = Vec::with_capacity(nt * n);
        for row in rows {
            match row {
                InputRow::Token(id) => {
                    ensure!((*id as usize) < self.tok_embd.rows, "token id {id} out of range");
                    let mut v = vec![0f32; n];
                    self.tok_embd.row_into(*id as usize, &mut v);
                    v.iter_mut().for_each(|x| *x *= tok_scale);
                    x0.extend_from_slice(&v);
                }
                InputRow::Emb(v) => {
                    ensure!(v.len() == n, "image embedding width {} != {n}", v.len());
                    x0.extend_from_slice(v);
                }
            }
        }
        // per-layer inputs: rms_norm(per_layer_model_proj(inpL) / sqrt(n_embd)) over each layer slice
        let mut per_layer = mv(&self.per_layer_model_proj, &x0, nt);
        let inv_sqrt = 1.0 / (n as f32).sqrt();
        let npl = per_layer.len() / (nt * nl);
        ensure!(npl > 0 && per_layer.len() == nt * nl * npl, "unexpected per_layer_model_proj output {}", per_layer.len());
        per_layer.par_chunks_mut(npl).for_each(|slice| {
            let mut tmp = vec![0f32; npl];
            for v in slice.iter_mut() { *v *= inv_sqrt; }
            rms_norm_w(slice, &self.per_layer_proj_norm, eps, &mut tmp);
            slice.copy_from_slice(&tmp);
        });

        let mut inp_l = x0;
        for il in 0..nl {
            let l = &self.layers[il];
            let swa = cfg.swa[il];
            let (nh, nkv, hd) = (cfg.n_head, cfg.n_kv[il], cfg.hd(il));
            let (qw, kw) = (nh * hd, nkv * hd);
            let base = if swa { cfg.base_swa } else { cfg.base_full };

            let mut h = vec![0f32; nt * n];
            for t in 0..nt {
                rms_norm_w(&inp_l[t * n..(t + 1) * n], &l.attn_norm, eps, &mut h[t * n..(t + 1) * n]);
            }
            let mut q = mv(&l.wq, &h, nt);
            let mut k = mv(&l.wk, &h, nt);
            let mut v = mv(&l.wv, &h, nt);
            let mut tmp = vec![0f32; hd];
            for t in 0..nt {
                let table = rope_table(t, hd, base);
                for head in 0..nh {
                    let s = &mut q[t * qw + head * hd..t * qw + (head + 1) * hd];
                    rms_norm_w(s, &l.q_norm, eps, &mut tmp);
                    rope_by(&mut tmp, &table);
                    s.copy_from_slice(&tmp);
                }
                for head in 0..nkv {
                    let s = &mut k[t * kw + head * hd..t * kw + (head + 1) * hd];
                    rms_norm_w(s, &l.k_norm, eps, &mut tmp);
                    rope_by(&mut tmp, &table);
                    s.copy_from_slice(&tmp);
                    let vs = &mut v[t * kw + head * hd..t * kw + (head + 1) * hd];
                    rms_norm(vs, eps, &mut tmp);
                    vs.copy_from_slice(&tmp);
                }
            }
            let mut o = vec![0f32; nt * qw];
            let rep = nh / nkv;
            let half_window = (cfg.window / 2) as isize;
            for i in 0..nt {
                for qh in 0..nh {
                    let kvh = qh / rep;
                    let qv = &q[i * qw + qh * hd..i * qw + (qh + 1) * hd];
                    let mut keys = Vec::with_capacity(nt);
                    let mut scores = Vec::with_capacity(nt);
                    for j in 0..nt {
                        if swa && (i as isize - j as isize).abs() > half_window { continue; }
                        let kv = &k[j * kw + kvh * hd..j * kw + (kvh + 1) * hd];
                        scores.push(crate::weights::dot(qv, kv));
                        keys.push(j);
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for s in scores.iter_mut() { *s = (*s - mx).exp(); sum += *s; }
                    let out = &mut o[i * qw + qh * hd..i * qw + (qh + 1) * hd];
                    for (&w, &j) in scores.iter().zip(&keys) {
                        let vv = &v[j * kw + kvh * hd..j * kw + (kvh + 1) * hd];
                        let w = w / sum;
                        for d in 0..hd { out[d] += w * vv[d]; }
                    }
                }
            }
            let attn = mv(&l.wo, &o, nt);
            let mut attn_out = vec![0f32; nt * n];
            for t in 0..nt {
                let mut bn = vec![0f32; n];
                rms_norm_w(&attn[t * n..(t + 1) * n], &l.post_attn_norm, eps, &mut bn);
                for j in 0..n { attn_out[t * n + j] = inp_l[t * n + j] + bn[j]; }
            }
            let mut hf = vec![0f32; nt * n];
            for t in 0..nt {
                rms_norm_w(&attn_out[t * n..(t + 1) * n], &l.ffn_norm, eps, &mut hf[t * n..(t + 1) * n]);
            }
            let gate = mv(&l.gate, &hf, nt);
            let up = mv(&l.up, &hf, nt);
            let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| gelu(*g) * u).collect();
            let down = mv(&l.down, &act, nt);
            let mut cur = vec![0f32; nt * n];
            for t in 0..nt {
                let mut bn = vec![0f32; n];
                rms_norm_w(&down[t * n..(t + 1) * n], &l.post_ffw_norm, eps, &mut bn);
                for j in 0..n { cur[t * n + j] = attn_out[t * n + j] + bn[j]; }
            }
            let mut g = mv(&l.inp_gate, &cur, nt);
            for t in 0..nt {
                for j in 0..npl {
                    g[t * npl + j] = gelu(g[t * npl + j]) * per_layer[(t * nl + il) * npl + j];
                }
            }
            let p = mv(&l.proj, &g, nt);
            let mut out_l = vec![0f32; nt * n];
            for t in 0..nt {
                let mut bn = vec![0f32; n];
                rms_norm_w(&p[t * n..(t + 1) * n], &l.post_norm, eps, &mut bn);
                for j in 0..n { out_l[t * n + j] = (cur[t * n + j] + bn[j]) * l.out_scale; }
            }
            inp_l = out_l;
        }
        let mut normed = vec![0f32; nt * n];
        for t in 0..nt {
            rms_norm_w(&inp_l[t * n..(t + 1) * n], &self.out_norm, eps, &mut normed[t * n..(t + 1) * n]);
        }
        let out = mv(&self.out_proj, &normed, nt);
        ensure!(out.len() == nt * cfg.n_out, "output projection shape {} != {nt}*{}", out.len(), cfg.n_out);
        let mut pooled = vec![0f32; cfg.n_out];
        for t in 0..nt {
            for j in 0..cfg.n_out { pooled[j] += out[t * cfg.n_out + j]; }
        }
        let inv = 1.0 / nt as f32;
        pooled.iter_mut().for_each(|x| *x *= inv);
        let norm = pooled.iter().map(|x| x * x).sum::<f32>().sqrt();
        ensure!(norm.is_finite() && norm > 0.0, "non-finite embedding");
        pooled.iter_mut().for_each(|x| *x /= norm);
        Ok(pooled)
    }
}

struct EmbedEngine {
    model: EmbedModel<'static>,
    tok: Tokenizer,
    projector: Option<VisionProjector>,
    marker: String,
    add_bos: bool,
    add_eos: bool,
    bos: Option<u32>,
    eos: Option<u32>,
    img_beg: u32,
    img_end: u32,
    debug: bool,
}

impl EmbedEngine {
    fn text_ids(&self, text: &str, special: bool) -> Result<Vec<u32>> {
        let mut ids = self.tok.encode(text)?;
        if special {
            if self.add_bos && let Some(b) = self.bos { ids.insert(0, b); }
            if self.add_eos && let Some(e) = self.eos { ids.push(e); }
        }
        Ok(ids)
    }

    fn plain_text(&self, text: &str) -> Result<(Vec<InputRow>, usize)> {
        let ids = self.text_ids(text, true)?;
        if self.debug { eprintln!("[embed] text tokens n={} ids={:?}", ids.len(), ids); }
        let n = ids.len();
        Ok((ids.into_iter().map(InputRow::Token).collect(), n))
    }

    fn multimodal(&self, prompt: &str, images: &[String]) -> Result<(Vec<InputRow>, usize)> {
        let projector = self.projector.as_ref().context("this server has no --mmproj")?;
        let parts: Vec<&str> = prompt.split(&self.marker).collect();
        ensure!(parts.len() - 1 == images.len(), "media markers ({}) != images ({})", parts.len() - 1, images.len());
        let mut rows = Vec::new();
        let mut n_tokens = 0usize;
        if self.add_bos && let Some(b) = self.bos {
            rows.push(InputRow::Token(b));
            n_tokens += 1;
        }
        for (i, part) in parts.iter().enumerate() {
            if !part.is_empty() {
                let ids = self.tok.encode(part)?;
                if self.debug { eprintln!("[embed] part {i} tokens {:?}", ids); }
                n_tokens += ids.len();
                rows.extend(ids.into_iter().map(InputRow::Token));
            }
            if i < images.len() {
                let raw = base64::engine::general_purpose::STANDARD
                    .decode(images[i].trim())
                    .context("decode base64 image")?;
                let img = crate::vision::decode_bytes(&raw).context("decode image")?;
                let (feats, nx, ny) = crate::vision::encode_image(projector, &img)?;
                if self.debug {
                    eprintln!("[embed] image {i} {}x{} -> grid {nx}x{ny} ({} rows of {})", img.width(), img.height(), feats.len(), feats.first().map_or(0, Vec::len));
                }
                rows.push(InputRow::Token(self.img_beg));
                n_tokens += 1;
                for f in feats {
                    rows.push(InputRow::Emb(f));
                    n_tokens += 1;
                }
                rows.push(InputRow::Token(self.img_end));
                n_tokens += 1;
            }
        }
        if self.add_eos && let Some(e) = self.eos {
            rows.push(InputRow::Token(e));
            n_tokens += 1;
        }
        Ok((rows, n_tokens))
    }

    fn embed_input(&self, input: &Json) -> Result<(Vec<f32>, usize)> {
        match input {
            Json::String(text) => {
                let (rows, n) = self.plain_text(text)?;
                Ok((self.model.embed_rows(&rows)?, n))
            }
            Json::Object(obj) => {
                let prompt = obj.get("prompt_string").and_then(Json::as_str).context("missing prompt_string")?;
                let images: Vec<String> = obj
                    .get("multimodal_data")
                    .and_then(Json::as_array)
                    .map(|a| a.iter().filter_map(Json::as_str).map(str::to_string).collect())
                    .unwrap_or_default();
                if images.is_empty() {
                    let (rows, n) = self.plain_text(prompt)?;
                    Ok((self.model.embed_rows(&rows)?, n))
                } else {
                    let (rows, n) = self.multimodal(prompt, &images)?;
                    Ok((self.model.embed_rows(&rows)?, n))
                }
            }
            _ => Err(anyhow!("input must be a string or {{prompt_string, multimodal_data}}")),
        }
    }
}

fn handle(engine: &EmbedEngine, stream: &mut TcpStream) -> Result<()> {
    let req = http::read_request(stream)?;
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/v1/health") => {
            http::respond_json(stream, "200 OK", &json!({"status": "ok"}))?;
            Ok(())
        }
        ("POST", "/v1/embeddings") => {
            let body: Json = serde_json::from_slice(&req.body).context("parse body")?;
            let input = body.get("input").cloned().context("missing input")?;
            let t0 = Instant::now();
            match engine.embed_input(&input) {
                Ok((vec, n)) => {
                    if engine.debug { eprintln!("[embed] tokens={n} dim={} in {:.1} ms", vec.len(), t0.elapsed().as_secs_f64() * 1000.0); }
                    http::respond_json(stream, "200 OK", &json!({
                        "object": "list",
                        "data": [{"object": "embedding", "index": 0, "embedding": vec}],
                        "model": "embeddinggemma-2",
                        "usage": {"prompt_tokens": n, "total_tokens": n},
                    }))?;
                    Ok(())
                }
                Err(e) => {
                    http::respond_error(stream, "500 Internal Server Error", &format!("{e:#}"));
                    Ok(())
                }
            }
        }
        _ => {
            http::respond_error(stream, "404 Not Found", "not found");
            Ok(())
        }
    }
}

pub fn run(opts: EmbedOptions) -> Result<()> {
    let t0 = Instant::now();
    let g: &'static Gguf = Box::leak(Box::new(Gguf::open(&opts.model).with_context(|| format!("open {}", opts.model.display()))?));
    let tok = Tokenizer::from_gguf(g)?;
    let model = EmbedModel::new(g)?;
    let projector = opts.mmproj.as_deref().map(VisionProjector::open).transpose()?;
    let meta_u = |k: &str| g.meta.get(k).and_then(|v| v.as_u64()).map(|v| v as u32);
    let add_bos = g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_u64()) == Some(1);
    let add_eos = g.meta.get("tokenizer.ggml.add_eos_token").and_then(|v| v.as_u64()) == Some(1);
    let bos = meta_u("tokenizer.ggml.bos_token_id");
    let eos = meta_u("tokenizer.ggml.eos_token_id");
    let img_beg = tok.token_id("<|image>").context("vocab has no <|image> token")?;
    let img_end = tok.token_id("<image|>").context("vocab has no <image|> token")?;
    let marker = opts.marker
        .or_else(|| std::env::var("LLAMA_MEDIA_MARKER").ok())
        .unwrap_or_else(|| "<__media__>".to_string());
    let engine = EmbedEngine {
        model, tok, projector, marker, add_bos, add_eos, bos, eos, img_beg, img_end,
        debug: std::env::var_os("STRATA_EMBED_DEBUG").is_some(),
    };
    let listener = TcpListener::bind(&opts.addr).with_context(|| format!("bind {}", opts.addr))?;
    crate::say!("embedding model ready in {:.1} s, listening on {}", t0.elapsed().as_secs_f64(), listener.local_addr()?);
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue; };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
        if let Err(e) = handle(&engine, &mut stream) {
            http::respond_error(&mut stream, "400 Bad Request", &format!("{e:#}"));
        }
    }
    Ok(())
}
