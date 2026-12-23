//! RWKV-7 mean-hidden feature server for the desktop JEV intent heads (0.1B backbone):
//! `GET /health` and `POST /v1/hidden` (`{"prompt": "...", "max_tokens": 512}` ->
//! `{"hidden": [...], "tokens": N}`). Mirrors rwkv-rsv's `forward_seq_mean_hidden`: tokenize,
//! run from a zero state, average the final residual `x` over the prompt tokens.

use crate::audio::http;
use crate::gguf::Gguf;
use crate::rwkv7::Rwkv7Model;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, ensure};
use serde_json::{Value as Json, json};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub struct HiddenOptions {
    pub model: PathBuf,
    pub addr: String,
}

fn compute(model: &mut Rwkv7Model, tok: &Tokenizer, prompt: &str, max_tokens: usize) -> Result<(Vec<f32>, usize)> {
    let mut ids = tok.encode(prompt).context("tokenize")?;
    ids.truncate(max_tokens.max(1));
    if ids.is_empty() {
        ids.push(0);
    }
    let hidden = model.mean_hidden(&ids)?;
    ensure!(hidden.iter().all(|v| v.is_finite()), "non-finite hidden");
    Ok((hidden, ids.len()))
}

fn handle(model: &mut Rwkv7Model, tok: &Tokenizer, stream: &mut TcpStream, debug: bool) -> Result<()> {
    let req = http::read_request(stream)?;
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/v1/health") => {
            http::respond_json(stream, "200 OK", &json!({"status": "ok"}))?;
            Ok(())
        }
        ("POST", "/v1/hidden") => {
            let body: Json = serde_json::from_slice(&req.body).context("parse body")?;
            let prompt = body.get("prompt").and_then(Json::as_str).context("missing prompt")?;
            let max_tokens = body.get("max_tokens").and_then(Json::as_u64).map_or(512, |v| v as usize);
            let t0 = Instant::now();
            match compute(model, tok, prompt, max_tokens) {
                Ok((hidden, n)) => {
                    if debug {
                        eprintln!("[hidden] tokens={n} dim={} in {:.1} ms", hidden.len(), t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    http::respond_json(stream, "200 OK", &json!({"hidden": hidden, "tokens": n}))?;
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

pub struct FeaturesOptions {
    pub model: Option<PathBuf>,
    pub data: Option<PathBuf>,
    pub out: Option<PathBuf>,
}

/// Batch feature extraction for JEV auto-evolution: reads JSONL lines `{"text": prompt}` from
/// `DATA` (or --data) and writes `{"idx": i, "hidden": [...]}` lines to `OUT` (or --out).
pub fn run_features(opts: FeaturesOptions) -> Result<()> {
    let env_path = |key: &str| std::env::var_os(key).map(PathBuf::from);
    let model_path = opts.model.or_else(|| env_path("MODEL_PATH")).context("missing --model or MODEL_PATH")?;
    let data_path = opts.data.or_else(|| env_path("DATA")).context("missing --data or DATA")?;
    let out_path = opts.out.or_else(|| env_path("OUT")).context("missing --out or OUT")?;
    let max_tokens: usize = std::env::var("MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
    let t0 = Instant::now();
    let g: &'static Gguf = Box::leak(Box::new(Gguf::open(&model_path).with_context(|| format!("open {}", model_path.display()))?));
    let tok = Tokenizer::from_gguf(g)?;
    let mut model = Rwkv7Model::new(g)?;
    let raw = std::fs::read_to_string(&data_path).with_context(|| format!("read {}", data_path.display()))?;
    let mut out = String::new();
    let mut count = 0usize;
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: Json = serde_json::from_str(line).context("parse data line")?;
        let prompt = value.get("text").and_then(Json::as_str).context("data line missing text")?;
        let (hidden, _) = compute(&mut model, &tok, prompt, max_tokens)?;
        out.push_str(&serde_json::to_string(&json!({"idx": count, "hidden": hidden}))?);
        out.push('\n');
        count += 1;
    }
    std::fs::write(&out_path, out).with_context(|| format!("write {}", out_path.display()))?;
    crate::say!("wrote {count} feature rows to {} in {:.1} s", out_path.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

pub fn run(opts: HiddenOptions) -> Result<()> {
    let t0 = Instant::now();
    let g: &'static Gguf = Box::leak(Box::new(Gguf::open(&opts.model).with_context(|| format!("open {}", opts.model.display()))?));
    let tok = Tokenizer::from_gguf(g)?;
    let mut model = Rwkv7Model::new(g)?;
    let listener = TcpListener::bind(&opts.addr).with_context(|| format!("bind {}", opts.addr))?;
    crate::say!("RWKV-7 hidden server ready in {:.1} s, listening on {}", t0.elapsed().as_secs_f64(), listener.local_addr()?);
    let debug = std::env::var_os("STRATA_HIDDEN_DEBUG").is_some();
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
        if let Err(e) = handle(&mut model, &tok, &mut stream, debug) {
            http::respond_error(&mut stream, "400 Bad Request", &format!("{e:#}"));
        }
    }
    Ok(())
}
