//! Dedicated RWKV 0.1B feature engine for the island intent heads.
//!
//! The chat model can be Spark (llama.cpp) or RWKV 3B; JEV always classifies
//! with the small `router-0.1B-int8.st` backbone so intent routing stays cheap
//! and independent of the chat model. The engine owns a single GPU model on a
//! dedicated thread (GpuModel/State are not Send), and callers submit prompts
//! through a channel.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Mutex, OnceLock};

use rwkv_rsv::gpu_model::{Bundle, GpuModel, ModelBuilder, State};
use rwkv_rsv::tokenizer::Tokenizer;

pub const MODEL_FILE: &str = "router-0.1B-int8.st";
pub const HIDDEN_DIM: usize = 768;

enum Job {
    Hidden {
        prompt: String,
        max_tokens: usize,
        reply: Sender<Result<(Vec<f32>, usize), String>>,
    },
}

struct Engine {
    model: GpuModel,
    state: State,
    tokenizer: Tokenizer,
}

static TX: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
static LOADED: AtomicBool = AtomicBool::new(false);

fn models_dir() -> PathBuf {
    crate::runtime::get_models_dir().join("rwkv")
}

pub fn model_path() -> PathBuf {
    models_dir().join(MODEL_FILE)
}

pub fn configured() -> bool {
    let model = model_path();
    model.is_file() && model.with_file_name("vocab.json").is_file()
}

pub fn ready() -> bool {
    LOADED.load(Ordering::SeqCst)
}

fn load() -> Result<Engine, String> {
    let path = model_path();
    if !path.is_file() {
        return Err(format!("JEV backbone missing: {}", path.display()));
    }
    let vocab_path = path.with_file_name("vocab.json");
    let vocab = std::fs::read_to_string(&vocab_path)
        .map_err(|e| format!("cannot read JEV vocab {}: {e}", vocab_path.display()))?;
    let tokenizer = Tokenizer::new(&vocab).map_err(|e| format!("invalid JEV vocab: {e}"))?;
    let Bundle { mut model, .. } = ModelBuilder::new(path.to_string_lossy().to_string())
        .build()
        .map_err(|e| format!("cannot load JEV backbone: {e}"))?;
    let dim = model.info().num_emb;
    if dim != HIDDEN_DIM {
        return Err(format!(
            "JEV backbone hidden dim {dim}, expected {HIDDEN_DIM} ({})",
            path.display()
        ));
    }
    let state = model
        .create_state()
        .map_err(|e| format!("cannot create JEV state: {e}"))?;
    LOADED.store(true, Ordering::SeqCst);
    Ok(Engine {
        model,
        state,
        tokenizer,
    })
}

fn infer(
    engine: &mut Engine,
    prompt: &str,
    max_tokens: usize,
) -> Result<(Vec<f32>, usize), String> {
    let mut tokens = engine
        .tokenizer
        .encode(prompt.as_bytes())
        .map_err(|e| format!("JEV tokenize failed: {e}"))?;
    tokens.truncate(max_tokens.max(1));
    if tokens.is_empty() {
        tokens.push(0);
    }
    engine
        .model
        .reset_state_of(&engine.state)
        .map_err(|e| format!("JEV state reset failed: {e}"))?;
    let hidden = engine
        .model
        .forward_seq_mean_hidden(&mut engine.state, &tokens)
        .map_err(|e| format!("JEV mean-hidden failed: {e}"))?;
    Ok((hidden, tokens.len()))
}

fn run(rx: Receiver<Job>) {
    let mut engine: Option<Engine> = None;
    for job in rx {
        match job {
            Job::Hidden {
                prompt,
                max_tokens,
                reply,
            } => {
                if engine.is_none() {
                    match load() {
                        Ok(loaded) => engine = Some(loaded),
                        Err(error) => {
                            let _ = reply.send(Err(error));
                            continue;
                        }
                    }
                }
                let Some(engine) = engine.as_mut() else {
                    continue;
                };
                let _ = reply.send(infer(engine, &prompt, max_tokens));
            }
        }
    }
}

fn sender() -> Result<&'static Mutex<Sender<Job>>, String> {
    static INIT: Mutex<()> = Mutex::new(());
    if let Some(tx) = TX.get() {
        return Ok(tx);
    }
    let _guard = INIT.lock().map_err(|_| "JEV engine init lock poisoned")?;
    if TX.get().is_none() {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("jev-engine".to_string())
            .spawn(move || run(rx))
            .map_err(|e| format!("cannot start JEV engine thread: {e}"))?;
        let _ = TX.set(Mutex::new(tx));
    }
    TX.get().ok_or_else(|| "JEV engine unavailable".to_string())
}

fn submit(prompt: String, max_tokens: usize) -> Result<Result<(Vec<f32>, usize), String>, String> {
    let (reply, response) = mpsc::channel();
    sender()?
        .lock()
        .map_err(|_| "JEV engine channel poisoned")?
        .send(Job::Hidden {
            prompt,
            max_tokens,
            reply,
        })
        .map_err(|_| "JEV engine thread stopped".to_string())?;
    response
        .recv()
        .map_err(|_| "JEV engine dropped request".to_string())
}

/// Mean-pooled last-layer hidden for one prompt.
pub async fn mean_hidden(prompt: String, max_tokens: usize) -> Result<(Vec<f32>, usize), String> {
    let result = tokio::task::spawn_blocking(move || submit(prompt, max_tokens))
        .await
        .map_err(|e| format!("JEV engine task failed: {e}"))?;
    result?
}

/// Kick off model loading without blocking the caller (island open).
pub fn warmup() {
    if !configured() {
        return;
    }
    std::thread::spawn(|| {
        let _ = submit("warmup".to_string(), 8);
    });
}
