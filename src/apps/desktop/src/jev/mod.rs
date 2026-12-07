//! Native Jev-Tiny whole-sentence choice inference.
//!
//! Audio runs through [`audio::AudioModel`] (whisper mel + conv encoder +
//! adaptor); the text backbone is the client's existing llama.cpp runtime with
//! the decision head packed into GGUF `output.weight` rows 0..75.

pub mod audio;
pub mod text;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use serde::Serialize;

use crate::asr::llama::{LlamaBatch, LlamaContext, LlamaModel, LlamaToken};

pub const DEFAULT_CRITERIA: [&str; 5] = ["直接问答", "新建委托", "跟进委托", "桌面操作", "需澄清"];
pub const DEFAULT_QUESTION: &str =
    "用户对着桌面 AI 助手说了一句话，请判断这句话属于哪一类交互意图。";
const SYSTEM_PROMPT: &str =
    "You are an audio decision model. Base each answer on the supplied audio.";
const DECISION_TOKEN_ID: i32 = 248_066;
const AUDIO_START_ID: i32 = 248_070;
const AUDIO_END_ID: i32 = 248_071;

#[derive(Debug, Clone, Serialize)]
pub struct IntentGuess {
    pub label: String,
    pub probabilities: BTreeMap<String, f32>,
    pub source: String,
    pub latency_ms: u64,
    pub audio_tokens: usize,
    pub text_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct JevStatus {
    pub configured: bool,
    pub text_model: Option<String>,
    pub audio_model: Option<String>,
    pub loaded: bool,
    pub gpu_layers: i32,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DebugTrace {
    pub audio_tokens: usize,
    pub mel_frames: usize,
    pub prefix_ids: Vec<i32>,
    pub suffix_ids: Vec<i32>,
    pub mel: Vec<f32>,
    pub audio_embeddings: Vec<f32>,
    pub logits: Vec<f32>,
    pub probabilities: Vec<f32>,
    pub latency_ms: u64,
}

struct Engine {
    model: std::sync::Arc<LlamaModel>,
    context: LlamaContext,
    audio: audio::AudioModel,
    head: Option<audio::IntentHead>,
}

static ENGINE: OnceLock<Mutex<Option<Engine>>> = OnceLock::new();
static BACKBONE: Mutex<Option<std::sync::Arc<LlamaModel>>> = Mutex::new(None);
static LOADED: AtomicBool = AtomicBool::new(false);
static WARMUP_STARTED: AtomicBool = AtomicBool::new(false);

fn engine_slot() -> &'static Mutex<Option<Engine>> {
    ENGINE.get_or_init(|| Mutex::new(None))
}

fn env_path(key: &str) -> Option<PathBuf> {
    let value = std::env::var_os(key)?;
    let path = PathBuf::from(value);
    if path.as_os_str().is_empty() || !path.is_file() {
        None
    } else {
        Some(path)
    }
}

fn default_model_path(name: &str) -> Option<PathBuf> {
    let path = crate::runtime::init::get_models_dir()
        .join("jev")
        .join(name);
    path.is_file().then_some(path)
}

fn text_model_path() -> Option<PathBuf> {
    env_path("AI00_X_JEV_TEXT_MODEL").or_else(|| default_model_path("jev-tiny-heads-Q8_0.gguf"))
}

fn audio_model_path() -> Option<PathBuf> {
    env_path("AI00_X_JEV_AUDIO_MODEL").or_else(|| default_model_path("jev-audio-f32.safetensors"))
}

fn intent_head_path() -> Option<PathBuf> {
    env_path("AI00_X_JEV_INTENT_HEAD").or_else(|| default_model_path("jev-intent-head.safetensors"))
}

fn gpu_layers() -> i32 {
    std::env::var("AI00_X_JEV_GPU_LAYERS")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(0)
}

fn backbone() -> Result<std::sync::Arc<LlamaModel>, String> {
    let mut slot = BACKBONE.lock().map_err(|_| "Jev backbone lock poisoned")?;
    if let Some(model) = &*slot {
        return Ok(model.clone());
    }
    let path = text_model_path().ok_or("Jev text model is unavailable")?;
    let model = std::sync::Arc::new(LlamaModel::load(&path, gpu_layers())?);
    if model.n_embd != audio::TEXT_DIM {
        return Err(format!("Unexpected Jev embedding dimension: {}", model.n_embd));
    }
    *slot = Some(model.clone());
    Ok(model)
}

pub fn configured() -> bool {
    text_model_path().is_some() && audio_model_path().is_some()
}

pub fn status() -> JevStatus {
    let text = text_model_path();
    let audio = audio_model_path();
    let configured = text.is_some() && audio.is_some();
    let loaded = LOADED.load(Ordering::SeqCst);
    if configured && !loaded {
        trigger_warmup();
    }
    JevStatus {
        configured,
        text_model: text.map(|path| path.display().to_string()),
        audio_model: audio.map(|path| path.display().to_string()),
        loaded,
        gpu_layers: gpu_layers(),
        error: None,
    }
}

fn trigger_warmup() {
    if WARMUP_STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(|| {
        if let Err(error) = warmup() {
            log::warn!("[jev] warmup failed: {}", error);
        }
        WARMUP_STARTED.store(false, Ordering::SeqCst);
    });
}

pub fn warmup() -> Result<(), String> {
    if LOADED.load(Ordering::SeqCst) {
        return Ok(());
    }
    let mut slot = engine_slot()
        .lock()
        .map_err(|_| "Jev engine lock poisoned".to_string())?;
    ensure_engine(&mut slot)?;
    LOADED.store(true, Ordering::SeqCst);
    Ok(())
}

fn ensure_engine(slot: &mut Option<Engine>) -> Result<&mut Engine, String> {
    if slot.is_none() {
        let text = text_model_path().ok_or_else(|| "未配置 AI00_X_JEV_TEXT_MODEL".to_string())?;
        let audio_path =
            audio_model_path().ok_or_else(|| "未配置 AI00_X_JEV_AUDIO_MODEL".to_string())?;
        let started = Instant::now();
        let model = backbone()?;
        let threads = std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(4)
            .clamp(1, 8) as i32;
        let offload = gpu_layers() > 0;
        let head = intent_head_path()
            .map(|path| audio::load_intent_head(&path))
            .transpose()?;
        let embeddings = if head.is_some() { 1 } else { 0 };
        let context =
            LlamaContext::new_with_offload(&model, 2048, 1024, embeddings, threads, offload)?;
        let audio = audio::AudioModel::load(&audio_path)?;
        log::info!(
            "[jev] engine loaded in {} ms (text={}, audio={}, head={}, gpu_layers={})",
            started.elapsed().as_millis(),
            text.display(),
            audio_path.display(),
            head.is_some(),
            gpu_layers()
        );
        *slot = Some(Engine {
            model,
            context,
            audio,
            head,
        });
    }
    slot.as_mut()
        .ok_or_else(|| "Jev engine unavailable".to_string())
}

fn json_string(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_string())
}

/// Same compact JSON as `qwen_audio_jev.protocol.compact`.
fn request_json(question: &str, criteria: &[&str]) -> String {
    let criteria_json = criteria
        .iter()
        .map(|label| format!("{}:null", json_string(label)))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"state\":{{\"audio\":[{{\"id\":\"audio_0\",\"role\":\"input\"}}]}},\"model\":\"qwen-audio-jev\",\"questions\":{{\"q1\":{{\"type\":\"choice\",\"instructions\":{},\"criteria\":{{{}}}}}}}}}",
        json_string(question),
        criteria_json
    )
}

struct Prompt {
    prefix: Vec<LlamaToken>,
    suffix: Vec<LlamaToken>,
}

fn build_prompt(model: &LlamaModel, question: &str, criteria: &[&str]) -> Result<Prompt, String> {
    if criteria.len() < 2 {
        return Err("Jev choice needs at least two candidates".to_string());
    }
    let system = format!(
        "<|im_start|>system\n{}\n\n{}<|im_end|>\n",
        SYSTEM_PROMPT,
        request_json(question, criteria)
    );
    let mut prefix = model.tokenize(&system, false, true);
    prefix.extend(model.tokenize("<|im_start|>user\n", false, true));
    prefix.extend(model.tokenize("<|audio_start|>", false, true));
    let suffix = model.tokenize("<|audio_end|><decide>", false, true);

    if prefix.last() != Some(&AUDIO_START_ID) {
        return Err(format!(
            "Jev tokenizer mismatch: <|audio_start|> got {:?}",
            prefix.last()
        ));
    }
    if suffix != [AUDIO_END_ID, DECISION_TOKEN_ID] {
        return Err(format!("Jev tokenizer mismatch: suffix got {:?}", suffix));
    }
    Ok(Prompt { prefix, suffix })
}

fn positions_4d(start: i32, len: usize) -> Vec<i32> {
    let mut positions = Vec::with_capacity(len * 4);
    let range: Vec<i32> = (start..start + len as i32).collect();
    positions.extend_from_slice(&range);
    positions.extend_from_slice(&range);
    positions.extend_from_slice(&range);
    positions.extend(std::iter::repeat_n(0, len));
    positions
}

fn softmax(values: &mut [f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    values.iter().map(|value| value / sum).collect()
}

impl Engine {
    fn infer(
        &mut self,
        samples: &[f32],
        question: &str,
        criteria: &[&str],
    ) -> Result<(IntentGuess, DebugTrace), String> {
        let started = Instant::now();
        let encoding = self.audio.encode_detailed(samples)?;
        let embeddings = encoding.embeddings;
        let audio_tokens = embeddings.len() / audio::TEXT_DIM;
        if audio_tokens == 0 {
            return Err("没有生成音频 token".to_string());
        }
        let prompt = build_prompt(&self.model, question, criteria)?;
        let text_tokens = prompt.prefix.len() + prompt.suffix.len() + audio_tokens;

        self.context.clear_all_memory();
        self.context.n_tokens.set(0);
        self.context.decode_tokens(&prompt.prefix)?;

        let mut batch = LlamaBatch::new(audio_tokens * 4, audio::TEXT_DIM, 1, 4);
        let audio_positions = positions_4d(prompt.prefix.len() as i32, audio_tokens);
        batch.set_embd(&embeddings, &audio_positions, 0);
        self.context.decode(&mut batch)?;

        self.context.decode_tokens(&prompt.suffix)?;

        let count = criteria.len();
        let mut choice;
        let trace_logits;
        if let Some(head) = &self.head {
            if head.weight.nrows() != count {
                return Err(format!(
                    "Jev intent head has {} classes, expected {}",
                    head.weight.nrows(),
                    count
                ));
            }
            let hidden = self.context.get_last_embedding();
            if hidden.len() < audio::TEXT_DIM {
                return Err(format!(
                    "Jev decision hidden has {} values, expected {}",
                    hidden.len(),
                    audio::TEXT_DIM
                ));
            }
            choice = (0..count)
                .map(|index| {
                    let row = head.weight.row(index);
                    let mut value = head.bias[index];
                    for (weight, hidden) in row.iter().zip(hidden.iter()) {
                        value += weight * hidden;
                    }
                    value
                })
                .collect::<Vec<f32>>();
            trace_logits = choice.clone();
        } else {
            let logits = self.context.get_logits();
            if logits.len() < audio::DECISION_ROWS {
                return Err(format!(
                    "Jev output head has {} rows, expected at least {}",
                    logits.len(),
                    audio::DECISION_ROWS
                ));
            }
            choice = logits[..count].to_vec();
            for (index, value) in choice.iter_mut().enumerate() {
                *value += self.audio.decision_bias[index];
            }
            trace_logits = logits[..audio::DECISION_ROWS].to_vec();
        }
        let probabilities = softmax(&mut choice);
        let top = probabilities
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .unwrap_or(0);

        let latency_ms = started.elapsed().as_millis() as u64;
        let guess = IntentGuess {
            label: criteria[top].to_string(),
            probabilities: criteria
                .iter()
                .zip(probabilities.iter())
                .map(|(label, probability)| (label.to_string(), *probability))
                .collect(),
            source: "ajev-native".to_string(),
            latency_ms,
            audio_tokens,
            text_tokens,
        };
        let trace = DebugTrace {
            audio_tokens,
            mel_frames: encoding.mel_frames,
            prefix_ids: prompt.prefix.clone(),
            suffix_ids: prompt.suffix.clone(),
            mel: encoding.mel,
            audio_embeddings: embeddings,
            logits: trace_logits,
            probabilities,
            latency_ms,
        };
        Ok((guess, trace))
    }
}

pub fn classify(samples: &[f32]) -> Result<IntentGuess, String> {
    classify_with(DEFAULT_QUESTION, &DEFAULT_CRITERIA, samples)
}

pub fn classify_with(
    question: &str,
    criteria: &[&str],
    samples: &[f32],
) -> Result<IntentGuess, String> {
    if !configured() {
        return Err("Jev 原生语音意图未配置".to_string());
    }
    let mut slot = engine_slot()
        .lock()
        .map_err(|_| "Jev engine lock poisoned".to_string())?;
    let engine = ensure_engine(&mut slot)?;
    LOADED.store(true, Ordering::SeqCst);
    let guess = engine.infer(samples, question, criteria)?.0;
    log::info!(
        "[jev] intent={} confidence={:.3} audio_tokens={} latency={}ms",
        guess.label,
        guess
            .probabilities
            .get(&guess.label)
            .copied()
            .unwrap_or(0.0),
        guess.audio_tokens,
        guess.latency_ms
    );
    Ok(guess)
}

/// Hidden state at the last `<decide>` token of the most recent classify call.
pub fn last_hidden() -> Result<Vec<f32>, String> {
    let slot = engine_slot()
        .lock()
        .map_err(|_| "Jev engine lock poisoned".to_string())?;
    let engine = slot
        .as_ref()
        .ok_or_else(|| "Jev engine not loaded".to_string())?;
    Ok(engine.context.get_last_embedding().to_vec())
}

/// Dev-only alignment entry: returns the audio embeddings and decision logits.
pub fn debug_trace(
    question: &str,
    criteria: &[&str],
    samples: &[f32],
) -> Result<DebugTrace, String> {
    let mut slot = engine_slot()
        .lock()
        .map_err(|_| "Jev engine lock poisoned".to_string())?;
    let engine = ensure_engine(&mut slot)?;
    engine
        .infer(samples, question, criteria)
        .map(|value| value.1)
}

pub fn read_wav_16k(path: &std::path::Path) -> Result<Vec<f32>, String> {
    let mut reader =
        hound::WavReader::open(path).map_err(|e| format!("Failed to open WAV: {}", e))?;
    let spec = reader.spec();
    if spec.sample_rate != audio::SAMPLE_RATE as u32 {
        return Err(format!("WAV must be 16 kHz, got {} Hz", spec.sample_rate));
    }
    let mut samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|value| value.map_err(|e| format!("WAV read failed: {}", e)))
            .collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|value| {
                    value
                        .map(|sample| sample as f32 * scale)
                        .map_err(|e| format!("WAV read failed: {}", e))
                })
                .collect::<Result<_, _>>()?
        }
    };
    if spec.channels > 1 {
        let channels = spec.channels as usize;
        samples = samples
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect();
    }
    Ok(samples)
}
