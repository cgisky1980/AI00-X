//! Frozen Jev text features and externally supplied linear classifiers.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use safetensors::SafeTensors;
use serde::Deserialize;

use super::{
    audio, backbone, default_model_path, gpu_layers, softmax, IntentGuess, DECISION_TOKEN_ID,
};
use crate::asr::llama::LlamaContext;

pub const ISLAND_LABELS: &[&str] = &[
    "qa", "vision", "desktop", "navigate", "delegate", "followup", "projects", "tasks", "clarify",
];
const ISLAND_PREFIX: &str = "<|im_start|>system\nClassify the user's request for the desktop assistant. Use any supplied context.<|im_end|>\n<|im_start|>user\n";
const ISLAND_PAIRED_PREFIX: &str = "<|im_start|>system\n按请求和上下文分类。只打开明确网址→navigate；打开后点击→desktop。问现有任务进度→tasks；继续该任务→followup；要求产出新文件→delegate。问项目而非任务→projects；已有图片且问图→vision；需要的图片缺失或多个候选无法区分→clarify；解释概念→qa。<|im_end|>\n<|im_start|>user\n";

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Classifier {
    Island,
    Sentiment,
    Priority,
    DocumentType,
    Feedback,
    CodeIntent,
    Safety,
}

impl Classifier {
    fn spec(self) -> (&'static str, &'static [&'static str], &'static str) {
        match self {
            Self::Island => ("island", ISLAND_LABELS, ISLAND_PREFIX),
            Self::Sentiment => ("sentiment", &["positive", "neutral", "negative"], "<|im_start|>system\nClassify the sentiment of this message.<|im_end|>\n<|im_start|>user\n"),
            Self::Priority => ("priority", &["urgent", "high", "normal", "low"], "<|im_start|>system\nClassify the priority of this task.<|im_end|>\n<|im_start|>user\n"),
            Self::DocumentType => ("document_type", &["code", "doc", "config", "data", "test", "other"], "<|im_start|>system\nClassify the type of this document.<|im_end|>\n<|im_start|>user\n"),
            Self::Feedback => ("feedback", &["bug", "feature", "question", "praise", "other"], "<|im_start|>system\nClassify the user's feedback.<|im_end|>\n<|im_start|>user\n"),
            Self::CodeIntent => ("code_intent", &["add", "delete", "modify", "query", "refactor", "fix"], "<|im_start|>system\nClassify the intent of this code change.<|im_end|>\n<|im_start|>user\n"),
            Self::Safety => ("safety", &["safe", "review", "block"], "<|im_start|>system\nClassify whether this input should be allowed, sent to human review, or blocked.<|im_end|>\n<|im_start|>user\n"),
        }
    }
}

pub struct LinearHead {
    classifier: Classifier,
    prefix: &'static str,
    tensors: audio::IntentHead,
}

impl LinearHead {
    pub fn load(classifier: Classifier, path: &Path) -> Result<Self, String> {
        let (_, labels, prefix) = classifier.spec();
        let bytes = std::fs::read(path).map_err(|e| format!("Could not read Jev head: {e}"))?;
        let (_, header) = SafeTensors::read_metadata(&bytes).map_err(|e| e.to_string())?;
        let metadata = header
            .metadata()
            .as_ref()
            .ok_or("Missing Jev head metadata")?;
        let stored: Vec<String> =
            serde_json::from_str(metadata.get("labels").ok_or("Missing Jev labels")?)
                .map_err(|e| e.to_string())?;
        let stored_prefix = metadata.get("prompt_prefix").map(String::as_str);
        let prefix =
            if classifier == Classifier::Island && stored_prefix == Some(ISLAND_PAIRED_PREFIX) {
                ISLAND_PAIRED_PREFIX
            } else {
                prefix
            };
        if stored != labels
            || stored_prefix != Some(prefix)
            || metadata
                .get("prompt_suffix")
                .is_some_and(|suffix| !suffix.is_empty())
        {
            return Err("Jev head labels or prompt do not match classifier".into());
        }
        let data = SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
        let weight = audio::load_matrix(&data, "weight", (labels.len(), audio::TEXT_DIM))?;
        let bias = audio::load_vector(&data, "bias", labels.len())?;
        if !weight.iter().chain(bias.iter()).all(|x| x.is_finite()) {
            return Err("Jev head contains non-finite parameters".into());
        }
        Ok(Self {
            classifier,
            prefix,
            tensors: audio::IntentHead { weight, bias },
        })
    }
}

static CONTEXT: Mutex<Option<LlamaContext>> = Mutex::new(None);

pub fn predict(head: &LinearHead, json: &str) -> Result<IntentGuess, String> {
    let (_, labels, _) = head.classifier.spec();
    let prefix = head.prefix;
    let payload: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let text = payload
        .get("text")
        .and_then(serde_json::Value::as_str)
        .ok_or("Missing text")?;
    if text.trim().is_empty() {
        return Err("Missing text".into());
    }
    if json.contains("<decide>") || json.contains("<|im_start|>") || json.contains("<|im_end|>") {
        return Err("Jev input contains reserved tokens".into());
    }
    if json.len() > 16_384 {
        return Err("Jev input is too long".into());
    }
    let start = Instant::now();
    let model = backbone()?;
    let tokens = model.tokenize(&format!("{prefix}{json}<decide>"), false, true);
    if tokens.last() != Some(&DECISION_TOKEN_ID)
        || tokens
            .iter()
            .filter(|&&token| token == DECISION_TOKEN_ID)
            .count()
            != 1
        || tokens.len() > 1024
    {
        return Err("Jev token sequence is invalid or too long".into());
    }
    let mut slot = CONTEXT
        .lock()
        .map_err(|_| "Jev text context lock poisoned")?;
    if slot.is_none() {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) as i32;
        *slot = Some(LlamaContext::new_with_offload(
            &model,
            1024,
            1024,
            1,
            threads,
            gpu_layers() > 0,
        )?);
    }
    let context = slot.as_mut().ok_or("Jev text context unavailable")?;
    context.clear_all_memory();
    context.n_tokens.set(0);
    context.decode_tokens(&tokens)?;
    let hidden = context.get_last_embedding();
    if hidden.len() != audio::TEXT_DIM || !hidden.iter().all(|x| x.is_finite()) {
        return Err("Invalid Jev text embedding".into());
    }
    let mut logits: Vec<f32> = head
        .tensors
        .weight
        .outer_iter()
        .zip(head.tensors.bias.iter())
        .map(|(row, bias)| bias + row.iter().zip(hidden).map(|(w, h)| w * h).sum::<f32>())
        .collect();
    if !logits.iter().all(|x| x.is_finite()) {
        return Err("Invalid Jev classifier logits".into());
    }
    let probabilities = softmax(&mut logits);
    let (top, _) = probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .ok_or("Missing Jev classification")?;
    let probabilities: BTreeMap<_, _> = labels
        .iter()
        .map(|s| s.to_string())
        .zip(probabilities)
        .collect();
    Ok(IntentGuess {
        label: labels[top].into(),
        probabilities,
        source: "jev-text".into(),
        latency_ms: start.elapsed().as_millis() as u64,
        audio_tokens: 0,
        text_tokens: tokens.len(),
    })
}

pub fn classify(classifier: Classifier, payload: &str) -> Result<IntentGuess, String> {
    static HEADS: Mutex<Option<HashMap<Classifier, std::sync::Arc<LinearHead>>>> = Mutex::new(None);
    let (name, _, _) = classifier.spec();
    let head = {
        let mut slot = HEADS.lock().map_err(|_| "Jev head cache lock poisoned")?;
        let heads = slot.get_or_insert_with(HashMap::new);
        if let Some(head) = heads.get(&classifier) {
            head.clone()
        } else {
            let path = default_model_path(&format!("{name}-text-head.safetensors"))
                .ok_or_else(|| format!("Jev {name} classifier is not installed"))?;
            let head = std::sync::Arc::new(LinearHead::load(classifier, &path)?);
            heads.insert(classifier, head.clone());
            head
        }
    };
    predict(&head, payload)
}
