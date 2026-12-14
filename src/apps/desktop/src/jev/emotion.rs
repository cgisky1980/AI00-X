//! 灵动岛助手回复情绪：RWKV 3B mean-hidden + 冻结线性头。
//!
//! 与文字意图共用骨干，但使用独立的提示词与头文件（8 类）：
//! neutral / happy / excited / curious / thinking / concerned / sad / surprised。
//! 训练脚本见 `client/scripts/jev/train_rwkv_emotion_head.py`。

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::engine;

const LABELS: [&str; 8] = [
    "neutral",
    "happy",
    "excited",
    "curious",
    "thinking",
    "concerned",
    "sad",
    "surprised",
];
const PROMPT_PREFIX: &str = "System: Classify the assistant reply's emotional tone for the desktop avatar. Labels: neutral, happy, excited, curious, thinking, concerned, sad, surprised. Choose the closest one.\n\nUser: ";
const PROMPT_SUFFIX: &str = "\n\nAssistant: {\"emotion\": \"";
const MAX_TOKENS: usize = 512;
const MAX_PAYLOAD_BYTES: usize = 16_384;
const HIDDEN_DIM: usize = engine::HIDDEN_DIM;

#[derive(Debug, Clone, Serialize)]
pub struct EmotionGuess {
    pub label: String,
    pub probabilities: BTreeMap<String, f32>,
    pub latency_ms: u64,
    pub text_tokens: usize,
}

#[derive(Deserialize)]
struct HeadFile {
    kind: String,
    mean: Vec<f32>,
    scale: Vec<f32>,
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
    labels: Vec<String>,
}

struct Head {
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
    labels: Vec<String>,
}

static HEAD: Mutex<Option<std::sync::Arc<Head>>> = Mutex::new(None);

fn head_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("AI00_X_ISLAND_EMOTION_HEAD") {
        let path = PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    let path = crate::runtime::get_models_dir()
        .join("jev")
        .join("emotion-head.json");
    path.is_file().then_some(path)
}

pub fn configured() -> bool {
    engine::configured() && head_path().is_some()
}

fn load_head() -> Result<std::sync::Arc<Head>, String> {
    let mut slot = HEAD.lock().map_err(|_| "情绪头锁已损坏")?;
    if let Some(head) = &*slot {
        return Ok(head.clone());
    }
    let path = head_path().ok_or("灵动岛情绪头未安装")?;
    let bytes = std::fs::read(&path).map_err(|e| format!("读取情绪头失败: {e}"))?;
    let file: HeadFile =
        serde_json::from_slice(&bytes).map_err(|e| format!("情绪头格式无效: {e}"))?;
    let shape_ok = file.kind == "linear"
        && file.mean.len() == HIDDEN_DIM
        && file.scale.len() == HIDDEN_DIM
        && file.weight.len() == file.labels.len()
        && file.weight.iter().all(|row| row.len() == HIDDEN_DIM)
        && file.bias.len() == file.labels.len()
        && file.labels == LABELS;
    if !shape_ok {
        return Err("情绪头维度或标签与 RWKV 3B 不匹配".to_string());
    }
    let head = std::sync::Arc::new(Head {
        weight: file.weight,
        bias: file.bias,
        labels: file.labels,
    });
    *slot = Some(head.clone());
    Ok(head)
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

fn validate_payload(payload: &str) -> Result<(), String> {
    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err("情绪输入过长".to_string());
    }
    let value: serde_json::Value =
        serde_json::from_str(payload).map_err(|e| format!("情绪输入不是合法 JSON: {e}"))?;
    let text = value
        .get("text")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    if text.trim().is_empty() {
        return Err("情绪输入缺少 text".to_string());
    }
    Ok(())
}

/// 对助手回复文本做 8 类情绪分类。模型未加载时返回错误，由前端保持原表情。
pub async fn classify_reply(payload: &str) -> Result<EmotionGuess, String> {
    validate_payload(payload)?;
    let head = load_head()?;
    if !engine::configured() {
        return Err("JEV 0.1B 情绪模型未安装".to_string());
    }
    let started = Instant::now();
    let prompt = format!("{PROMPT_PREFIX}{payload}{PROMPT_SUFFIX}");
    let (hidden, tokens) = engine::mean_hidden(prompt, MAX_TOKENS).await?;
    let features = crate::rwkv_llm::MeanHidden { hidden, tokens };
    if features.hidden.len() != HIDDEN_DIM || !features.hidden.iter().all(|x| x.is_finite()) {
        return Err(format!(
            "情绪特征维度 {}，期望 {HIDDEN_DIM}",
            features.hidden.len()
        ));
    }
    let mut logits: Vec<f32> = head
        .weight
        .iter()
        .zip(&head.bias)
        .map(|(row, bias)| {
            bias + row
                .iter()
                .zip(&features.hidden)
                .map(|(weight, hidden)| weight * hidden)
                .sum::<f32>()
        })
        .collect();
    if !logits.iter().all(|x| x.is_finite()) {
        return Err("情绪分类 logits 非法".to_string());
    }
    let probabilities = softmax(&mut logits);
    let (top, _) = probabilities
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .ok_or("情绪分类无输出")?;
    let guess = EmotionGuess {
        label: head.labels[top].clone(),
        probabilities: LABELS
            .map(String::from)
            .into_iter()
            .zip(probabilities)
            .collect(),
        latency_ms: started.elapsed().as_millis() as u64,
        text_tokens: features.tokens,
    };
    log::info!(
        "[jev] emotion={} confidence={:.3} text_tokens={} latency={}ms",
        guess.label,
        guess
            .probabilities
            .get(&guess.label)
            .copied()
            .unwrap_or(0.0),
        guess.text_tokens,
        guess.latency_ms
    );
    Ok(guess)
}
