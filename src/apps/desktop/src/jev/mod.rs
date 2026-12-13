//! 灵动岛文本意图：RWKV 3B mean-hidden + 冻结线性头。
//!
//! 语音只做 ASR 转写，意图统一走文字侧。训练与推理共用 `spec-base-seedq`
//! 提示词（见 `参考/2026-12-09-灵动岛意图路由-RWKV3B决策头实验.md`）：
//! payload 是前端按训练同序构造的紧凑 JSON，这里原样拼接，不重新序列化。

pub mod capture;
pub mod emotion;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::rwkv_llm;

const LEGACY_LABELS: [&str; 9] = [
    "qa", "vision", "desktop", "navigate", "delegate", "followup", "projects", "tasks", "clarify",
];
pub const LABELS: [&str; 8] = [
    "qa", "desktop", "navigate", "delegate", "followup", "projects", "tasks", "clarify",
];
const PROMPT_PREFIX: &str = "System: Classify the user's request for the desktop assistant. Use any supplied context.\n\nUser: ";
const PROMPT_SUFFIX: &str = "\n\nAssistant: {\"label\": \"";
/// 与训练特征提取的 MAX_TOKENS 同口径。
const MAX_TOKENS: usize = 512;
const MAX_PAYLOAD_BYTES: usize = 16_384;
const HIDDEN_DIM: usize = 2560;

#[derive(Debug, Clone, Serialize)]
pub struct IntentGuess {
    pub label: String,
    pub probabilities: BTreeMap<String, f32>,
    pub source: String,
    pub latency_ms: u64,
    pub text_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct JevStatus {
    pub configured: bool,
    pub loaded: bool,
    pub model: Option<String>,
    pub head: Option<String>,
    pub error: Option<String>,
}

/// 训练脚本导出的线性头：weight/bias 已折入标准化，推理直接 `W h + b`。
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
    if let Some(path) = std::env::var_os("AI00_X_ISLAND_INTENT_HEAD") {
        let path = PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    let path = crate::runtime::get_models_dir()
        .join("jev")
        .join("island-intent-head.json");
    path.is_file().then_some(path)
}

pub fn configured() -> bool {
    rwkv_llm::has_local_model() && head_path().is_some()
}

pub fn status() -> JevStatus {
    JevStatus {
        configured: configured(),
        loaded: rwkv_llm::is_llm_initialized(),
        model: rwkv_llm::current_model_path(),
        head: head_path().map(|path| path.display().to_string()),
        error: None,
    }
}

/// 岛打开时的预热：本地模型/意图头不齐就直接跳过，失败不阻塞调用方。
pub fn warmup() {
    if !configured() || rwkv_llm::is_llm_initialized() {
        return;
    }
    tauri::async_runtime::spawn(async {
        if let Err(error) = rwkv_llm::init_engine_internal(None, None, None).await {
            log::warn!("[jev] RWKV intent warmup failed: {error}");
        }
    });
}

fn load_head() -> Result<std::sync::Arc<Head>, String> {
    let mut slot = HEAD.lock().map_err(|_| "Jev head lock poisoned")?;
    if let Some(head) = &*slot {
        return Ok(head.clone());
    }
    let path = head_path().ok_or("灵动岛意图头未安装")?;
    let bytes = std::fs::read(&path).map_err(|e| format!("读取意图头失败: {e}"))?;
    let file: HeadFile =
        serde_json::from_slice(&bytes).map_err(|e| format!("意图头格式无效: {e}"))?;
    let shape_ok = file.kind == "linear"
        && file.mean.len() == HIDDEN_DIM
        && file.scale.len() == HIDDEN_DIM
        && file.weight.len() == file.labels.len()
        && file.weight.iter().all(|row| row.len() == HIDDEN_DIM)
        && file.bias.len() == file.labels.len()
        && (file.labels == LABELS || file.labels == LEGACY_LABELS);
    if !shape_ok {
        return Err("意图头维度或标签与 RWKV 3B 不匹配".to_string());
    }
    let head = std::sync::Arc::new(Head {
        weight: file.weight,
        bias: file.bias,
        labels: file.labels,
    });
    *slot = Some(head.clone());
    Ok(head)
}

fn validate_payload(payload: &str) -> Result<(), String> {
    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err("意图输入过长".to_string());
    }
    let value: serde_json::Value =
        serde_json::from_str(payload).map_err(|e| format!("意图输入不是合法 JSON: {e}"))?;
    let text = value
        .get("text")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    if text.trim().is_empty() {
        return Err("意图输入缺少 text".to_string());
    }
    Ok(())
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

/// 文字意图分类。模型未加载时触发后台预热并立即返回错误，由前端回退到对话路由。
pub async fn classify_island(payload: &str) -> Result<IntentGuess, String> {
    validate_payload(payload)?;
    let head = load_head()?;
    if !rwkv_llm::is_llm_initialized() {
        warmup();
        return Err("RWKV 意图模型加载中".to_string());
    }
    let started = Instant::now();
    let prompt = format!("{PROMPT_PREFIX}{payload}{PROMPT_SUFFIX}");
    let features = rwkv_llm::rwkv_mean_hidden(prompt, MAX_TOKENS).await?;
    if features.hidden.len() != HIDDEN_DIM || !features.hidden.iter().all(|x| x.is_finite()) {
        return Err(format!(
            "意图特征维度 {}，期望 {HIDDEN_DIM}",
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
        return Err("意图分类 logits 非法".to_string());
    }
    let mut probabilities = softmax(&mut logits);
    if head.labels.len() == LEGACY_LABELS.len() {
        let image_qa = probabilities.remove(1);
        probabilities[0] += image_qa;
    }
    let (top, _) = probabilities
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .ok_or("意图分类无输出")?;
    let probabilities: BTreeMap<_, _> = LABELS
        .map(String::from)
        .into_iter()
        .zip(probabilities)
        .collect();
    let guess = IntentGuess {
        label: LABELS[top].into(),
        probabilities,
        source: "rwkv-text".to_string(),
        latency_ms: started.elapsed().as_millis() as u64,
        text_tokens: features.tokens,
    };
    log::info!(
        "[jev] intent={} confidence={:.3} text_tokens={} latency={}ms",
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
