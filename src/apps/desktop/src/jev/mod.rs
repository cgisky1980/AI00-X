//! 灵动岛文本意图：RWKV 3B mean-hidden + 冻结线性头。
//!
//! 语音只做 ASR 转写，意图统一走文字侧。训练与推理共用 `spec-base-seedq`
//! 提示词（见 `参考/2026-12-09-灵动岛意图路由-RWKV3B决策头实验.md`）：
//! payload 是前端按训练同序构造的紧凑 JSON，这里原样拼接，不重新序列化。

pub mod capture;
pub mod emotion;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::rwkv_llm;

const LEGACY_LABELS: [&str; 9] = [
    "qa", "vision", "desktop", "navigate", "delegate", "followup", "projects", "tasks", "clarify",
];
pub const LABELS: [&str; 8] = [
    "qa", "desktop", "navigate", "delegate", "followup", "projects", "tasks", "clarify",
];
/// 两级路由头：JEV-1 决定助手/工具/动作/工作台，JEV-2 只在工作台分支细分。
const ROUTE_LABELS: [&str; 4] = ["chat", "tool", "action", "workbench"];
const WORKBENCH_LABELS: [&str; 3] = ["delegate", "projects", "tasks"];
/// route 头置信度低于该值时回退旧九类头（eval 330 条中约 2.1% 流量）。
const ROUTE_MIN_CONFIDENCE: f32 = 0.5;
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
    /// `route-v1` = 两级头；`legacy-v1` = 旧九类头（低置信度回退）。
    pub head: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sub_label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sub_probabilities: Option<BTreeMap<String, f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub legacy_probabilities: Option<BTreeMap<String, f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub continuation: Option<Dimension>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completeness: Option<Dimension>,
    /// 可分发 JEV 包的版本元数据。旧的未带 manifest 的安装保持为空。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_version: Option<String>,
    pub latency_ms: u64,
    pub text_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Dimension {
    label: String,
    confidence: f32,
    probabilities: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct JevStatus {
    pub configured: bool,
    pub loaded: bool,
    pub model: Option<String>,
    pub head: Option<String>,
    pub workbench_head: Option<String>,
    pub legacy_head: Option<String>,
    pub manifest: Option<String>,
    pub model_version: Option<String>,
    pub feature_version: Option<String>,
    pub locale: Option<String>,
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

/// JEV 可分发包的清单。清单是可选的，旧安装没有它时继续使用既有文件布局。
/// 带清单的安装必须通过哈希校验，避免只替换一个头文件造成模型/特征协议错配。
#[derive(Debug, Clone, Default, Deserialize)]
struct JevManifest {
    #[serde(default)]
    model_version: Option<String>,
    #[serde(default)]
    feature_version: Option<String>,
    #[serde(default)]
    locale: Option<String>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    files: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
struct ManifestInfo {
    path: PathBuf,
    value: JevManifest,
}

struct Head {
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
    labels: Vec<String>,
}

/// 各头共享一次 RWKV 前向，legacy 同时提供动作细分和旧版续办概率。
struct Heads {
    route: Option<std::sync::Arc<Head>>,
    workbench: Option<std::sync::Arc<Head>>,
    legacy: Option<std::sync::Arc<Head>>,
}

static HEADS: Mutex<Option<std::sync::Arc<Heads>>> = Mutex::new(None);

fn manifest_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("AI00_X_JEV_MANIFEST") {
        let path = PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    let path = crate::runtime::get_models_dir()
        .join("jev")
        .join("manifest.json");
    path.is_file().then_some(path)
}

fn valid_manifest_file_name(name: &str) -> bool {
    let path = Path::new(name);
    path.components().count() == 1
        && path.file_name().and_then(|v| v.to_str()) == Some(name)
        && !name.is_empty()
}

fn read_manifest() -> Result<Option<ManifestInfo>, String> {
    let Some(path) = manifest_path() else {
        return Ok(None);
    };
    let bytes = std::fs::read(&path).map_err(|e| format!("读取 JEV manifest 失败: {e}"))?;
    let value: JevManifest =
        serde_json::from_slice(&bytes).map_err(|e| format!("JEV manifest 格式无效: {e}"))?;
    if value.enabled == Some(false) {
        return Err("JEV manifest 已禁用候选版本".to_string());
    }
    if let Some(locale) = &value.locale {
        let normalized = locale.split(['-', '_']).next().unwrap_or("");
        if normalized.is_empty() || normalized.len() > 16 {
            return Err("JEV manifest locale 无效".to_string());
        }
    }
    let root = path.parent().unwrap_or_else(|| Path::new("."));
    for (name, expected) in &value.files {
        if !valid_manifest_file_name(name)
            || expected.len() != 64
            || !expected.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(format!("JEV manifest 文件项无效: {name}"));
        }
        let file = root.join(name);
        let actual = std::fs::read(&file)
            .map(|content| format!("{:x}", Sha256::digest(content)))
            .map_err(|e| format!("读取 JEV manifest 文件 {name} 失败: {e}"))?;
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(format!("JEV manifest 哈希不匹配: {name}"));
        }
    }
    Ok(Some(ManifestInfo { path, value }))
}

fn manifest_info() -> Option<ManifestInfo> {
    match read_manifest() {
        Ok(value) => value,
        Err(error) => {
            log::warn!("[jev] manifest ignored: {error}");
            None
        }
    }
}

fn head_path(env: &str, file: &str) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(env) {
        let path = PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    let path = match read_manifest() {
        Ok(Some(manifest)) => manifest.value.files.get(file).map(|_| {
            manifest
                .path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(file)
        }),
        Ok(None) => Some(crate::runtime::get_models_dir().join("jev").join(file)),
        Err(error) => {
            log::warn!("[jev] refusing heads from invalid manifest: {error}");
            None
        }
    }?;
    path.is_file().then_some(path)
}

fn route_head_path() -> Option<PathBuf> {
    head_path("AI00_X_ISLAND_ROUTE_HEAD", "island-route-head.json")
}

fn workbench_head_path() -> Option<PathBuf> {
    head_path("AI00_X_ISLAND_WORKBENCH_HEAD", "island-workbench-head.json")
}

fn legacy_head_path() -> Option<PathBuf> {
    head_path("AI00_X_ISLAND_INTENT_HEAD", "island-intent-head.json")
}

pub fn configured() -> bool {
    rwkv_llm::has_local_model()
        && read_manifest().is_ok()
        && (route_head_path().is_some() || legacy_head_path().is_some())
}

pub fn status() -> JevStatus {
    let manifest_info = manifest_info();
    let manifest_error = read_manifest().err();
    let route = route_head_path();
    let legacy = legacy_head_path();
    let head = route.clone().or_else(|| legacy.clone());
    JevStatus {
        configured: configured(),
        loaded: rwkv_llm::is_llm_initialized(),
        model: rwkv_llm::current_model_path(),
        head: head.map(|path| path.display().to_string()),
        workbench_head: workbench_head_path().map(|path| path.display().to_string()),
        legacy_head: legacy.map(|path| path.display().to_string()),
        manifest: manifest_info
            .as_ref()
            .map(|value| value.path.display().to_string()),
        model_version: manifest_info
            .as_ref()
            .and_then(|value| value.value.model_version.clone()),
        feature_version: manifest_info
            .as_ref()
            .and_then(|value| value.value.feature_version.clone()),
        locale: manifest_info
            .as_ref()
            .and_then(|value| value.value.locale.clone()),
        error: manifest_error,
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

fn load_head_file(path: &Path, expected: &[&str], allow_legacy: bool) -> Result<Head, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读取意图头失败: {e}"))?;
    let file: HeadFile =
        serde_json::from_slice(&bytes).map_err(|e| format!("意图头格式无效: {e}"))?;
    let labels_ok = file.labels == expected || (allow_legacy && file.labels == LEGACY_LABELS);
    let shape_ok = file.kind == "linear"
        && file.mean.len() == HIDDEN_DIM
        && file.scale.len() == HIDDEN_DIM
        && file.weight.len() == file.labels.len()
        && file.weight.iter().all(|row| row.len() == HIDDEN_DIM)
        && file.bias.len() == file.labels.len()
        && labels_ok;
    if !shape_ok {
        return Err(format!(
            "意图头维度或标签与 RWKV 3B 不匹配: {}",
            path.display()
        ));
    }
    Ok(Head {
        weight: file.weight,
        bias: file.bias,
        labels: file.labels,
    })
}

fn optional_head(
    name: &str,
    path: Option<PathBuf>,
    labels: &[&str],
    allow_legacy: bool,
) -> Option<std::sync::Arc<Head>> {
    match load_head_file(&path?, labels, allow_legacy) {
        Ok(head) => Some(std::sync::Arc::new(head)),
        Err(error) => {
            log::warn!("[jev] {name} head ignored: {error}");
            None
        }
    }
}

fn dimension_head(name: &str, labels: &[&str]) -> Option<std::sync::Arc<Head>> {
    let key = format!("AI00_X_JEV_{}", name.to_ascii_uppercase());
    if std::env::var("AI00_X_JEV_MULTIDIM").as_deref() != Ok("1")
        || std::env::var(&key).as_deref() != Ok("1")
    {
        return None;
    }
    let path = head_path(&format!("{key}_HEAD"), &format!("island-{name}-head.json"));
    optional_head(name, path, labels, false)
}

fn load_heads() -> Result<std::sync::Arc<Heads>, String> {
    // 先校验清单，再解析任何头文件。清单存在但禁用或损坏时整个候选包失效，
    // 避免半套新头与旧头混用。
    let _manifest = read_manifest()?;
    let mut slot = HEADS.lock().map_err(|_| "Jev head lock poisoned")?;
    if let Some(heads) = &*slot {
        return Ok(heads.clone());
    }
    // 主路由损坏时仍可用旧头；二级头缺失时不产生子标签，由宿主追问。
    let route = optional_head("route", route_head_path(), &ROUTE_LABELS, false);
    let workbench = optional_head("workbench", workbench_head_path(), &WORKBENCH_LABELS, false);
    let legacy = optional_head("legacy", legacy_head_path(), &LABELS, true);
    if route.is_none() && legacy.is_none() {
        return Err("灵动岛意图头未安装或不可用".to_string());
    }
    let heads = std::sync::Arc::new(Heads {
        route,
        workbench,
        legacy,
    });
    *slot = Some(heads.clone());
    Ok(heads)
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

fn score(head: &Head, hidden: &[f32]) -> Result<Vec<f32>, String> {
    let mut logits: Vec<f32> = head
        .weight
        .iter()
        .zip(&head.bias)
        .map(|(row, bias)| {
            bias + row
                .iter()
                .zip(hidden)
                .map(|(weight, value)| weight * value)
                .sum::<f32>()
        })
        .collect();
    if !logits.iter().all(|x| x.is_finite()) {
        return Err("意图分类 logits 非法".to_string());
    }
    Ok(softmax(&mut logits))
}

fn top_index(probabilities: &[f32]) -> Result<usize, String> {
    probabilities
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .ok_or_else(|| "意图分类无输出".to_string())
}

fn probability_map(labels: &[String], probabilities: &[f32]) -> BTreeMap<String, f32> {
    labels
        .iter()
        .cloned()
        .zip(probabilities.iter().copied())
        .collect()
}

fn dimension(head: Option<&Head>, hidden: &[f32]) -> Option<Dimension> {
    let head = head?;
    let mut scores = score(head, hidden).ok()?;
    let labels = if head.labels.len() == LEGACY_LABELS.len() {
        let vision = scores.remove(1);
        scores[0] += vision;
        LABELS.map(String::from).to_vec()
    } else {
        head.labels.clone()
    };
    let top = top_index(&scores).ok()?;
    Some(Dimension {
        label: labels[top].clone(),
        confidence: scores[top],
        probabilities: probability_map(&labels, &scores),
    })
}

/// 文字意图分类。模型未加载时触发后台预热并立即返回错误，由前端回退到对话路由。
pub async fn classify_island(payload: &str) -> Result<IntentGuess, String> {
    classify_island_for_locale(payload, None).await
}

fn chinese_locale(locale: Option<&str>) -> bool {
    locale
        .and_then(|s| s.split(['-', '_']).next())
        .is_some_and(|s| s.eq_ignore_ascii_case("zh"))
}

pub async fn classify_island_for_locale(
    payload: &str,
    locale: Option<&str>,
) -> Result<IntentGuess, String> {
    validate_payload(payload)?;
    let heads = load_heads()?;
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

    let mut head_name = "legacy-v1";
    let legacy = dimension(heads.legacy.as_deref(), &features.hidden);
    let mut sub_label = None;
    let mut sub_probabilities = None;
    let mut chosen: Option<(String, BTreeMap<String, f32>, f32)> = None;
    if let Some(route) = &heads.route {
        let probabilities = score(route, &features.hidden)?;
        let top = top_index(&probabilities)?;
        let confidence = probabilities[top];
        // 低置信度且旧头可用时留给 legacy 兜底；旧头缺失则仍用 route 结果。
        if confidence >= ROUTE_MIN_CONFIDENCE || heads.legacy.is_none() {
            head_name = "route-v1";
            let label = route.labels[top].clone();
            if label == "action" {
                if let Some(aux) = legacy
                    .as_ref()
                    .filter(|a| matches!(a.label.as_str(), "desktop" | "navigate"))
                {
                    sub_label = Some(aux.label.clone());
                    sub_probabilities = Some(aux.probabilities.clone());
                }
            } else if label == "workbench" {
                if let Some(workbench) = &heads.workbench {
                    let workbench_probabilities = score(workbench, &features.hidden)?;
                    let sub_top = top_index(&workbench_probabilities)?;
                    sub_label = Some(workbench.labels[sub_top].clone());
                    sub_probabilities =
                        Some(probability_map(&workbench.labels, &workbench_probabilities));
                }
            }
            chosen = Some((
                label,
                probability_map(&route.labels, &probabilities),
                confidence,
            ));
        }
    }
    let (label, probabilities, confidence) = match chosen {
        Some(value) => value,
        None => {
            let aux = legacy.as_ref().ok_or("灵动岛意图头不可用")?;
            (aux.label.clone(), aux.probabilities.clone(), aux.confidence)
        }
    };
    // locale 是界面设置，不能加入特征提示词，也不能从本轮文字猜测。
    static CONTINUATION: std::sync::OnceLock<Option<std::sync::Arc<Head>>> =
        std::sync::OnceLock::new();
    static COMPLETENESS: std::sync::OnceLock<Option<std::sync::Arc<Head>>> =
        std::sync::OnceLock::new();
    let (continuation, completeness) = if chinese_locale(locale) {
        let c = CONTINUATION.get_or_init(|| dimension_head("continuation", &["new", "followup"]));
        let m =
            COMPLETENESS.get_or_init(|| dimension_head("completeness", &["complete", "missing"]));
        (
            dimension(c.as_deref(), &features.hidden),
            dimension(m.as_deref(), &features.hidden),
        )
    } else {
        (None, None)
    };
    let guess = IntentGuess {
        legacy_probabilities: legacy.map(|a| a.probabilities),
        continuation,
        completeness,
        model_version: manifest_info()
            .as_ref()
            .and_then(|value| value.value.model_version.clone()),
        feature_version: manifest_info()
            .as_ref()
            .and_then(|value| value.value.feature_version.clone()),
        label,
        probabilities,
        source: "rwkv-text".to_string(),
        head: head_name.to_string(),
        sub_label,
        sub_probabilities,
        latency_ms: started.elapsed().as_millis() as u64,
        text_tokens: features.tokens,
    };
    log::info!(
        "[jev] head={} intent={} confidence={:.3} sub={:?} text_tokens={} latency={}ms",
        guess.head,
        guess.label,
        confidence,
        guess.sub_label,
        guess.text_tokens,
        guess.latency_ms
    );
    Ok(guess)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chinese_heads_require_explicit_locale() {
        for locale in ["zh", "zh-CN", "ZH_TW"] {
            assert!(chinese_locale(Some(locale)));
        }
        for locale in [None, Some("en-US"), Some("ja"), Some("zhx")] {
            assert!(!chinese_locale(locale));
        }
    }

    #[test]
    fn optional_dimension_uses_shared_hidden() {
        let mut head = Head {
            labels: vec!["new".into(), "followup".into()],
            weight: vec![vec![0.0], vec![1.0]],
            bias: vec![0.0, 0.0],
        };
        assert!(dimension(None, &[1.0]).is_none());
        let result = dimension(Some(&head), &[2.0]).unwrap();
        assert_eq!(result.label, "followup");
        assert!((result.confidence - 0.880797).abs() < 0.00001);
        head.bias[0] = f32::NAN;
        assert!(dimension(Some(&head), &[2.0]).is_none());
    }

    #[test]
    fn missing_or_corrupt_route_is_not_fatal() {
        assert!(optional_head("route", None, &ROUTE_LABELS, false).is_none());
        let invalid = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert!(invalid.is_file());
        assert!(optional_head("route", Some(invalid), &ROUTE_LABELS, false).is_none());
    }
}
