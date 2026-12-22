//! 灵动岛文本意图：RWKV-7 0.1B mean-hidden + 冻结线性头。
//!
//! 语音只做 ASR 转写，意图统一走文字侧。训练与推理共用 `spec-base-seedq`
//! 提示词（见 `参考/2026-12-09-灵动岛意图路由-RWKV3B决策头实验.md`）：
//! payload 是前端按训练同序构造的紧凑 JSON，这里原样拼接，不重新序列化。

pub mod capture;
pub mod emotion;
pub mod engine;
mod release;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};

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
pub(crate) const HIDDEN_DIM: usize = engine::HIDDEN_DIM;

/// mean-pooled 最后层 hidden 与参与池化的 token 数。
#[derive(Debug, Clone)]
pub struct MeanHidden {
    pub hidden: Vec<f32>,
    pub tokens: usize,
}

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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic: Option<Dimension>,
    /// 独立的联网确认，仅能否决搜索，不改变其他动作。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup: Option<Dimension>,
    /// CUA 专用头：是否应走电脑操作窗口（other/cua）、动作类别（read/write/control）、参数是否完整。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cua_route: Option<Dimension>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cua_action: Option<Dimension>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cua_args: Option<Dimension>,
    /// 只有本次推理实际使用了已校验的版本包时才写入版本。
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
    pub governance_validator: Option<String>,
    pub governance_combined_sha256: Option<String>,
    pub governance_files: Option<usize>,
    /// 最近一次自动进化的留一应用隔离探针结果（只读展示；无记录时省略字段）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub app_isolation: Option<serde_json::Value>,
    /// 最近一次自动进化的真实留出评估摘要（只读展示；无记录时省略字段）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_eval: Option<serde_json::Value>,
    /// 最近一次自动进化安装被阻断的原因（门禁/分层退化/安装冒烟；无记录时省略字段）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_install_blocked: Option<String>,
    /// 自动进化训练池累计样本数 / 待训练新增样本数（只读展示；旧状态/无记录时省略）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evolve_sample_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evolve_untrained_samples: Option<u64>,
    /// 最近一次实际训练时间与最近一次跳过原因（只读展示；无记录时省略）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evolve_last_trained: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evolve_last_skipped: Option<String>,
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

/// 各头共享一次 RWKV 前向，legacy 同时提供动作细分和旧版续办概率。
struct Heads {
    route: Option<std::sync::Arc<Head>>,
    workbench: Option<std::sync::Arc<Head>>,
    legacy: Option<std::sync::Arc<Head>>,
}

static HEADS: Mutex<Option<std::sync::Arc<Heads>>> = Mutex::new(None);

fn head_path(env: &str, file: &str) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(env) {
        let path = PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    let path = crate::runtime::get_models_dir().join("jev").join(file);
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
    engine::configured()
        && (route_head_path().is_some()
            || legacy_head_path().is_some()
            || release::installed().version.is_some())
}

/// 从训练器状态文件文本中提取指定最近记录字段（缺失/损坏/空值返回 None）。
#[cfg(test)]
fn evolve_state_field_from_json(raw: &str, key: &str) -> Option<serde_json::Value> {
    let value: serde_json::Value = serde_json::from_str(raw).ok()?;
    value.get(key).cloned().filter(|field| !field.is_null())
}

fn evolve_state_json() -> Option<serde_json::Value> {
    let path = crate::runtime::get_models_dir().join("jev/candidates/cua-evolve/state.json");
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

#[cfg(test)]
fn app_isolation_from_state_json(raw: &str) -> Option<serde_json::Value> {
    evolve_state_field_from_json(raw, "last_app_isolation")
}

pub fn status() -> JevStatus {
    let package = release::installed();
    let route = route_head_path();
    let legacy = legacy_head_path();
    let head = route.clone().or_else(|| legacy.clone());
    // 只读一次训练器状态文件，避免为每个字段重复读盘。
    let evolve_state = evolve_state_json();
    let evolve_field = |key: &str| {
        evolve_state
            .as_ref()
            .and_then(|state| state.get(key))
            .filter(|value| !value.is_null())
    };
    let evolve_text = |key: &str| {
        evolve_field(key)
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    };
    JevStatus {
        configured: configured(),
        loaded: engine::ready(),
        model: engine::configured().then(|| engine::model_path().display().to_string()),
        head: head.map(|path| path.display().to_string()),
        workbench_head: workbench_head_path().map(|path| path.display().to_string()),
        legacy_head: legacy.map(|path| path.display().to_string()),
        manifest: package.path.as_ref().map(|p| p.display().to_string()),
        model_version: package.version.clone(),
        feature_version: package
            .version
            .as_ref()
            .map(|_| release::FEATURE.to_owned()),
        locale: package.version.as_ref().map(|_| "zh".to_owned()),
        governance_validator: package.governance_validator.clone(),
        governance_combined_sha256: package.governance_combined_sha256.clone(),
        governance_files: (package.governance_files > 0).then_some(package.governance_files),
        app_isolation: evolve_field("last_app_isolation").cloned(),
        real_eval: evolve_field("last_real_eval").cloned(),
        last_install_blocked: evolve_text("last_install_blocked"),
        evolve_sample_count: evolve_field("sample_count").and_then(serde_json::Value::as_u64),
        evolve_untrained_samples: evolve_field("untrained_samples")
            .and_then(serde_json::Value::as_u64),
        evolve_last_trained: evolve_text("last_trained"),
        evolve_last_skipped: evolve_text("last_skipped"),
        error: (!package.errors.is_empty()).then(|| package.errors.join(", ")),
    }
}

/// 自动进化安装新版本后热重载活动版本包，返回 (活动版本, 告警)；无需重启进程。
pub fn reload_release() -> (Option<String>, Vec<String>) {
    release::reload()
}

/// 岛打开时的预热：本地模型/意图头不齐就直接跳过，失败不阻塞调用方。
pub fn warmup() {
    if !configured() {
        return;
    }
    engine::warmup();
}

fn load_head_file(path: &Path, expected: &[&str], allow_legacy: bool) -> Result<Head, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("读取意图头失败: {e}"))?;
    parse_head(&bytes, expected, allow_legacy).map_err(|e| format!("{}: {e}", path.display()))
}

fn parse_head(bytes: &[u8], expected: &[&str], allow_legacy: bool) -> Result<Head, String> {
    let file: HeadFile =
        serde_json::from_slice(bytes).map_err(|e| format!("意图头格式无效: {e}"))?;
    let labels_ok = file.labels == expected || (allow_legacy && file.labels == LEGACY_LABELS);
    let shape_ok = file.kind == "linear"
        && file.mean.len() == HIDDEN_DIM
        && file.scale.len() == HIDDEN_DIM
        && file.weight.len() == file.labels.len()
        && file
            .weight
            .iter()
            .all(|row| row.len() == HIDDEN_DIM && row.iter().all(|x| x.is_finite()))
        && file.bias.len() == file.labels.len()
        && file.bias.iter().all(|x| x.is_finite())
        && file.mean.iter().all(|x| x.is_finite())
        && file.scale.iter().all(|x| x.is_finite() && *x > 0.0)
        && labels_ok;
    if !shape_ok {
        return Err("意图头维度或标签与 JEV 0.1B 不匹配".into());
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
    let mut slot = HEADS.lock().map_err(|_| "Jev head lock poisoned")?;
    if let Some(heads) = &*slot {
        return Ok(heads.clone());
    }
    // 主路由损坏时仍可用旧头；二级头缺失时不产生子标签，由宿主追问。
    let route = optional_head("route", route_head_path(), &ROUTE_LABELS, false);
    let workbench = optional_head("workbench", workbench_head_path(), &WORKBENCH_LABELS, false);
    let legacy = optional_head("legacy", legacy_head_path(), &LABELS, true);
    // 版本包（0.1B）可以独立提供头：旧 3B 平铺头维度不匹配被忽略时，
    // 不能在这里直接判死，分类阶段会按版本包选择。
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
    let labels = if head.labels == LEGACY_LABELS {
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
    classify_island_with_features(payload, locale)
        .await
        .map(|(guess, _)| guess)
}

/// 仅供本机回放对拍。返回该次前向已经计算的 hidden，不增发请求或写入日志。
/// Tauri 及 HTTP 入口只返回上层的 IntentGuess。
#[doc(hidden)]
pub async fn classify_island_with_features(
    payload: &str,
    locale: Option<&str>,
) -> Result<(IntentGuess, Vec<f32>), String> {
    validate_payload(payload)?;
    let heads = load_heads()?;
    if !engine::configured() {
        return Err("JEV 0.1B 意图模型未安装".to_string());
    }
    let started = Instant::now();
    let prompt = format!("{PROMPT_PREFIX}{payload}{PROMPT_SUFFIX}");
    let installed = release::installed();
    let package = installed.applies(locale).then_some(installed.as_ref());
    // 独立 0.1B 自研引擎侧车：与聊天模型解耦，分类始终用 768 维。
    let (hidden, tokens) = engine::mean_hidden(prompt, MAX_TOKENS).await?;
    let features = MeanHidden { hidden, tokens };
    if features.hidden.len() != HIDDEN_DIM || !features.hidden.iter().all(|x| x.is_finite()) {
        return Err(format!(
            "意图特征维度 {}，期望 {HIDDEN_DIM}",
            features.hidden.len()
        ));
    }

    let zh = package.filter(|_| chinese_locale(locale));
    let route = zh.and_then(|p| p.route.as_ref()).or(heads.route.as_deref());
    // 损坏的工作台头不能由另一版本的 delegate 分数替代。
    let workbench = match zh {
        Some(p) if p.expects_workbench => p.workbench.as_ref(),
        _ => heads.workbench.as_deref(),
    };
    let mut head_name = "legacy-v1";
    let legacy = dimension(heads.legacy.as_deref(), &features.hidden);
    let semantic = dimension(
        package.and_then(|p| p.semantic_for(locale)),
        &features.hidden,
    );
    let mut sub_label = None;
    let mut sub_probabilities = None;
    let mut chosen: Option<(String, BTreeMap<String, f32>, f32)> = None;
    if let Some(route) = route {
        let probabilities = score(route, &features.hidden)?;
        let top = top_index(&probabilities)?;
        let confidence = probabilities[top];
        // 低置信度且旧头可用时留给 legacy 兜底；旧头缺失则仍用 route 结果。
        if confidence >= ROUTE_MIN_CONFIDENCE || heads.legacy.is_none() {
            head_name = "route-v1";
            let label = route.labels[top].clone();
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
    // 主路由低置信度回落到旧头时，语义新建仍须独立工作台头确认。
    // 即使旧头返回 delegate，也不可把旧头分数当成二级证据。
    if label == "workbench" || semantic.as_ref().is_some_and(|s| s.label == "delegate") {
        if let Some(sub) = dimension(workbench, &features.hidden) {
            sub_label = Some(sub.label);
            sub_probabilities = Some(sub.probabilities);
        }
    } else if label == "action" {
        if let Some(aux) = legacy
            .as_ref()
            .filter(|a| matches!(a.label.as_str(), "desktop" | "navigate"))
        {
            sub_label = Some(aux.label.clone());
            sub_probabilities = Some(aux.probabilities.clone());
        }
    }
    // locale 是界面设置，不能加入特征提示词，也不能从本轮文字猜测。
    static CONTINUATION: std::sync::OnceLock<Option<std::sync::Arc<Head>>> =
        std::sync::OnceLock::new();
    static COMPLETENESS: std::sync::OnceLock<Option<std::sync::Arc<Head>>> =
        std::sync::OnceLock::new();
    let (continuation, completeness) = if let Some(package) = zh {
        (
            dimension(package.continuation.as_ref(), &features.hidden),
            dimension(package.completeness.as_ref(), &features.hidden),
        )
    } else if chinese_locale(locale) && installed.path.is_none() {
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
        semantic,
        lookup: dimension(zh.and_then(|p| p.lookup.as_ref()), &features.hidden),
        cua_route: dimension(zh.and_then(|p| p.cua_route.as_ref()), &features.hidden),
        cua_action: dimension(zh.and_then(|p| p.cua_action.as_ref()), &features.hidden),
        cua_args: dimension(zh.and_then(|p| p.cua_args.as_ref()), &features.hidden),
        model_version: package.and_then(|p| p.version.clone()),
        feature_version: package.map(|_| release::FEATURE.to_owned()),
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
    Ok((guess, features.hidden))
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

    #[test]
    fn app_isolation_probe_extracts_last_probe_from_state() {
        let raw =
            r#"{"last_app_isolation":{"excluded_app":"chrome","train_rows":10,"eval_rows":4}}"#;
        let value = app_isolation_from_state_json(raw).unwrap();
        assert_eq!(value["excluded_app"], "chrome");
        assert_eq!(value["eval_rows"], 4);
        assert!(app_isolation_from_state_json("{}").is_none());
        assert!(app_isolation_from_state_json(r#"{"last_app_isolation":null}"#).is_none());
        assert!(app_isolation_from_state_json("not-json").is_none());
        let real = evolve_state_field_from_json(
            r#"{"last_real_eval":{"holdout_n":12,"chosen":"real-only"}}"#,
            "last_real_eval",
        )
        .unwrap();
        assert_eq!(real["holdout_n"], 12);
        assert_eq!(real["chosen"], "real-only");
        assert!(evolve_state_field_from_json("{}", "last_real_eval").is_none());
        let blocked = evolve_state_field_from_json(
            r#"{"last_install_blocked":"cand-v2 per-action regression vs production: action write"}"#,
            "last_install_blocked",
        )
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap();
        assert!(blocked.contains("per-action regression"));
        assert!(evolve_state_field_from_json("{}", "last_install_blocked").is_none());
        // 训练池进度字段：样本总数/待训练数量与最近跳过原因提取。
        let state = evolve_state_field_from_json(
            r#"{"sample_count":120,"untrained_samples":7,"last_skipped":"new=7 < min_new=8","last_trained":"2026-12-21T00:00:00Z"}"#,
            "sample_count",
        )
        .unwrap();
        assert_eq!(state.as_u64(), Some(120));
        let untrained =
            evolve_state_field_from_json(r#"{"untrained_samples":7}"#, "untrained_samples")
                .unwrap();
        assert_eq!(untrained.as_u64(), Some(7));
        let skipped =
            evolve_state_field_from_json(r#"{"last_skipped":"new=7 < min_new=8"}"#, "last_skipped")
                .unwrap();
        assert_eq!(skipped.as_str(), Some("new=7 < min_new=8"));
    }
}
