//! Rust CUA JEV head evolution trainer (replaces the Python `evolve_cua_heads.py` runtime).
//!
//! Design:
//! - Base corpus (23.6k synthetic/calibration rows) is frozen under
//!   `.ai00-x-dev/models/jev/cua-evolve/base/` (dataset.jsonl + features.bin), exported once during migration.
//! - Real telemetry samples are merged from `island_cua_telemetry.ndjson`, deduped with
//!   `cua-evolve/samples.jsonl`, and only their new texts are feature-extracted by calling the
//!   self-developed `ai00-engine features` batch extractor (overridable with `JEV_EVOLVE_EXTRACTOR`).
//! - All three CUA heads (route/action/args) are trained with a pure-Rust L-BFGS linear softmax
//!   trainer, calibrated with grouped temperature scaling, gated and evaluated on a chronological
//!   real holdout with real routing negatives, then atomically installed as `jev-zh-01b-rN`.

use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime};

type R<T> = Result<T, Box<dyn Error>>;

const CUA_HEADS: [&str; 3] = [
    "island-cua-route-head.json",
    "island-cua-action-head.json",
    "island-cua-args-head.json",
];
const ROUTE_LABELS: [&str; 2] = ["other", "cua"];
const ACTION_LABELS: [&str; 3] = ["read", "write", "control"];
const ARGS_LABELS: [&str; 2] = ["complete", "missing"];
const MODEL_SHA: &str = "d6f7507f3ab62f8ca66de55e27d37455b7ea739141cc73810ef38b2ac9d5e483";
const VOCAB_SHA: &str = "d0240333485ed4e21265d76a1b053dd3837f56c6f86f3a11202c7452803a6ed0";
const FEATURE_VERSION: &str = "spec-base-seedq";
const HIDDEN_DIM: usize = 768;
const ROUTE_THRESHOLDS: [f64; 6] = [0.5, 0.7, 0.8, 0.85, 0.9, 0.95];
const PROMPT_PREFIX: &str =
    "System: Classify the user's request for the desktop assistant. Use any supplied context.\n\nUser: ";
const PROMPT_SUFFIX: &str = "\n\nAssistant: {\"label\": \"";
/// 与桌面端 `jev/mod.rs` 的 `parse_head` / `release.rs` 保持一致的线性头契约（只读冒烟）。
const HEAD_DIM: usize = 768;
const COARSE_ROUTE_LABELS: [&str; 4] = ["chat", "tool", "action", "workbench"];
const WORKBENCH_LABELS: [&str; 3] = ["delegate", "projects", "tasks"];
const SEMANTIC_LABELS: [&str; 10] = [
    "qa", "search", "desktop", "navigate", "delegate", "projects", "tasks", "followup", "clarify",
    "cancel",
];
const CONTINUATION_LABELS: [&str; 2] = ["new", "followup"];
/// 发布清单绑定的规则/技能/脚本/验证器契约文件（相对 client 根目录）；只记录摘要，不校验部署后的源码变化。
const GOVERNANCE_FILES: [&str; 9] = [
    "src/web-ui/src/tools/island/store/islandDispatchRules.ts",
    "src/web-ui/src/tools/island/store/islandCuaSkills.ts",
    "src/web-ui/src/tools/island/store/islandDeclarativeSkills.ts",
    "src/web-ui/src/tools/island/store/windowCliCatalog.ts",
    "src/web-ui/src/tools/island/store/islandDecision.ts",
    "src/web-ui/src/tools/island/store/islandCuaSupervisor.ts",
    "src/web-ui/src/tools/island/store/islandCuaPolicy.ts",
    "src/web-ui/src/tools/island/store/islandCua.ts",
    "packages/cua-driver-proxy/window-cli/engine.cjs",
];

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from)
}

/// 默认模型根目录：`JEV_EVOLVE_MODELS` 覆盖，否则 `<client>/.ai00-x-dev/models`。
fn default_models_root(client: &Path) -> PathBuf {
    env_path("JEV_EVOLVE_MODELS").unwrap_or_else(|| client.join(".ai00-x-dev/models"))
}

fn runtime_contract(client: &Path) -> Value {
    let governance_root = env_path("JEV_EVOLVE_GOVERNANCE_ROOT");
    let client = governance_root.as_deref().unwrap_or(client);
    let mut files = Map::new();
    let mut combined = String::new();
    for relative in GOVERNANCE_FILES {
        let path = client.join(relative);
        if let Ok(digest) = sha256_file(&path) {
            files.insert(relative.to_string(), json!(digest));
            combined.push_str(relative);
            combined.push(':');
            combined.push_str(&digest);
            combined.push('\n');
        }
    }
    json!({
        "files": files,
        "combined_sha256": sha256_str(&combined),
    })
}

fn head_labels_for(name: &str) -> Option<&'static [&'static str]> {
    match name {
        "island-route-head.json" => Some(&COARSE_ROUTE_LABELS),
        "island-workbench-head.json" => Some(&WORKBENCH_LABELS),
        "island-semantic-head.json" | "island-fallback-semantic-head.json" => {
            Some(&SEMANTIC_LABELS)
        }
        "island-continuation-head.json" => Some(&CONTINUATION_LABELS),
        "island-completeness-head.json" => Some(&["complete", "missing"]),
        "island-lookup-head.json" => Some(&["local", "search"]),
        "island-cua-route-head.json" => Some(&ROUTE_LABELS),
        "island-cua-action-head.json" => Some(&ACTION_LABELS),
        "island-cua-args-head.json" => Some(&ARGS_LABELS),
        _ => None,
    }
}

/// 只读冒烟：按桌面端加载契约检查单个线性头（字段、维度、有限值、标签顺序），不修改任何文件。
fn validate_head_bytes(name: &str, bytes: &[u8], labels: &[&str]) -> R<()> {
    let value: Value =
        serde_json::from_slice(bytes).map_err(|error| format!("{name}: invalid JSON: {error}"))?;
    let kind = value
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{name}: missing kind"))?;
    if kind != "linear" {
        return Err(format!("{name}: unsupported kind {kind}").into());
    }
    let numbers = |key: &str| -> R<Vec<f64>> {
        let items = value
            .get(key)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{name}: missing {key}"))?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let number = item
                .as_f64()
                .ok_or_else(|| format!("{name}: {key} contains non-number"))?;
            if !number.is_finite() {
                return Err(format!("{name}: {key} contains non-finite value").into());
            }
            out.push(number);
        }
        Ok(out)
    };
    let mean = numbers("mean")?;
    let scale = numbers("scale")?;
    let bias = numbers("bias")?;
    if mean.len() != HEAD_DIM || scale.len() != HEAD_DIM {
        return Err(format!(
            "{name}: mean/scale dim {}x{} != {HEAD_DIM}",
            mean.len(),
            scale.len()
        )
        .into());
    }
    if !scale.iter().all(|value| *value > 0.0) {
        return Err(format!("{name}: scale must be positive").into());
    }
    let weight = value
        .get("weight")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{name}: missing weight"))?;
    let head_labels = value
        .get("labels")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{name}: missing labels"))?;
    let actual: Vec<&str> = head_labels
        .iter()
        .map(|item| item.as_str().unwrap_or(""))
        .collect();
    if actual != labels {
        return Err(format!("{name}: labels {actual:?} != {labels:?}").into());
    }
    if weight.len() != labels.len() || bias.len() != labels.len() {
        return Err(format!(
            "{name}: weight/bias rows {}x{} != labels {}",
            weight.len(),
            bias.len(),
            labels.len()
        )
        .into());
    }
    for row in weight {
        let row = row
            .as_array()
            .ok_or_else(|| format!("{name}: weight row is not array"))?;
        if row.len() != HEAD_DIM {
            return Err(format!("{name}: weight row dim {} != {HEAD_DIM}", row.len()).into());
        }
        if row
            .iter()
            .any(|item| item.as_f64().map(|v| !v.is_finite()).unwrap_or(true))
        {
            return Err(format!("{name}: weight contains non-finite value").into());
        }
    }
    Ok(())
}

/// 校验当前活动 JEV 版本包是否与桌面端加载契约一致（重启后只读冒烟；不改动文件）。
fn verify_active_release(models_root: &Path) -> R<Value> {
    let jev = models_root.join("jev");
    let manifest_path = jev.join("manifest.json");
    let manifest: Value = serde_json::from_slice(&fs::read(&manifest_path)?)?;
    if manifest.get("enabled").and_then(Value::as_bool) != Some(true) {
        return Err("active manifest is not enabled".into());
    }
    if manifest.get("feature_version").and_then(Value::as_str) != Some(FEATURE_VERSION) {
        return Err("feature_version mismatch".into());
    }
    if manifest.get("locale").and_then(Value::as_str) != Some("zh") {
        return Err("locale mismatch".into());
    }
    if let Some(governance) = manifest
        .get("evolve")
        .and_then(|value| value.get("governance"))
    {
        if governance.get("validator_version").and_then(Value::as_str) != Some("cua-audit-v1") {
            return Err("governance validator_version mismatch".into());
        }
    }
    for (key, expected) in [("model_sha256", MODEL_SHA), ("vocab_sha256", VOCAB_SHA)] {
        let ok = manifest
            .get(key)
            .and_then(Value::as_str)
            .map(|value| value.eq_ignore_ascii_case(expected))
            .unwrap_or(false);
        if !ok {
            return Err(format!("{key} mismatch").into());
        }
    }
    let version = manifest
        .get("model_version")
        .and_then(Value::as_str)
        .ok_or("manifest missing model_version")?;
    if !safe_release_version(version) {
        return Err("unsafe model_version in manifest".into());
    }
    let files = manifest
        .get("files")
        .and_then(Value::as_object)
        .ok_or("manifest missing files")?;
    if files.is_empty() {
        return Err("manifest files empty".into());
    }
    let dir = jev.join("releases").join(version);
    let mut checked = Vec::new();
    for (name, expected) in files {
        let labels =
            head_labels_for(name).ok_or_else(|| format!("unknown head in manifest: {name}"))?;
        let expected = expected
            .as_str()
            .ok_or_else(|| format!("{name}: bad digest entry"))?;
        let bytes = fs::read(dir.join(name)).map_err(|error| format!("{name}: {error}"))?;
        if !sha256_bytes(&bytes).eq_ignore_ascii_case(expected) {
            return Err(format!("{name}: sha256 mismatch").into());
        }
        validate_head_bytes(name, &bytes, labels)?;
        checked.push(name.clone());
    }
    Ok(json!({
        "ok": true,
        "version": version,
        "manifest": manifest_path.display().to_string(),
        "files": checked.len(),
        "heads": checked,
    }))
}

/// 发布治理入口：重启后只读冒烟（CLI `--verify` / 后续产品命令可复用）。
pub fn verify_release(models_root: &Path) -> Result<Value, String> {
    verify_active_release(models_root).map_err(|error| error.to_string())
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SampleRow {
    text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    route: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    action: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    args: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    split: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    group: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

#[derive(Clone, Debug)]
struct BaseRow {
    group: String,
    split: String,
    source: String,
    locale: String,
    route_y: Option<u8>,
    action_y: Option<String>,
    args_y: Option<String>,
}

struct BaseData {
    rows: Vec<BaseRow>,
    features: Vec<f32>,
    dim: usize,
}

struct Args {
    auto: bool,
    rollback: bool,
    verify: bool,
    install: bool,
    min_new: usize,
    remote_generate: usize,
    force: bool,
    models: Option<PathBuf>,
    version: Option<String>,
    allow_regression: bool,
    telemetry: Option<PathBuf>,
    episodes: Option<PathBuf>,
}

fn parse_args() -> Args {
    let mut args = Args {
        auto: false,
        rollback: false,
        verify: false,
        install: false,
        min_new: 8,
        remote_generate: 0,
        force: false,
        models: None,
        version: None,
        allow_regression: false,
        telemetry: None,
        episodes: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--auto" => args.auto = true,
            "--rollback" => args.rollback = true,
            "--verify" => args.verify = true,
            "--install" => args.install = true,
            "--force" => args.force = true,
            "--allow-regression" => args.allow_regression = true,
            "--min-new" => args.min_new = it.next().and_then(|v| v.parse().ok()).unwrap_or(8),
            "--remote-generate" => {
                args.remote_generate = it.next().and_then(|v| v.parse().ok()).unwrap_or(0)
            }
            "--models" => args.models = it.next().map(PathBuf::from),
            "--version" => args.version = it.next(),
            "--telemetry" => args.telemetry = it.next().map(PathBuf::from),
            "--episodes" => args.episodes = it.next().map(PathBuf::from),
            _ => {}
        }
    }
    args
}

fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn sha256_file(path: &Path) -> R<String> {
    Ok(sha256_bytes(&fs::read(path)?))
}

fn sha256_str(text: &str) -> String {
    sha256_bytes(text.as_bytes())
}

fn find_client_root() -> PathBuf {
    if let Some(root) = env_path("JEV_EVOLVE_CLIENT_ROOT") {
        if root.is_dir() {
            return root;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            if ancestor.join(".ai00-x-dev").is_dir() || ancestor.join("scripts/jev").is_dir() {
                return ancestor.to_path_buf();
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn read_jsonl_value(path: &Path) -> R<Vec<Value>> {
    let mut rows = Vec::new();
    if !path.is_file() {
        return Ok(rows);
    }
    for line in fs::read_to_string(path)?.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(line) {
            rows.push(value);
        }
    }
    Ok(rows)
}

fn load_base(dir: &Path, repo_dataset: &Path, client: &Path, cache_root: &Path) -> R<BaseData> {
    let local_dataset = dir.join("dataset.jsonl");
    let dataset_path = if local_dataset.is_file() {
        local_dataset
    } else if repo_dataset.is_file() {
        repo_dataset.to_path_buf()
    } else {
        return Err(format!(
            "base dataset missing under {} (and repo fallback {})",
            dir.display(),
            repo_dataset.display()
        )
        .into());
    };
    let mut rows = Vec::new();
    let mut texts = Vec::new();
    for line in fs::read_to_string(&dataset_path)?.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line)?;
        let group = value["group"].as_str().unwrap_or("").to_string();
        let split = value["split"].as_str().unwrap_or("train").to_string();
        let source = value["source"].as_str().unwrap_or("").to_string();
        let locale = value["locale"].as_str().unwrap_or("zh").to_string();
        let route_y = value["route_y"].as_u64().map(|v| v as u8);
        let action_y = value["action_y"].as_str().map(|s| s.to_string());
        let args_y = value["args_y"].as_str().map(|s| s.to_string());
        texts.push(value["text"].as_str().unwrap_or("").to_string());
        rows.push(BaseRow {
            group,
            split,
            source,
            locale,
            route_y,
            action_y,
            args_y,
        });
    }
    let features_path = dir.join("features.bin");
    let features: Vec<f32> = if features_path.is_file() {
        let raw = fs::read(&features_path)?;
        if raw.len() % (HIDDEN_DIM * 4) != 0 {
            return Err(format!("features.bin size mismatch: {}", raw.len()).into());
        }
        let mut out = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        out
    } else {
        // Fresh checkout / missing local cache: extract base rows with the existing Rust extractor
        // (one-time ~6min; cached to features.bin afterward). No Python runtime required.
        println!(
            "base features missing; extracting {} base rows via Rust extractor (one-time)...",
            texts.len()
        );
        let started = Instant::now();
        let extracted = extract_features(&texts, client, cache_root)?;
        println!(
            "base features extracted in {:.1}s",
            started.elapsed().as_secs_f32()
        );
        fs::create_dir_all(dir)?;
        let mut raw = Vec::with_capacity(extracted.len() * 4);
        for value in &extracted {
            raw.extend_from_slice(&value.to_le_bytes());
        }
        if let Err(error) = fs::write(&features_path, &raw) {
            println!("warn: failed to cache base features: {error}");
        }
        extracted
    };
    if features.len() != rows.len() * HIDDEN_DIM {
        return Err(format!(
            "base feature rows mismatch: features={} rows={}",
            features.len() / HIDDEN_DIM,
            rows.len()
        )
        .into());
    }
    Ok(BaseData {
        rows,
        features,
        dim: HIDDEN_DIM,
    })
}

/// Extract hidden states for texts with a local cache keyed by prompt hash.
fn extract_features(texts: &[String], client: &Path, cache_root: &Path) -> R<Vec<f32>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    if texts.iter().any(|t| t.trim().is_empty()) {
        return Err("empty input text for feature extraction".into());
    }
    let mut prompts = String::new();
    for text in texts {
        let payload = serde_json::to_string(&json!({ "text": text }))?;
        let prompt = format!("{PROMPT_PREFIX}{payload}{PROMPT_SUFFIX}");
        let row = serde_json::to_string(&json!({ "text": prompt, "tier": 0 }))?;
        prompts.push_str(&row);
        prompts.push('\n');
    }
    let key = sha256_str(&format!(
        "{MODEL_SHA}\n{VOCAB_SHA}\n{FEATURE_VERSION}\n{prompts}"
    ));
    let dir = cache_root.join(key);
    let hidden_path = dir.join("hidden.bin");
    let meta_path = dir.join("meta.json");
    if hidden_path.is_file() && meta_path.is_file() {
        if let Ok(meta) = serde_json::from_str::<Value>(&fs::read_to_string(&meta_path)?) {
            if meta["count"].as_u64() == Some(texts.len() as u64)
                && meta["dim"].as_u64() == Some(HIDDEN_DIM as u64)
            {
                let raw = fs::read(&hidden_path)?;
                if raw.len() == texts.len() * HIDDEN_DIM * 4 {
                    let mut out = Vec::with_capacity(raw.len() / 4);
                    for chunk in raw.chunks_exact(4) {
                        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                    return Ok(out);
                }
            }
        }
    }
    fs::create_dir_all(&dir)?;
    let prompts_path = dir.join("prompts.jsonl");
    let features_path = dir.join("features.jsonl");
    fs::write(&prompts_path, prompts.as_bytes())?;
    if features_path.exists() {
        let _ = fs::remove_file(&features_path);
    }
    let extractor = env_path("JEV_EVOLVE_EXTRACTOR").unwrap_or_else(|| {
        let mut candidates = Vec::new();
        if let Some(workspace) = client.parent() {
            candidates.push(workspace.join("engines/ai00-engine/target/release/ai00-engine.exe"));
        }
        candidates.push(client.join("src/engines/ai00-engine/target/release/ai00-engine.exe"));
        candidates.push(client.join("target/release/ai00-engine.exe"));
        candidates
            .iter()
            .find(|path| path.is_file())
            .cloned()
            .unwrap_or_else(|| candidates[0].clone())
    });
    if !extractor.is_file() {
        return Err(format!(
            "feature extractor missing: {} (build ai00-engine release or set JEV_EVOLVE_EXTRACTOR)",
            extractor.display()
        )
        .into());
    }
    let model = env_path("JEV_EVOLVE_MODEL").unwrap_or_else(|| {
        [
            client.join("target/release/models/rwkv/router-0.1B.gguf"),
            client.join(".ai00-x-dev/models/rwkv/router-0.1B.gguf"),
        ]
        .into_iter()
        .find(|path| path.is_file())
        .unwrap_or_else(|| client.join("target/release/models/rwkv/router-0.1B.gguf"))
    });
    if !model.is_file() {
        return Err(format!(
            "0.1B backbone missing: {} (convert router-0.1B-int8.st with scripts/rwkv-st-to-gguf.py)",
            model.display()
        )
        .into());
    }
    let status = Command::new(&extractor)
        .arg("features")
        .current_dir(client)
        .env("DATA", &prompts_path)
        .env("OUT", &features_path)
        .env("MODEL_PATH", &model)
        .env("MAX_TOKENS", "512")
        .status()?;
    if !status.success() {
        return Err(format!("extractor failed with status {status}").into());
    }
    let mut parsed: Vec<(usize, Vec<f32>)> = Vec::new();
    for line in fs::read_to_string(&features_path)?.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line)?;
        let idx = value["idx"].as_u64().ok_or("feature row missing idx")? as usize;
        let hidden: Vec<f32> = value["hidden"]
            .as_array()
            .ok_or("feature row missing hidden")?
            .iter()
            .filter_map(|v| v.as_f64().map(|x| x as f32))
            .collect();
        if hidden.len() != HIDDEN_DIM || hidden.iter().any(|x| !x.is_finite()) {
            return Err(format!("invalid hidden vector at idx {idx}").into());
        }
        parsed.push((idx, hidden));
    }
    parsed.sort_by_key(|(idx, _)| *idx);
    if parsed.len() != texts.len() || parsed.iter().enumerate().any(|(i, (idx, _))| i != *idx) {
        return Err(format!(
            "feature extraction incomplete: got {} of {}",
            parsed.len(),
            texts.len()
        )
        .into());
    }
    let mut out = Vec::with_capacity(texts.len() * HIDDEN_DIM);
    for (_, hidden) in &parsed {
        out.extend_from_slice(hidden);
    }
    let mut raw = Vec::with_capacity(out.len() * 4);
    for value in &out {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&hidden_path, &raw)?;
    fs::write(
        &meta_path,
        serde_json::to_string(&json!({ "count": texts.len(), "dim": HIDDEN_DIM }))?,
    )?;
    Ok(out)
}

#[derive(Clone, Serialize, Deserialize)]
struct Head {
    kind: String,
    mean: Vec<f32>,
    scale: Vec<f32>,
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
    labels: Vec<String>,
}

fn round_to(value: f64, digits: i32) -> f64 {
    let base = 10f64.powi(digits);
    (value * base).round() / base
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|v| v / sum).collect()
}

fn head_logits(head: &Head, row: &[f32]) -> Vec<f64> {
    let dim = row.len();
    head.weight
        .iter()
        .enumerate()
        .map(|(k, w)| {
            let mut acc = 0.0f64;
            for j in 0..dim {
                acc += w[j] as f64 * row[j] as f64;
            }
            acc + head.bias[k] as f64
        })
        .collect()
}

fn head_probabilities(
    head: &Head,
    x: &[f32],
    indices: &[usize],
    dim: usize,
    temperature: f64,
) -> Vec<Vec<f64>> {
    let temp = temperature.max(1e-3);
    indices
        .iter()
        .map(|&idx| {
            let row = &x[idx * dim..(idx + 1) * dim];
            let mut logits = head_logits(head, row);
            for value in &mut logits {
                *value /= temp;
            }
            softmax(&logits)
        })
        .collect()
}

struct FitData<'a> {
    x: &'a [f32],
    dim: usize,
    indices: Vec<usize>,
    labels: Vec<usize>,
    groups: Vec<String>,
    train: Vec<bool>,
    cal: Vec<bool>,
}

fn loss_grad(
    params: &[f32],
    norm_x: &[f32],
    ntr: usize,
    dim: usize,
    labels: &[usize],
    k: usize,
    class_w: &[f32],
) -> (f64, Vec<f32>) {
    let w_len = k * dim;
    let w = &params[..w_len];
    let b = &params[w_len..];
    let mut grad = vec![0.0f32; params.len()];
    let mut loss = 0.0f64;
    let inv_n = 1.0f64 / ntr.max(1) as f64;
    for i in 0..ntr {
        let row = &norm_x[i * dim..(i + 1) * dim];
        let y = labels[i];
        let mut logits = [0.0f64; 4];
        let mut max_logit = f64::NEG_INFINITY;
        for c in 0..k {
            let off = c * dim;
            let mut acc = 0.0f32;
            for j in 0..dim {
                acc += w[off + j] * row[j];
            }
            let l = acc as f64 + b[c] as f64;
            logits[c] = l;
            if l > max_logit {
                max_logit = l;
            }
        }
        let mut sum_exp = 0.0f64;
        let mut probs = [0.0f64; 4];
        for c in 0..k {
            probs[c] = (logits[c] - max_logit).exp();
            sum_exp += probs[c];
        }
        for p in probs.iter_mut().take(k) {
            *p /= sum_exp;
        }
        let cw = class_w[y] as f64;
        let log_py = (probs[y]).ln();
        loss += -log_py * cw;
        let scale = cw * inv_n;
        for c in 0..k {
            let g = (probs[c] - if c == y { 1.0 } else { 0.0 }) * scale;
            if g.abs() < 1e-18 {
                continue;
            }
            let g32 = g as f32;
            let off = c * dim;
            for j in 0..dim {
                let zj = row[j];
                if zj != 0.0 {
                    grad[off + j] += g32 * zj;
                }
            }
            grad[w_len + c] += g32;
        }
    }
    let mut l2 = 0.0f64;
    for j in 0..w_len {
        let wj = w[j] as f64;
        l2 += wj * wj;
        grad[j] += (0.02f64 * wj) as f32;
    }
    loss = loss * inv_n + 0.01 * l2;
    (loss, grad)
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        acc += *x as f64 * *y as f64;
    }
    acc
}

fn fit_linear(data: &FitData, class_labels: &[&str]) -> Head {
    let dim = data.dim;
    let k = class_labels.len();
    let train_pos: Vec<usize> = (0..data.indices.len()).filter(|&i| data.train[i]).collect();
    let ntr = train_pos.len();
    let mut mean = vec![0.0f64; dim];
    for &pos in &train_pos {
        let idx = data.indices[pos];
        let row = &data.x[idx * dim..(idx + 1) * dim];
        for j in 0..dim {
            mean[j] += row[j] as f64;
        }
    }
    for value in &mut mean {
        *value /= ntr.max(1) as f64;
    }
    let mut scale = vec![0.0f64; dim];
    for &pos in &train_pos {
        let idx = data.indices[pos];
        let row = &data.x[idx * dim..(idx + 1) * dim];
        for j in 0..dim {
            let d = row[j] as f64 - mean[j];
            scale[j] += d * d;
        }
    }
    for value in &mut scale {
        *value = (*value / ntr.max(1) as f64).sqrt().max(1e-5);
    }
    let mut norm_x = vec![0.0f32; ntr * dim];
    let mut ytrain = Vec::with_capacity(ntr);
    let mut counts = vec![0usize; k];
    for (ti, &pos) in train_pos.iter().enumerate() {
        let idx = data.indices[pos];
        let row = &data.x[idx * dim..(idx + 1) * dim];
        let out = &mut norm_x[ti * dim..(ti + 1) * dim];
        for j in 0..dim {
            out[j] = ((row[j] as f64 - mean[j]) / scale[j]) as f32;
        }
        let y = data.labels[pos];
        ytrain.push(y);
        counts[y] += 1;
    }
    let class_w: Vec<f32> = (0..k)
        .map(|c| ntr as f32 / (k as f32 * counts[c].max(1) as f32))
        .collect();
    let w_len = k * dim;
    let p_len = w_len + k;
    let mut params = vec![0.0f32; p_len];
    let (mut loss, mut grad) = loss_grad(&params, &norm_x, ntr, dim, &ytrain, k, &class_w);
    let mut history_s: Vec<Vec<f32>> = Vec::new();
    let mut history_y: Vec<Vec<f32>> = Vec::new();
    let mut rhos: Vec<f64> = Vec::new();
    let m = 10usize;
    let max_iter = 160usize;
    for iter in 0..max_iter {
        let gnorm = grad.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        if gnorm < 1e-4 {
            break;
        }
        // two-loop recursion direction = -H * grad
        let mut q = grad.iter().map(|v| *v as f64).collect::<Vec<f64>>();
        let hlen = history_s.len();
        let mut alphas = vec![0.0f64; hlen];
        for i in (0..hlen).rev() {
            let mut dot_qs = 0.0f64;
            for (s, qv) in history_s[i].iter().zip(q.iter()) {
                dot_qs += *s as f64 * *qv;
            }
            alphas[i] = rhos[i] * dot_qs;
            for (qv, yv) in q.iter_mut().zip(history_y[i].iter()) {
                *qv -= alphas[i] * *yv as f64;
            }
        }
        let mut gamma = 1.0f64;
        if let (Some(s), Some(y)) = (history_s.last(), history_y.last()) {
            let sy: f64 = s
                .iter()
                .zip(y.iter())
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum();
            let yy: f64 = y.iter().map(|v| (*v as f64).powi(2)).sum();
            if yy > 1e-18 {
                gamma = sy / yy;
            }
        }
        let mut r: Vec<f64> = q.iter().map(|v| gamma * *v).collect();
        for i in 0..hlen {
            let mut dot_yr = 0.0f64;
            for (yv, rv) in history_y[i].iter().zip(r.iter()) {
                dot_yr += *yv as f64 * *rv;
            }
            let beta = rhos[i] * dot_yr;
            for (rv, sv) in r.iter_mut().zip(history_s[i].iter()) {
                *rv += (*sv as f64) * (alphas[i] - beta);
            }
        }
        let mut dir: Vec<f32> = r.iter().map(|v| -(*v as f32)).collect();
        let mut dg = 0.0f64;
        for (d, g) in dir.iter().zip(grad.iter()) {
            dg += *d as f64 * *g as f64;
        }
        if dg >= 0.0 {
            dir = grad.iter().map(|v| -*v).collect();
            dg = -gnorm * gnorm;
        }
        // Armijo backtracking line search
        let mut step = 1.0f64;
        let mut accepted = false;
        let mut new_loss = loss;
        let mut new_grad = grad.clone();
        let mut new_params = params.clone();
        for _ in 0..25 {
            for i in 0..p_len {
                new_params[i] = params[i] + (step * (dir[i] as f64)) as f32;
            }
            let (l, g) = loss_grad(&new_params, &norm_x, ntr, dim, &ytrain, k, &class_w);
            if l.is_finite() && l <= loss + 1e-4 * step * dg {
                accepted = true;
                new_loss = l;
                new_grad = g;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
        let s: Vec<f32> = (0..p_len).map(|i| new_params[i] - params[i]).collect();
        let yvec: Vec<f32> = (0..p_len).map(|i| new_grad[i] - grad[i]).collect();
        let sy = dot(&s, &yvec);
        if sy > 1e-10 {
            if history_s.len() == m {
                history_s.remove(0);
                history_y.remove(0);
                rhos.remove(0);
            }
            history_s.push(s);
            history_y.push(yvec);
            rhos.push(1.0 / sy);
        }
        let improvement = loss - new_loss;
        params = new_params;
        grad = new_grad;
        loss = new_loss;
        if improvement.abs() < 1e-9 && iter > 5 {
            break;
        }
    }
    let w = &params[..w_len];
    let b = &params[w_len..];
    let mut weight = vec![vec![0.0f32; dim]; k];
    let mut bias = vec![0.0f32; k];
    for c in 0..k {
        let mut bias_acc = b[c] as f64;
        for j in 0..dim {
            let wj = w[c * dim + j] as f64 / scale[j];
            weight[c][j] = wj as f32;
            bias_acc -= wj * mean[j];
        }
        bias[c] = bias_acc as f32;
    }
    Head {
        kind: "linear".to_string(),
        mean: mean.iter().map(|v| *v as f32).collect(),
        scale: scale.iter().map(|v| *v as f32).collect(),
        weight,
        bias,
        labels: class_labels.iter().map(|s| s.to_string()).collect(),
    }
}

#[derive(Serialize, Clone)]
struct CalibrationReport {
    temperature: f64,
    nll: f64,
    correct: usize,
    n: usize,
    by_label: BTreeMap<String, [usize; 2]>,
}

fn calibrate(head: &mut Head, data: &FitData) -> CalibrationReport {
    let cal_pos: Vec<usize> = (0..data.indices.len()).filter(|&i| data.cal[i]).collect();
    let n = cal_pos.len();
    let k = head.labels.len();
    let dim = data.dim;
    let mut raw_logits: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut ycal = Vec::with_capacity(n);
    let mut groups: Vec<String> = Vec::with_capacity(n);
    for &pos in &cal_pos {
        let idx = data.indices[pos];
        let row = &data.x[idx * dim..(idx + 1) * dim];
        raw_logits.push(head_logits(head, row));
        ycal.push(data.labels[pos]);
        groups.push(data.groups[pos].clone());
    }
    let mut group_counts: HashMap<String, usize> = HashMap::new();
    for g in &groups {
        *group_counts.entry(g.clone()).or_insert(0) += 1;
    }
    let weights: Vec<f64> = groups
        .iter()
        .map(|g| 1.0 / *group_counts.get(g).unwrap_or(&1) as f64)
        .collect();
    let weight_sum: f64 = weights.iter().sum();
    let mut best_t = 1.0f64;
    let mut best_loss = f64::INFINITY;
    for step in 10..=200 {
        let t = step as f64 / 40.0;
        let mut loss = 0.0f64;
        for i in 0..n {
            let scaled: Vec<f64> = raw_logits[i].iter().map(|v| v / t).collect();
            let probs = softmax(&scaled);
            let py = probs[ycal[i]].max(1e-30);
            loss += -py.ln() * weights[i];
        }
        loss /= weight_sum.max(1e-30);
        if loss < best_loss {
            best_loss = loss;
            best_t = t;
        }
    }
    for kk in 0..k {
        for j in 0..dim {
            head.weight[kk][j] = (head.weight[kk][j] as f64 / best_t) as f32;
        }
        head.bias[kk] = (head.bias[kk] as f64 / best_t) as f32;
    }
    let mut correct = 0usize;
    let mut by_label: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    for label in &head.labels {
        by_label.insert(label.clone(), [0, 0]);
    }
    for i in 0..n {
        let scaled: Vec<f64> = raw_logits[i].iter().map(|v| v / best_t).collect();
        let probs = softmax(&scaled);
        let pred = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        let ok = pred == ycal[i];
        if ok {
            correct += 1;
        }
        if let Some(entry) = by_label.get_mut(&head.labels[ycal[i]]) {
            entry[0] += if ok { 1 } else { 0 };
            entry[1] += 1;
        }
    }
    CalibrationReport {
        temperature: best_t,
        nll: best_loss,
        correct,
        n,
        by_label,
    }
}

#[derive(Clone)]
struct Candidate {
    tag: String,
    version: String,
    dest: PathBuf,
    report: Value,
    real: Option<Value>,
}

fn action_label_for_extra(row: &SampleRow) -> Option<String> {
    let action = row.action.as_deref().unwrap_or("");
    if ACTION_LABELS.contains(&action) {
        Some(action.to_string())
    } else {
        None
    }
}

fn build_datasets_with_combined<'a>(
    base: &BaseData,
    extra_rows: &[SampleRow],
    combined: &'a [f32],
) -> (FitData<'a>, FitData<'a>, FitData<'a>) {
    let dim = base.dim;
    let base_n = base.rows.len();

    // ---------- route head ----------
    let mut r_idx = Vec::new();
    let mut r_labels = Vec::new();
    let mut r_groups = Vec::new();
    let mut r_train = Vec::new();
    let mut r_cal = Vec::new();
    for (i, row) in base.rows.iter().enumerate() {
        if row.locale != "zh" {
            continue;
        }
        let Some(y) = row.route_y else { continue };
        r_idx.push(i);
        r_labels.push(y as usize);
        r_groups.push(row.group.clone());
        r_train.push(row.split == "train");
        r_cal.push(row.split == "calibration");
    }
    for (n, row) in extra_rows.iter().enumerate() {
        let route = match row.route.as_deref() {
            Some(r) => matches!(r, "cua" | "desktop") || r == "true",
            None => row
                .action
                .as_deref()
                .map(|a| ACTION_LABELS.contains(&a))
                .unwrap_or(false),
        };
        r_idx.push(base_n + n);
        r_labels.push(if route { 1 } else { 0 });
        r_groups.push(
            row.group
                .clone()
                .unwrap_or_else(|| format!("evolved-route-{}", n / 4)),
        );
        let split_train = row.split.as_deref().unwrap_or("train") == "train";
        r_train.push(split_train);
        r_cal.push(!split_train);
    }
    let route = FitData {
        x: combined,
        dim,
        indices: r_idx,
        labels: r_labels,
        groups: r_groups,
        train: r_train,
        cal: r_cal,
    };

    // ---------- action head ----------
    let mut a_idx = Vec::new();
    let mut a_labels = Vec::new();
    let mut a_groups = Vec::new();
    let mut a_train = Vec::new();
    let mut a_cal = Vec::new();
    for (i, row) in base.rows.iter().enumerate() {
        let Some(label) = row.action_y.as_deref() else {
            continue;
        };
        let Some(ci) = ACTION_LABELS.iter().position(|x| *x == label) else {
            continue;
        };
        a_idx.push(i);
        a_labels.push(ci);
        a_groups.push(row.group.clone());
        a_train.push(row.split == "train");
        a_cal.push(row.split == "calibration");
    }
    for (n, row) in extra_rows.iter().enumerate() {
        let Some(action) = action_label_for_extra(row) else {
            continue;
        };
        let Some(ci) = ACTION_LABELS.iter().position(|x| *x == action) else {
            continue;
        };
        a_idx.push(base_n + n);
        a_labels.push(ci);
        a_groups.push(
            row.group
                .clone()
                .unwrap_or_else(|| format!("evolved-action-{}", n / 4)),
        );
        let split_train = row.split.as_deref().unwrap_or("train") == "train";
        a_train.push(split_train);
        a_cal.push(!split_train);
    }
    let action = FitData {
        x: combined,
        dim,
        indices: a_idx,
        labels: a_labels,
        groups: a_groups,
        train: a_train,
        cal: a_cal,
    };

    // ---------- args head ----------
    let mut g_idx = Vec::new();
    let mut g_labels = Vec::new();
    let mut g_groups = Vec::new();
    let mut g_train = Vec::new();
    let mut g_cal = Vec::new();
    for (i, row) in base.rows.iter().enumerate() {
        let Some(label) = row.args_y.as_deref() else {
            continue;
        };
        let Some(ci) = ARGS_LABELS.iter().position(|x| *x == label) else {
            continue;
        };
        g_idx.push(i);
        g_labels.push(ci);
        if row.source == "missing-args" {
            g_groups.push(row.group.clone());
        } else {
            g_groups.push(format!("win-complete-{}", row.group));
        }
        let split_train = row.split == "train";
        g_train.push(split_train);
        g_cal.push(!split_train);
    }
    for (n, row) in extra_rows.iter().enumerate() {
        let Some(args) = row.args.as_deref() else {
            continue;
        };
        let Some(ci) = ARGS_LABELS.iter().position(|x| *x == args) else {
            continue;
        };
        g_idx.push(base_n + n);
        g_labels.push(ci);
        g_groups.push(
            row.group
                .clone()
                .unwrap_or_else(|| format!("evolved-args-{}", n / 4)),
        );
        let split_train = row.split.as_deref().unwrap_or("train") == "train";
        g_train.push(split_train);
        g_cal.push(!split_train);
    }
    let args = FitData {
        x: combined,
        dim,
        indices: g_idx,
        labels: g_labels,
        groups: g_groups,
        train: g_train,
        cal: g_cal,
    };
    (route, action, args)
}

fn compute_route_scan(route_head: &Head, data: &FitData) -> BTreeMap<String, Value> {
    let cal_positions: Vec<usize> = (0..data.indices.len()).filter(|&i| data.cal[i]).collect();
    let cal_indices: Vec<usize> = cal_positions.iter().map(|&i| data.indices[i]).collect();
    let probs = head_probabilities(route_head, data.x, &cal_indices, data.dim, 1.0);
    let ycal: Vec<usize> = cal_positions.iter().map(|&i| data.labels[i]).collect();
    let mut scans = BTreeMap::new();
    for threshold in ROUTE_THRESHOLDS {
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fneg = 0usize;
        for (i, probs_row) in probs.iter().enumerate() {
            let hit = probs_row[1] >= threshold;
            if hit && ycal[i] == 1 {
                tp += 1;
            } else if hit {
                fp += 1;
            } else if ycal[i] == 1 {
                fneg += 1;
            }
        }
        let precision = round_to(tp as f64 / (tp + fp).max(1) as f64, 3);
        let recall = round_to(tp as f64 / (tp + fneg).max(1) as f64, 3);
        scans.insert(
            format!("{threshold}"),
            json!({ "tp": tp, "fp": fp, "fn": fneg, "precision": precision, "recall": recall }),
        );
    }
    scans
}

fn train_candidate(
    base: &BaseData,
    client: &Path,
    cache_root: &Path,
    candidates_root: &Path,
    version: &str,
    extra_rows: &[SampleRow],
) -> R<(PathBuf, Value)> {
    let dest = candidates_root.join(version);
    fs::create_dir_all(&dest)?;
    let inputs: Vec<String> = extra_rows
        .iter()
        .map(|row| serde_json::to_string(row).unwrap_or_default())
        .collect();
    fs::write(dest.join("evolved_inputs.jsonl"), inputs.join("\n") + "\n")?;
    println!(
        "auto training {version} with {} extra rows",
        extra_rows.len()
    );
    let extra_texts: Vec<String> = extra_rows.iter().map(|r| r.text.clone()).collect();
    let started = Instant::now();
    let extra_x = extract_features(&extra_texts, client, cache_root)?;
    println!(
        "extra features extracted in {:.1}s",
        started.elapsed().as_secs_f32()
    );
    let mut combined = Vec::with_capacity(base.features.len() + extra_x.len());
    combined.extend_from_slice(&base.features);
    combined.extend_from_slice(&extra_x);
    let (route_ds, action_ds, args_ds) = build_datasets_with_combined(base, extra_rows, &combined);
    let t0 = Instant::now();
    let mut route_head = fit_linear(&route_ds, &ROUTE_LABELS);
    let route_cal = calibrate(&mut route_head, &route_ds);
    let scans = compute_route_scan(&route_head, &route_ds);
    println!("route trained in {:.1}s", t0.elapsed().as_secs_f32());
    let t0 = Instant::now();
    let mut action_head = fit_linear(&action_ds, &ACTION_LABELS);
    let action_cal = calibrate(&mut action_head, &action_ds);
    println!("action trained in {:.1}s", t0.elapsed().as_secs_f32());
    let t0 = Instant::now();
    let mut args_head = fit_linear(&args_ds, &ARGS_LABELS);
    let args_cal = calibrate(&mut args_head, &args_ds);
    println!("args trained in {:.1}s", t0.elapsed().as_secs_f32());

    let gates = json!({
        "action_ok": action_cal.correct as f64 / action_cal.n.max(1) as f64 >= 0.95,
        "args_ok": args_cal.correct as f64 / args_cal.n.max(1) as f64 >= 0.95,
        "route_precision_ok": scans.get("0.9").and_then(|v| v["precision"].as_f64()).unwrap_or(0.0) >= 0.8,
        "route_recall_ok": scans.get("0.9").and_then(|v| v["recall"].as_f64()).unwrap_or(0.0) >= 0.7,
    });
    let mut heads_report = Map::new();
    for (name, head, stats) in [
        ("island-cua-route-head.json", &route_head, &route_cal),
        ("island-cua-action-head.json", &action_head, &action_cal),
        ("island-cua-args-head.json", &args_head, &args_cal),
    ] {
        let path = dest.join(name);
        let bytes = serde_json::to_string(head)?;
        fs::write(&path, bytes.as_bytes())?;
        heads_report.insert(
            name.to_string(),
            json!({
                "calibration": stats,
                "sha256": sha256_file(&path)?,
            }),
        );
    }
    let report = json!({
        "model_version": version,
        "feature_version": FEATURE_VERSION,
        "model_sha256": MODEL_SHA,
        "vocab_sha256": VOCAB_SHA,
        "inputs": {"base_dataset": "frozen-rust-migration-v1"},
        "extra_samples": extra_rows.len(),
        "heads": heads_report,
        "route_threshold_scan": scans,
        "gates": gates,
    });
    fs::write(
        dest.join("report.json"),
        format!("{}\n", serde_json::to_string_pretty(&report)?),
    )?;
    println!("auto gates {gates} candidate {}", dest.display());
    Ok((dest, report))
}

fn evaluate_real_split(
    heads_dir: &Path,
    rows: &[SampleRow],
    temperatures: &HashMap<String, f64>,
    negatives: &[String],
    client: &Path,
    cache_root: &Path,
) -> R<Option<Value>> {
    if rows.is_empty() {
        return Ok(None);
    }
    let route_head_path = heads_dir.join(CUA_HEADS[0]);
    let action_head_path = heads_dir.join(CUA_HEADS[1]);
    if !route_head_path.is_file() || !action_head_path.is_file() {
        return Ok(None);
    }
    let positive_texts: Vec<String> = rows.iter().map(|r| r.text.clone()).collect();
    let positive_set: HashSet<String> = positive_texts.iter().cloned().collect();
    let negatives: Vec<String> = negatives
        .iter()
        .filter(|t| !t.is_empty() && !positive_set.contains(*t))
        .cloned()
        .collect();
    let mut texts = positive_texts.clone();
    texts.extend(negatives.clone());
    let vectors = match extract_features(&texts, client, cache_root) {
        Ok(v) => v,
        Err(error) => {
            println!("real holdout extract failed: {error}");
            return Ok(None);
        }
    };
    let route_head: Head = serde_json::from_str(&fs::read_to_string(&route_head_path)?)?;
    let action_head: Head = serde_json::from_str(&fs::read_to_string(&action_head_path)?)?;
    let npos = positive_texts.len();
    let total = texts.len();
    let dim = HIDDEN_DIM;
    let indices: Vec<usize> = (0..total).collect();
    let route_probs = head_probabilities(
        &route_head,
        &vectors,
        &indices,
        dim,
        *temperatures.get(CUA_HEADS[0]).unwrap_or(&1.0),
    );
    let pos_indices: Vec<usize> = (0..npos).collect();
    let action_probs = head_probabilities(
        &action_head,
        &vectors,
        &pos_indices,
        dim,
        *temperatures.get(CUA_HEADS[1]).unwrap_or(&1.0),
    );
    let cua_idx = route_head
        .labels
        .iter()
        .position(|l| l == "cua")
        .unwrap_or(route_head.labels.len().saturating_sub(1));
    let confidences: Vec<f64> = route_probs[..npos].iter().map(|p| p[cua_idx]).collect();
    let negative_confidences: Vec<f64> = route_probs[npos..].iter().map(|p| p[cua_idx]).collect();
    let n = rows.len();
    let mut action_total = 0usize;
    let mut action_ok = 0usize;
    let mut task90 = 0usize;
    let mut task95 = 0usize;
    // 方案 §5.2 分层评估：应用隔离（by_app）与按动作分层（by_action：读/写/控制）共用同一聚合口径。
    let mut by_app: BTreeMap<String, SliceAgg> = BTreeMap::new();
    let mut by_action: BTreeMap<String, SliceAgg> = BTreeMap::new();
    for (index, row) in rows.iter().enumerate() {
        let truth = row.action.as_deref().unwrap_or("");
        let mut action_correct: Option<bool> = None;
        if let Some(ai) = action_head.labels.iter().position(|l| l == truth) {
            action_total += 1;
            let probs = &action_probs[index];
            let mut best = 0usize;
            for j in 1..probs.len() {
                if probs[j] > probs[best] {
                    best = j;
                }
            }
            let correct = best == ai;
            action_correct = Some(correct);
            if correct {
                action_ok += 1;
            }
        }
        let ok = action_correct.unwrap_or(true);
        if confidences[index] >= 0.90 && ok {
            task90 += 1;
        }
        if confidences[index] >= 0.95 && ok {
            task95 += 1;
        }
        let task90_ok = confidences[index] >= 0.90 && ok;
        // 方案 §5.2 应用隔离评估：按应用分层报告留出集上的路由/动作/任务正确率（仅含带 app_id 的样本）。
        if let Some(app_id) = row
            .extra
            .get("app_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|app| !app.is_empty())
        {
            by_app.entry(app_id.to_string()).or_default().record(
                confidences[index],
                action_correct,
                task90_ok,
            );
        }
        // 方案 §5.2/§5.3 按动作分层：读/写/控制各自 task_acc90/action_acc/route_mean，定位单一动作退化。
        if !truth.is_empty() {
            by_action.entry(truth.to_string()).or_default().record(
                confidences[index],
                action_correct,
                task90_ok,
            );
        }
    }
    let mut result = json!({
        "n": n,
        "route_mean": round_to(confidences.iter().sum::<f64>() / n as f64, 4),
        "route_recall70": round_to(confidences.iter().filter(|c| **c >= 0.70).count() as f64 / n as f64, 4),
        "route_recall90": round_to(confidences.iter().filter(|c| **c >= 0.90).count() as f64 / n as f64, 4),
        "route_recall95": round_to(confidences.iter().filter(|c| **c >= 0.95).count() as f64 / n as f64, 4),
        "action_n": action_total,
        "action_acc": if action_total > 0 { Some(round_to(action_ok as f64 / action_total as f64, 4)) } else { None },
        "task_acc90": round_to(task90 as f64 / n as f64, 4),
        "task_acc95": round_to(task95 as f64 / n as f64, 4),
    });
    let neg_n = negative_confidences.len();
    if neg_n > 0 {
        let tp90 = confidences.iter().filter(|c| **c >= 0.90).count();
        let fp90 = negative_confidences.iter().filter(|c| **c >= 0.90).count();
        let fp95 = negative_confidences.iter().filter(|c| **c >= 0.95).count();
        let fp70 = negative_confidences.iter().filter(|c| **c >= 0.70).count();
        let obj = result.as_object_mut().unwrap();
        obj.insert("negative_n".into(), json!(neg_n));
        obj.insert(
            "route_fpr70".into(),
            json!(round_to(fp70 as f64 / neg_n as f64, 4)),
        );
        obj.insert(
            "route_fpr90".into(),
            json!(round_to(fp90 as f64 / neg_n as f64, 4)),
        );
        obj.insert(
            "route_fpr95".into(),
            json!(round_to(fp95 as f64 / neg_n as f64, 4)),
        );
        obj.insert(
            "route_precision90".into(),
            if tp90 + fp90 > 0 {
                json!(round_to(tp90 as f64 / (tp90 + fp90) as f64, 4))
            } else {
                Value::Null
            },
        );
    }
    if !by_app.is_empty() {
        let mut apps = Map::new();
        for (app_id, agg) in by_app {
            apps.insert(app_id, agg.to_json());
        }
        result
            .as_object_mut()
            .unwrap()
            .insert("by_app".into(), Value::Object(apps));
    }
    if !by_action.is_empty() {
        let mut actions = Map::new();
        for (action, agg) in by_action {
            actions.insert(action, agg.to_json());
        }
        result
            .as_object_mut()
            .unwrap()
            .insert("by_action".into(), Value::Object(actions));
    }
    Ok(Some(result))
}

/// 留出集分层聚合：按应用或按动作统计样本数、task@90、动作正确率与 route 均值。
#[derive(Default)]
struct SliceAgg {
    n: usize,
    action_total: usize,
    action_ok: usize,
    task90: usize,
    route_sum: f64,
}

impl SliceAgg {
    fn record(&mut self, confidence: f64, action_correct: Option<bool>, task90_ok: bool) {
        self.n += 1;
        self.route_sum += confidence;
        if let Some(correct) = action_correct {
            self.action_total += 1;
            if correct {
                self.action_ok += 1;
            }
        }
        if task90_ok {
            self.task90 += 1;
        }
    }

    fn to_json(&self) -> Value {
        let n = self.n.max(1) as f64;
        json!({
            "n": self.n,
            "task_acc90": round_to(self.task90 as f64 / n, 4),
            "action_n": self.action_total,
            "action_acc": if self.action_total > 0 {
                Some(round_to(self.action_ok as f64 / self.action_total as f64, 4))
            } else {
                None
            },
            "route_mean": round_to(self.route_sum / n, 4),
        })
    }
}

fn metrics_f64(metrics: &Value, key: &str) -> Option<f64> {
    metrics.get(key).and_then(|v| v.as_f64())
}

fn real_rank(metrics: Option<&Value>) -> (f64, f64, f64, f64, f64) {
    let Some(metrics) = metrics else {
        return (-1.0, -1.0, -1.0, -1.0, -1.0);
    };
    let task90 = metrics_f64(metrics, "task_acc90").unwrap_or(-1.0);
    let second = if metrics.get("route_fpr90").is_some() {
        1.0 - metrics_f64(metrics, "route_fpr90").unwrap_or(0.0)
    } else {
        metrics_f64(metrics, "route_recall90").unwrap_or(-1.0)
    };
    let task95 = metrics_f64(metrics, "task_acc95").unwrap_or(-1.0);
    let action_acc = metrics_f64(metrics, "action_acc").unwrap_or(-1.0);
    let route_mean = metrics_f64(metrics, "route_mean").unwrap_or(-1.0);
    (task90, second, task95, action_acc, route_mean)
}

/// 方案 §5.3 离线门槛：按动作分层每组至少 30 个独立正例才据以阻断；样本不足只观察不阻断。
const ACTION_GATE_MIN_SAMPLES: usize = 30;

/// 比较候选与生产版本在 `by_action` 上的 task_acc90（同批留出样本）：
/// 返回 (阻断项, 观察项)。某动作 n≥min_n 且候选 task_acc90 低于生产 → 阻断；
/// 0<n<min_n 且落后 → 仅观察（样本不足只观察，不虚构显著性）。
fn action_slice_regressions(
    candidate: &Value,
    production: &Value,
    min_n: usize,
) -> (Vec<String>, Vec<String>) {
    let mut blocking = Vec::new();
    let mut observed = Vec::new();
    let Some(cand_actions) = candidate.get("by_action").and_then(Value::as_object) else {
        return (blocking, observed);
    };
    let Some(prod_actions) = production.get("by_action").and_then(Value::as_object) else {
        return (blocking, observed);
    };
    for (action, cand) in cand_actions {
        let Some(prod) = prod_actions.get(action) else {
            continue;
        };
        let cand_n = cand.get("n").and_then(Value::as_u64).unwrap_or(0);
        let prod_n = prod.get("n").and_then(Value::as_u64).unwrap_or(0);
        let n = cand_n.min(prod_n) as usize;
        if n == 0 {
            continue;
        }
        let cand_task = metrics_f64(cand, "task_acc90").unwrap_or(0.0);
        let prod_task = metrics_f64(prod, "task_acc90").unwrap_or(0.0);
        if cand_task + 1e-9 < prod_task {
            let note = format!(
                "action {action}: task_acc90 {cand_task:.4} < production {prod_task:.4} (n={n})"
            );
            if n >= min_n {
                blocking.push(note);
            } else {
                observed.push(note);
            }
        }
    }
    blocking.sort();
    observed.sort();
    (blocking, observed)
}

fn real_floor_ok(metrics: &Value) -> bool {
    if metrics_f64(metrics, "task_acc90").unwrap_or(0.0) < 0.6 {
        return false;
    }
    if let Some(action_acc) = metrics_f64(metrics, "action_acc") {
        if action_acc < 0.7 {
            return false;
        }
    }
    if metrics
        .get("negative_n")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        >= 5
        && metrics_f64(metrics, "route_fpr90").unwrap_or(0.0) > 0.25
    {
        return false;
    }
    true
}

fn regression_guard(report: &Value, manifest: &Value) -> Vec<String> {
    let mut problems = Vec::new();
    let Some(previous) = manifest.get("cua_heads") else {
        return problems;
    };
    if !previous.is_object() {
        return problems;
    }
    let old_calibration = previous.get("calibration").and_then(|v| v.as_object());
    for name in CUA_HEADS {
        let cand = report
            .get("heads")
            .and_then(|v| v.get(name))
            .and_then(|v| v.get("calibration"));
        let old = old_calibration.and_then(|m| m.get(name));
        let (Some(c), Some(o)) = (cand, old) else {
            continue;
        };
        let cn = c.get("n").and_then(|v| v.as_u64()).unwrap_or(0);
        let on = o.get("n").and_then(|v| v.as_u64()).unwrap_or(0);
        if cn == 0 || on == 0 {
            continue;
        }
        let cand_rate = c.get("correct").and_then(|v| v.as_f64()).unwrap_or(0.0) / cn as f64;
        let old_rate = o.get("correct").and_then(|v| v.as_f64()).unwrap_or(0.0) / on as f64;
        if cand_rate < old_rate - 0.01 {
            problems.push(format!(
                "{name} accuracy {cand_rate:.3} < {old_rate:.3} - 0.01"
            ));
        }
    }
    if let (Some(old_scan), Some(new_scan)) = (
        previous
            .get("route_threshold_scan")
            .and_then(|v| v.as_object()),
        report
            .get("route_threshold_scan")
            .and_then(|v| v.as_object()),
    ) {
        for threshold in ["0.9", "0.95"] {
            let (Some(old), Some(new)) = (old_scan.get(threshold), new_scan.get(threshold)) else {
                continue;
            };
            let old_recall = old.get("recall").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let new_recall = new.get("recall").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if new_recall < old_recall - 0.01 {
                problems.push(format!(
                    "route@{threshold} recall {new_recall:.3} < {old_recall:.3} - 0.01"
                ));
            }
            let old_precision = old.get("precision").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let new_precision = new.get("precision").and_then(|v| v.as_f64()).unwrap_or(0.0);
            if new_precision < old_precision - 0.01 {
                problems.push(format!(
                    "route@{threshold} precision {new_precision:.3} < {old_precision:.3} - 0.01"
                ));
            }
        }
    }
    problems
}

fn install_release(
    candidate: &Path,
    version: &str,
    models_root: &Path,
    allow_regression: bool,
    client: &Path,
) -> R<String> {
    let report: Value = serde_json::from_str(&fs::read_to_string(candidate.join("report.json"))?)?;
    if report["model_version"].as_str() != Some(version) {
        return Err(format!(
            "candidate report version mismatch: {} != {version}",
            report["model_version"]
        )
        .into());
    }
    let gates_ok = report["gates"]
        .as_object()
        .map(|m| m.values().all(|v| v.as_bool().unwrap_or(false)))
        .unwrap_or(false);
    if !gates_ok {
        return Err(format!("candidate gates not passed: {}", report["gates"]).into());
    }
    let jev = models_root.join("jev");
    let manifest_path = jev.join("manifest.json");
    let current_bytes = fs::read(&manifest_path)?;
    let current: Value = serde_json::from_slice(&current_bytes)?;
    let regressions = regression_guard(&report, &current);
    if !regressions.is_empty() && !allow_regression {
        return Err(format!("candidate regression: {}", regressions.join("; ")).into());
    }
    let old_version = current["model_version"]
        .as_str()
        .ok_or("manifest missing model_version")?;
    let Some(rpos) = old_version.rfind("-r") else {
        return Err(format!("cannot derive next release from {old_version}").into());
    };
    let prefix = &old_version[..rpos + 2];
    let old_num: u64 = old_version[rpos + 2..].parse()?;
    let old_release = jev.join("releases").join(old_version);
    if !old_release.is_dir() {
        return Err(format!(
            "missing active release directory: {}",
            old_release.display()
        )
        .into());
    }
    if let Some(files) = current["files"].as_object() {
        for (name, expected) in files {
            let expected = expected.as_str().unwrap_or("");
            if sha256_file(&old_release.join(name))? != expected {
                return Err(format!("active release drift: {name}").into());
            }
        }
    }
    let mut number = old_num + 1;
    let mut new_version = format!("{prefix}{number}");
    while jev.join("releases").join(&new_version).exists() {
        number += 1;
        new_version = format!("{prefix}{number}");
    }
    let new_release = jev.join("releases").join(&new_version);
    fs::create_dir_all(&new_release)?;
    let old_files = current["files"].as_object().cloned().unwrap_or_default();
    let mut files = old_files.clone();
    for name in old_files.keys() {
        fs::copy(old_release.join(name), new_release.join(name))?;
    }
    for name in CUA_HEADS {
        let expected = report["heads"][name]["sha256"]
            .as_str()
            .ok_or_else(|| format!("candidate hash missing: {name}"))?;
        let bytes = fs::read(candidate.join(name))?;
        if !sha256_bytes(&bytes).eq_ignore_ascii_case(expected) {
            return Err(format!("candidate hash mismatch: {name}").into());
        }
        // 安装前只读冒烟：候选头必须能被桌面端按同一契约解析，避免装完重启才发现不兼容。
        let labels =
            head_labels_for(name).ok_or_else(|| format!("unknown candidate head: {name}"))?;
        validate_head_bytes(name, &bytes, labels)
            .map_err(|error| format!("candidate smoke failed: {error}"))?;
        fs::write(new_release.join(name), &bytes)?;
        files.insert(name.to_string(), json!(expected));
    }
    let mut calibration = Map::new();
    for name in CUA_HEADS {
        calibration.insert(
            name.to_string(),
            report["heads"][name]["calibration"].clone(),
        );
    }
    let mut calibration = Map::new();
    for name in CUA_HEADS {
        calibration.insert(
            name.to_string(),
            report["heads"][name]["calibration"].clone(),
        );
    }
    let installed_at = Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false);
    let report_sha = sha256_file(&candidate.join("report.json"))?;
    let mut package = current.clone();
    let obj = package
        .as_object_mut()
        .ok_or("manifest root is not object")?;
    obj.insert("model_version".into(), json!(new_version));
    obj.insert("files".into(), Value::Object(files));
    obj.insert(
        "cua_heads".into(),
        json!({
            "candidate": version,
            "candidate_report_sha256": &report_sha,
            "gates": report["gates"],
            "calibration": calibration,
            "route_threshold_scan": report["route_threshold_scan"],
            "evolved_at": &installed_at,
        }),
    );
    // 发布治理：清单记录训练器版本、来源候选与上一版本摘要，配合 previous-*.json 支持回滚与审计。
    obj.insert(
        "evolve".into(),
        json!({
            "trainer": "jev-evolve",
            "trainer_version": env!("CARGO_PKG_VERSION"),
            "candidate": version,
            "installed_at": &installed_at,
            "from_version": old_version,
            "previous_manifest_sha256": sha256_bytes(&current_bytes),
            "report_sha256": &report_sha,
            "gates": report["gates"],
            "governance": {
                "validator_version": "cua-audit-v1",
                "runtime_contract": runtime_contract(client),
            },
        }),
    );
    let mut payload = serde_json::to_string_pretty(&package)?;
    payload.push('\n');
    fs::write(new_release.join("manifest.json"), payload.as_bytes())?;
    let previous = jev.join(format!("previous-{}.json", sha256_bytes(&current_bytes)));
    if !previous.exists() {
        fs::write(&previous, &current_bytes)?;
    }
    let temp = jev.join(format!(".manifest.tmp-{}", std::process::id()));
    fs::write(&temp, payload.as_bytes())?;
    if fs::rename(&temp, &manifest_path).is_err() {
        fs::copy(&temp, &manifest_path)?;
        let _ = fs::remove_file(&temp);
    }
    if let Err(error) = append_history(
        &jev,
        &json!({
            "at": &installed_at,
            "event": "installed",
            "from_version": old_version,
            "to_version": &new_version,
            "candidate": version,
            "report_sha256": &report_sha,
            "gates": report["gates"],
        }),
    ) {
        println!("warning: evolve history not recorded: {error}");
    }
    Ok(new_version)
}

/// 安装后立刻对活动版本做一次全包只读冒烟：失败则自动回滚到上一份可验证清单，
/// 并写 `install-verify-failed` 审计与返回错误（调用方按 install blocked 记录）。
fn install_and_verify(
    candidate: &Path,
    version: &str,
    models_root: &Path,
    allow_regression: bool,
    client: &Path,
) -> R<String> {
    let installed = install_release(candidate, version, models_root, allow_regression, client)?;
    match verify_active_release(models_root) {
        Ok(summary) => {
            let at = Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false);
            if let Err(error) = append_history(
                &models_root.join("jev"),
                &json!({
                    "at": &at,
                    "event": "install-verified",
                    "to_version": &installed,
                    "files": summary["files"],
                }),
            ) {
                println!("warning: evolve history not recorded: {error}");
            }
            Ok(installed)
        }
        Err(error) => {
            let rollback = rollback_previous_manifest_locked(models_root);
            let note = match &rollback {
                Ok(previous) => {
                    format!("post-install verify failed: {error}; rolled back to {previous}")
                }
                Err(rollback_error) => {
                    format!(
                        "post-install verify failed: {error}; rollback failed: {rollback_error}"
                    )
                }
            };
            let at = Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false);
            if let Err(history_error) = append_history(
                &models_root.join("jev"),
                &json!({
                    "at": &at,
                    "event": "install-verify-failed",
                    "candidate": version,
                    "error": error.to_string(),
                }),
            ) {
                println!("warning: evolve history not recorded: {history_error}");
            }
            Err(note.into())
        }
    }
}

/// 追加一条发布审计记录（`jev/evolve-history.ndjson`）。写失败只告警，不影响已完成的安装/回滚。
fn append_history(jev: &Path, entry: &Value) -> std::io::Result<()> {
    use std::io::Write;
    let path = jev.join("evolve-history.ndjson");
    let mut line = serde_json::to_string(entry).map_err(std::io::Error::other)?;
    line.push('\n');
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    file.write_all(line.as_bytes())
}

fn safe_release_version(version: &str) -> bool {
    !version.is_empty()
        && version.len() <= 96
        && !version.contains('/')
        && !version.contains('\\')
        && !version.contains("..")
}

/// 校验一份历史清单是否与桌面端加载契约兼容（元数据、release 目录、文件摘要与头形状/标签），
/// 返回可恢复的版本号；不兼容快照在回滚选择时跳过。
fn usable_manifest_version(jev: &Path, manifest: &Value) -> Option<String> {
    if manifest.get("enabled").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    if manifest.get("feature_version").and_then(Value::as_str) != Some(FEATURE_VERSION) {
        return None;
    }
    if manifest.get("locale").and_then(Value::as_str) != Some("zh") {
        return None;
    }
    for (key, expected) in [("model_sha256", MODEL_SHA), ("vocab_sha256", VOCAB_SHA)] {
        let ok = manifest
            .get(key)
            .and_then(Value::as_str)
            .map(|value| value.eq_ignore_ascii_case(expected))
            .unwrap_or(false);
        if !ok {
            return None;
        }
    }
    if let Some(governance) = manifest
        .get("evolve")
        .and_then(|value| value.get("governance"))
    {
        if governance.get("validator_version").and_then(Value::as_str) != Some("cua-audit-v1") {
            return None;
        }
    }
    let version = manifest.get("model_version")?.as_str()?;
    if !safe_release_version(version) {
        return None;
    }
    let files = manifest.get("files")?.as_object()?;
    if files.is_empty() {
        return None;
    }
    let dir = jev.join("releases").join(version);
    if !dir.is_dir() {
        return None;
    }
    for (name, expected) in files {
        if !safe_release_version(name) {
            return None;
        }
        let labels = head_labels_for(name)?;
        let expected = expected.as_str()?;
        let bytes = fs::read(dir.join(name)).ok()?;
        if !sha256_bytes(&bytes).eq_ignore_ascii_case(expected) {
            return None;
        }
        validate_head_bytes(name, &bytes, labels).ok()?;
    }
    Some(version.to_string())
}

/// 从 `jev/previous-*.json` 快照中恢复最近一份「目录存在且摘要全部匹配」的历史清单。
/// 回滚只切换活动清单；文件与当前版本均保留，被回滚版本的清单另存为 `rolled-back-<sha>.json`，
/// 以免后续再次回滚时在相邻版本间来回弹跳。返回恢复后的版本号。
fn rollback_previous_manifest(models_root: &Path) -> R<String> {
    let evo_dir = models_root.join("jev/candidates/cua-evolve");
    fs::create_dir_all(&evo_dir)?;
    let Some(_lock) = acquire_evolve_lock(&evo_dir)? else {
        return Err("evolution is running; rollback skipped".into());
    };
    rollback_previous_manifest_locked(models_root)
}

/// 调用方已持有 `.evolve.lock` 时的回滚实现（自动安装后的校验失败回滚复用）。
fn rollback_previous_manifest_locked(models_root: &Path) -> R<String> {
    let jev = models_root.join("jev");
    let manifest_path = jev.join("manifest.json");
    let current_bytes = fs::read(&manifest_path).unwrap_or_default();
    let active_version = serde_json::from_slice::<Value>(&current_bytes)
        .ok()
        .and_then(|value| {
            value
                .get("model_version")
                .and_then(Value::as_str)
                .map(str::to_string)
        });
    let mut snapshots: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&jev)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("previous-") || !name.ends_with(".json") {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        snapshots.push((modified, entry.path()));
    }
    snapshots.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (_, path) in snapshots {
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let Ok(value) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        let Some(version) = usable_manifest_version(&jev, &value) else {
            continue;
        };
        if active_version.as_deref() == Some(version.as_str()) {
            continue;
        }
        if !current_bytes.is_empty() {
            let parked = jev.join(format!("rolled-back-{}.json", sha256_bytes(&current_bytes)));
            if !parked.exists() {
                if let Err(error) = fs::write(&parked, &current_bytes) {
                    println!("warning: rolled-back manifest not parked: {error}");
                }
            }
        }
        let temp = jev.join(format!(".manifest.rollback.tmp-{}", std::process::id()));
        fs::write(&temp, &bytes)?;
        if fs::rename(&temp, &manifest_path).is_err() {
            fs::copy(&temp, &manifest_path)?;
            let _ = fs::remove_file(&temp);
        }
        let from_version = active_version.clone().unwrap_or_else(|| "unknown".into());
        let at = Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false);
        if let Err(error) = append_history(
            &jev,
            &json!({
                "at": &at,
                "event": "rollback",
                "from_version": &from_version,
                "to_version": &version,
                "snapshot": path.file_name().and_then(|name| name.to_str()).unwrap_or(""),
            }),
        ) {
            println!("warning: evolve history not recorded: {error}");
        }
        println!("rolled back JEV manifest: {from_version} -> {version}");
        return Ok(version);
    }
    Err("no valid previous JEV manifest snapshot available for rollback".into())
}

/// 发布治理入口（CLI / 后续产品命令可复用）：回滚到上一份可验证的历史清单。
pub fn rollback_previous(models_root: &Path) -> Result<String, String> {
    rollback_previous_manifest(models_root).map_err(|error| error.to_string())
}

fn combined_action(commands: &[String]) -> Option<String> {
    let mut kinds: HashSet<String> = HashSet::new();
    for command in commands {
        let cmd = command.split('<').next().unwrap_or("").trim();
        let name = cmd.split_whitespace().next().unwrap_or("").to_lowercase();
        if name.is_empty() {
            continue;
        }
        if name.starts_with("clear-")
            || matches!(name.as_str(), "clear" | "reset" | "wipe" | "erase")
            || matches!(
                name.as_str(),
                "new-tab" | "next-tab" | "prev-tab" | "switch-tab" | "close-tab"
            )
            || name.starts_with("reload")
            || name.starts_with("refresh")
        {
            kinds.insert("control".into());
            continue;
        }
        if ["send", "type", "reply", "input", "write"]
            .iter()
            .any(|t| name.contains(t))
        {
            kinds.insert("write".into());
        } else if ["read", "mention", "list", "inspect", "get", "view", "show"]
            .iter()
            .any(|t| name.contains(t))
        {
            kinds.insert("read".into());
        } else {
            kinds.insert("control".into());
        }
    }
    if kinds.is_empty() {
        None
    } else if kinds.contains("write") {
        Some("write".into())
    } else if kinds.len() == 1 && kinds.contains("read") {
        Some("read".into())
    } else {
        Some("control".into())
    }
}

/// P0 证据链入训守卫：带新审计字段（eligibleForTraining/goalStatus/userFeedback/evidenceKind）的遥测
/// 必须独立通过且无冲突反馈；缺这些字段的历史记录保持旧 `learning.verified` 兼容（方案 §4.2）。
fn training_sample_eligible(record: &Value, learn: &Map<String, Value>) -> bool {
    if learn.get("verified").and_then(Value::as_bool) != Some(true) {
        return false;
    }
    if let Some(outcome) = record.get("outcome").and_then(Value::as_str) {
        if outcome != "verified" {
            return false;
        }
    }
    if record.get("eligibleForTraining").and_then(Value::as_bool) == Some(false) {
        return false;
    }
    if let Some(goal) = record.get("goalStatus").and_then(Value::as_str) {
        if matches!(goal, "fail" | "unknown") {
            return false;
        }
    }
    if let Some(feedback) = record.get("userFeedback").and_then(Value::as_str) {
        if matches!(feedback, "approval-rejected" | "stopped") {
            return false;
        }
    }
    if let Some(kind) = record.get("evidenceKind").and_then(Value::as_str) {
        if matches!(kind, "none" | "unknown") {
            return false;
        }
    }
    true
}

/// 用户纠错/撤销记录：遥测中 `kind=correction, action=revoke` 的 taskId 集合。
/// 被撤销任务的样本不再进入训练池，也不参与派生评估。
fn revoked_task_ids(path: &Path) -> HashSet<String> {
    let mut revoked = HashSet::new();
    let Ok(text) = fs::read_to_string(path) else {
        return revoked;
    };
    for line in text.lines() {
        let Ok(record) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        if record.get("kind").and_then(Value::as_str) != Some("correction")
            || record.get("action").and_then(Value::as_str) != Some("revoke")
        {
            continue;
        }
        if let Some(task) = record
            .get("taskId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            revoked.insert(task.to_string());
        }
    }
    revoked
}

fn telemetry_examples(path: &Path) -> Vec<SampleRow> {
    let mut rows = Vec::new();
    if !path.is_file() {
        return rows;
    }
    let Ok(text) = fs::read_to_string(path) else {
        return rows;
    };
    let revoked = revoked_task_ids(path);
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(record) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if ["taskId", "ticketId"].iter().any(|key| {
            record
                .get(*key)
                .and_then(Value::as_str)
                .map(str::trim)
                .is_some_and(|id| revoked.contains(id))
        }) {
            continue;
        }
        let Some(learn) = record.get("learning").and_then(|v| v.as_object()) else {
            continue;
        };
        if !training_sample_eligible(&record, learn) {
            continue;
        }
        let sample_text = learn
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let commands: Vec<String> = learn
            .get("commands")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        if sample_text.is_empty() || commands.is_empty() {
            continue;
        }
        let explicit = learn
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_lowercase();
        let mut action = if ["read", "write", "control"].contains(&explicit.as_str()) {
            explicit
        } else {
            combined_action(&commands).unwrap_or_else(|| "control".into())
        };
        if action == "write"
            && commands.iter().any(|c| {
                let name = c
                    .split('<')
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_lowercase();
                name.starts_with("clear-")
                    || matches!(name.as_str(), "clear" | "reset" | "wipe" | "erase")
                    || matches!(
                        name.as_str(),
                        "new-tab" | "next-tab" | "prev-tab" | "switch-tab" | "close-tab"
                    )
                    || name.starts_with("reload")
                    || name.starts_with("refresh")
            })
            && commands.iter().all(|c| {
                let name = c
                    .split('<')
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_lowercase();
                name.starts_with("clear-")
                    || matches!(name.as_str(), "clear" | "reset" | "wipe" | "erase")
                    || matches!(
                        name.as_str(),
                        "new-tab" | "next-tab" | "prev-tab" | "switch-tab" | "close-tab"
                    )
                    || name.starts_with("reload")
                    || name.starts_with("refresh")
                    || ["read", "mention", "list", "inspect", "get", "view", "show"]
                        .iter()
                        .any(|t| name.contains(t))
            })
        {
            action = "control".into();
        }
        let ticket = record
            .get("ticketId")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let group = if !ticket.trim().is_empty() {
            format!("telemetry-{}", ticket.chars().take(8).collect::<String>())
        } else {
            format!("telemetry-{}", rows.len() / 4)
        };
        // 方案 §5.2 应用隔离/按应用评估：保留应用 id 供留出评估按应用分层（不存用户原文）。
        let app_id = learn
            .get("appId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|app| !app.is_empty());
        let mut extra = BTreeMap::new();
        if let Some(app_id) = app_id {
            extra.insert("app_id".into(), json!(app_id));
        }
        rows.push(SampleRow {
            text: sample_text,
            route: Some("cua".into()),
            action: Some(action),
            args: None,
            split: Some("train".into()),
            group: Some(group),
            source: Some("telemetry".into()),
            extra,
        });
    }
    println!(
        "telemetry loaded {} verified learning rows from {}",
        rows.len(),
        path.display()
    );
    rows
}

fn routing_negatives(path: &Path, limit: usize) -> Vec<String> {
    let mut records: Vec<(String, String, String, String)> = Vec::new();
    let mut verified_positives: HashSet<String> = HashSet::new();
    let mut desktop_texts: HashSet<String> = HashSet::new();
    if let Ok(text) = fs::read_to_string(path) {
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(record) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if let Some(learn) = record.get("learning").and_then(|v| v.as_object()) {
                if learn.get("verified").and_then(|v| v.as_bool()) == Some(true) {
                    let learned = learn
                        .get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_lowercase();
                    if !learned.is_empty() {
                        verified_positives.insert(learned);
                    }
                }
            }
            if record.get("kind").and_then(|v| v.as_str()) != Some("routing") {
                continue;
            }
            let text = record
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let decision = record
                .get("decision")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let reason = record
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if text.is_empty() {
                continue;
            }
            let key = text.to_lowercase();
            if decision == "desktop" {
                desktop_texts.insert(key.clone());
            }
            records.push((text, decision, reason, key));
        }
    }
    let mut texts = Vec::new();
    let mut seen = HashSet::new();
    for (text, decision, reason, key) in records {
        if decision.is_empty()
            || decision == "desktop"
            || verified_positives.contains(&key)
            || desktop_texts.contains(&key)
            || reason.starts_with("cua-route")
        {
            continue;
        }
        if seen.insert(key) {
            texts.push(text);
        }
    }
    if texts.len() > limit {
        texts.split_off(texts.len() - limit)
    } else {
        texts
    }
}

/// 自动进化的真实正例 holdout 规模：约 20%，小样本至少 4、上限 32（避免 8 条 holdout 的单条 12.5pp 抖动），
/// 且不超过一半样本，保证仍有足够训练集。
fn auto_positive_holdout_n(total: usize) -> usize {
    if total < 10 {
        return 0;
    }
    let rounded = ((total as f64) * 0.2).round_ties_even() as usize;
    rounded.clamp(4, 32).min(total / 2).min(total - 1)
}

/// 路由负例 holdout 规模：约 20%，上限 59（对应方案 §5.1「零误报下 FPR90 单侧 95% 上界 ≤5% 至少需 59 条」）。
fn auto_negative_holdout_n(total: usize) -> usize {
    if total < 4 {
        return total;
    }
    let rounded = ((total as f64) * 0.2).round_ties_even() as usize;
    rounded.clamp(2, 59).min(total)
}

fn split_real_negatives(negatives: &[String]) -> (Vec<String>, Vec<String>) {
    if negatives.len() < 4 {
        return (Vec::new(), negatives.to_vec());
    }
    let holdout_n = auto_negative_holdout_n(negatives.len());
    let split = negatives.len() - holdout_n;
    (negatives[..split].to_vec(), negatives[split..].to_vec())
}

/// 语义/来源分组留出（方案 §5.2「先按来源和语义组去重，再切分」）：
/// 按整组切分，同一 group 的样本不得同时出现在训练与留出；单个超过目标规模 n 的巨大历史组
/// 不进入留出（保留在训练集），避免一个模板组占满评估集；无可用组时回退按行尾部切分。
fn sample_group(row: &SampleRow) -> Option<&str> {
    row.group
        .as_deref()
        .map(str::trim)
        .filter(|group| !group.is_empty())
}

fn group_aware_holdout(merged: &[SampleRow], n: usize) -> (Vec<SampleRow>, Vec<SampleRow>) {
    let len = merged.len();
    if n == 0 || n >= len {
        let split = len.saturating_sub(n);
        return (merged[..split].to_vec(), merged[split..].to_vec());
    }
    let mut group_sizes: HashMap<&str, usize> = HashMap::new();
    for row in merged {
        if let Some(group) = sample_group(row) {
            *group_sizes.entry(group).or_insert(0) += 1;
        }
    }
    let mut selected_groups: HashSet<&str> = HashSet::new();
    let mut selected_ungrouped: HashSet<usize> = HashSet::new();
    let mut selected_rows = 0usize;
    for (index, row) in merged.iter().enumerate().rev() {
        if selected_rows >= n {
            break;
        }
        match sample_group(row) {
            Some(group) => {
                if selected_groups.contains(group) {
                    continue;
                }
                // 超过目标规模的大组不放进留出，避免单组挤占评估集。
                if group_sizes.get(group).copied().unwrap_or(0) > n {
                    continue;
                }
                selected_groups.insert(group);
                selected_rows += group_sizes.get(group).copied().unwrap_or(1);
            }
            None => {
                selected_ungrouped.insert(index);
                selected_rows += 1;
            }
        }
    }
    if selected_rows == 0 {
        let split = len - n;
        return (merged[..split].to_vec(), merged[split..].to_vec());
    }
    let mut train = Vec::with_capacity(len);
    let mut holdout = Vec::with_capacity(selected_rows);
    for (index, row) in merged.iter().enumerate() {
        let in_holdout = match sample_group(row) {
            Some(group) => selected_groups.contains(group),
            None => selected_ungrouped.contains(&index),
        };
        if in_holdout {
            holdout.push(row.clone());
        } else {
            train.push(row.clone());
        }
    }
    (train, holdout)
}

/// 方案 §5.2 应用隔离：选择带 app_id 样本中样本最多的应用作为留出应用（至少 min_rows 行，
/// 且排除后训练集仍保留至少 min_train 行；同数按应用名排序稳定）。
fn select_app_isolation_split(
    merged: &[SampleRow],
    min_rows: usize,
    min_train: usize,
) -> Option<(String, Vec<SampleRow>, Vec<SampleRow>)> {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for row in merged {
        if let Some(app) = row
            .extra
            .get("app_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|app| !app.is_empty())
        {
            *counts.entry(app).or_insert(0) += 1;
        }
    }
    let (app, count) = counts
        .into_iter()
        .filter(|(_, count)| *count >= min_rows)
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(a.0)))?;
    if merged.len() - count < min_train {
        return None;
    }
    let mut train = Vec::new();
    let mut eval = Vec::new();
    for row in merged {
        let row_app = row
            .extra
            .get("app_id")
            .and_then(Value::as_str)
            .map(str::trim);
        if row_app == Some(app) {
            eval.push(row.clone());
        } else {
            train.push(row.clone());
        }
    }
    Some((app.to_string(), train, eval))
}

/// 清理旧的留一应用隔离探针候选目录，仅保留名称序最近 keep 个（避免后台探针累积占盘）。
fn prune_old_appiso_candidates(candidates_root: &Path, keep: usize) {
    let Ok(entries) = fs::read_dir(candidates_root) else {
        return;
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.contains("-appiso"))
        })
        .collect();
    dirs.sort();
    let remove_count = dirs.len().saturating_sub(keep);
    for path in dirs.into_iter().take(remove_count) {
        if let Err(error) = fs::remove_dir_all(&path) {
            println!(
                "auto app isolation prune failed: {} ({error})",
                path.display()
            );
        }
    }
}

fn dedup_rows(rows: &[SampleRow]) -> Vec<SampleRow> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for row in rows {
        let key = row.text.trim().to_lowercase();
        if !key.is_empty() && seen.insert(key) {
            out.push(row.clone());
        }
    }
    out
}

fn write_jsonl(path: &Path, rows: &[SampleRow]) -> R<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut content = String::new();
    for row in rows {
        content.push_str(&serde_json::to_string(row)?);
        content.push('\n');
    }
    fs::write(path, content)?;
    Ok(())
}

fn state_i64(state: &Value, key: &str) -> i64 {
    state.get(key).and_then(|v| v.as_i64()).unwrap_or(0)
}

const REMOTE_PROMPT: &str = "你是 Ai00-X 电脑操作（Computer Use）JEV 路由头的教学数据生成器。\n请生成 {count} 条中文用户口语指令样本，必须覆盖多种桌面软件类别、不要只写聊天软件：\n浏览器、文件资源管理器、Word/WPS/Excel/PPT/PDF 等办公文档、邮件、日历、\n音乐/视频播放器、看图工具、终端/IDE、系统设置与窗口控制；\n聊天软件（QQ/微信/钉钉/飞书等）只占少量比例。\n覆盖以下意图，类型尽量均衡，句式多样（8~30字，可含语音转写口吻）：\n- cua_read：查看桌面应用窗口里的内容（网页、文件、表格、文档、邮件、当前窗口等）\n- cua_write：在桌面应用里发送/回复、输入或填写文字、修改表单或单元格内容\n- cua_control：切换/打开/调整桌面窗口、应用操作或系统控制（切窗口、开应用、调音量、排序/复制文件）\n- qa：询问软件用法、概念、常识（例如“Chrome怎么清除缓存”“Excel怎么冻结第一行”）\n- search：需要联网检索的公开信息（例如“查一下Chrome最新版本公告”）\n- delegate：需要生成文档/交付物的任务（例如“写一份项目周报”）\n每条样本给字段：\n  \"text\": 指令文本；\n  \"intent\": cua_read / cua_write / cua_control / qa / search / delegate；\n  \"args\": 若为 cua_*，判断是否缺少关键信息（缺文件名/应用名/收件人/具体目标为 missing，否则 complete）；非 cua 填 null。\n只输出 JSON 数组，不要解释。示例：[{{\"text\":\"在文件资源管理器里看看下载文件夹有什么\",\"intent\":\"cua_read\",\"args\":\"complete\"}}]\n已用过的种子句式（避免重复）：{seeds}\n";

struct HttpResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn decode_chunked(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = data.windows(2).position(|w| w == b"\r\n") {
        let line = String::from_utf8_lossy(&data[..pos]);
        let size_hex = line.split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        data = &data[pos + 2..];
        if size == 0 {
            break;
        }
        if data.len() < size {
            out.extend_from_slice(data);
            break;
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size..];
        if data.starts_with(b"\r\n") {
            data = &data[2..];
        }
    }
    out
}

fn http_request(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
    timeout_secs: u64,
) -> R<HttpResponse> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// gateway URLs supported: {url}"))?;
    let (host_port, path) = match rest.find('/') {
        Some(pos) => (&rest[..pos], &rest[pos..]),
        None => (rest, "/"),
    };
    let host_port = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    let mut stream = std::net::TcpStream::connect(&host_port)?;
    let timeout = std::time::Duration::from_secs(timeout_secs);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    use std::io::{Read, Write};
    let mut request =
        format!("{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n");
    for (k, v) in headers {
        request.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(body) = body {
        request.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    request.push_str("\r\n");
    stream.write_all(request.as_bytes())?;
    if let Some(body) = body {
        stream.write_all(body)?;
    }
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let Some(header_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("invalid HTTP response (no header end)".into());
    };
    let header_text = String::from_utf8_lossy(&raw[..header_end]);
    let mut lines = header_text.lines();
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut resp_headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            resp_headers.insert(k.trim().to_lowercase(), v.trim().to_string());
        }
    }
    let mut body_bytes = raw[header_end + 4..].to_vec();
    if resp_headers
        .get("transfer-encoding")
        .map(|v| v.to_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        body_bytes = decode_chunked(&body_bytes);
    }
    Ok(HttpResponse {
        status,
        headers: resp_headers,
        body: body_bytes,
    })
}

fn gateway_token(client: &Path) -> String {
    if let Ok(token) = std::env::var("AI00_S_INTERNAL_TOKEN") {
        let token = token.trim().to_string();
        if !token.is_empty() {
            return token;
        }
    }
    let path = client.join("src/crates/core/src/infrastructure/ai/client_factory.rs");
    if let Ok(text) = fs::read_to_string(path) {
        if let Some(pos) = text.find("DEFAULT_AI00_S_INTERNAL_TOKEN") {
            let rest = &text[pos..];
            if let Some(start_q) = rest.find('"') {
                let after = &rest[start_q + 1..];
                if let Some(end_q) = after.find('"') {
                    return after[..end_q].to_string();
                }
            }
        }
    }
    String::new()
}

fn gateway_model_candidates(base: &str, key: &str, explicit: Option<&str>) -> Vec<String> {
    if let Some(model) = explicit {
        if !model.trim().is_empty() {
            return vec![model.trim().to_string()];
        }
    }
    let mut candidates = Vec::new();
    if let Ok(resp) = http_request(
        "GET",
        &format!("{base}/models"),
        &[("X-Ai00-Internal-Token".into(), key.to_string())],
        None,
        15,
    ) {
        if let Ok(body) = serde_json::from_slice::<Value>(&resp.body) {
            if let Some(items) = body.get("data").and_then(|v| v.as_array()) {
                let ids: Vec<String> = items
                    .iter()
                    .filter_map(|item| {
                        item.get("id")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                    })
                    .collect();
                for preferred in ["ai00s:qwen4-35b-a3b"] {
                    if ids.iter().any(|id| id == preferred) {
                        candidates.push(preferred.to_string());
                    }
                }
                for id in &ids {
                    if id.starts_with("ai00s:") && !candidates.contains(id) {
                        candidates.push(id.clone());
                    }
                }
                if ids.iter().any(|id| id == "ai00-api") && !candidates.contains(&"ai00-api".into())
                {
                    candidates.push("ai00-api".into());
                }
            }
        }
    }
    if candidates.is_empty() {
        candidates = vec!["ai00s:qwen4-35b-a3b".into(), "ai00-api".into()];
    }
    candidates.truncate(3);
    candidates
}

fn read_chat_content(resp: &HttpResponse) -> R<String> {
    let raw = String::from_utf8_lossy(&resp.body).to_string();
    let content_type = resp
        .headers
        .get("content-type")
        .cloned()
        .unwrap_or_default()
        .to_lowercase();
    let stripped = raw.trim_start();
    if !content_type.contains("text/event-stream") && stripped.starts_with('{') {
        let body: Value = serde_json::from_str(&raw)?;
        if let Some(content) = body["choices"][0]["message"]["content"].as_str() {
            return Ok(content.to_string());
        }
        return Ok(String::new());
    }
    let mut parts: Vec<String> = Vec::new();
    for line in raw.lines() {
        let line = line.trim();
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        if let Some(text) = chunk.get("text").and_then(|v| v.as_str()) {
            parts.push(text.to_string());
        } else if let Some(text) = chunk.get("content").and_then(|v| v.as_str()) {
            parts.push(text.to_string());
        } else if let Some(choices) = chunk.get("choices").and_then(|v| v.as_array()) {
            if let Some(choice) = choices.first() {
                let delta = choice.get("delta");
                let message = choice.get("message");
                if let Some(piece) = delta
                    .and_then(|d| d.get("content"))
                    .and_then(|v| v.as_str())
                    .or_else(|| {
                        message
                            .and_then(|m| m.get("content"))
                            .and_then(|v| v.as_str())
                    })
                {
                    parts.push(piece.to_string());
                }
            }
        }
    }
    Ok(parts.join(""))
}

fn remote_examples(count: usize, seeds: &[String], client: &Path) -> Vec<SampleRow> {
    if count == 0 {
        return Vec::new();
    }
    let env_base = std::env::var("AI00_EVOLVE_BASE_URL")
        .unwrap_or_default()
        .trim_end_matches('/')
        .to_string();
    let env_key = std::env::var("AI00_EVOLVE_API_KEY").unwrap_or_default();
    let env_model = std::env::var("AI00_EVOLVE_MODEL").unwrap_or_default();
    let (base, key, model, source) = if !env_base.is_empty()
        || !env_key.is_empty()
        || !env_model.is_empty()
    {
        if env_base.is_empty() || env_key.is_empty() || env_model.is_empty() {
            println!("remote-generate skipped: AI00_EVOLVE_BASE_URL/API_KEY/MODEL incomplete");
            return Vec::new();
        }
        (env_base, env_key, env_model, "env")
    } else if std::env::var("AI00_EVOLVE_GATEWAY")
        .unwrap_or_else(|_| "1".into())
        .trim()
        != "0"
    {
        let token = gateway_token(client);
        if token.is_empty() {
            println!("remote-generate skipped: no gateway token (set AI00_EVOLVE_BASE_URL/API_KEY/MODEL)");
            return Vec::new();
        }
        let base = std::env::var("AI00_EVOLVE_GATEWAY_BASE")
            .unwrap_or_else(|_| "http://127.0.0.1:2100/ai00-internal/llm/v1".into())
            .trim_end_matches('/')
            .to_string();
        let model =
            std::env::var("AI00_EVOLVE_GATEWAY_MODEL").unwrap_or_else(|_| "ai00-api".into());
        (base, token, model, "local-gateway")
    } else {
        println!("remote-generate skipped: gateway disabled and AI00_EVOLVE_* not set");
        return Vec::new();
    };
    let prompt = REMOTE_PROMPT
        .replace("{count}", &count.to_string())
        .replace(
            "{seeds}",
            &seeds
                .iter()
                .take(20)
                .cloned()
                .collect::<Vec<_>>()
                .join("；"),
        );
    let models = if source == "local-gateway" {
        let explicit = std::env::var("AI00_EVOLVE_GATEWAY_MODEL").ok();
        gateway_model_candidates(&base, &key, explicit.as_deref())
    } else {
        vec![model.clone()]
    };
    let mut items: Option<Vec<Value>> = None;
    let mut used_model = models.first().cloned().unwrap_or_default();
    for candidate in &models {
        let payload = json!({
            "model": candidate,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.8,
            "stream": false,
            "max_tokens": ((count * 140).max(1600)) as u64,
        });
        let body = serde_json::to_vec(&payload).unwrap_or_default();
        let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
        if source == "local-gateway" {
            headers.push(("X-Ai00-Internal-Token".into(), key.clone()));
        } else {
            headers.push(("Authorization".into(), format!("Bearer {key}")));
        }
        let resp = match http_request(
            "POST",
            &format!("{base}/chat/completions"),
            &headers,
            Some(&body),
            180,
        ) {
            Ok(resp) => resp,
            Err(error) => {
                println!("remote-generate unavailable ({source}, {candidate}): {error}");
                continue;
            }
        };
        if resp.status >= 400 {
            println!(
                "remote-generate unavailable ({source}, {candidate}): HTTP {}",
                resp.status
            );
            continue;
        }
        let Ok(content) = read_chat_content(&resp) else {
            println!("remote-generate unreadable response ({source}, {candidate})");
            continue;
        };
        let Some(start) = content.find('[') else {
            println!("remote-generate empty/non-JSON response ({source}, {candidate}); trying next model");
            continue;
        };
        let Some(end) = content.rfind(']') else {
            println!("remote-generate empty/non-JSON response ({source}, {candidate}); trying next model");
            continue;
        };
        if end <= start {
            continue;
        }
        match serde_json::from_str::<Value>(&content[start..=end]) {
            Ok(Value::Array(array)) => {
                items = Some(array);
                used_model = candidate.clone();
                break;
            }
            Ok(_) => {
                println!("remote-generate JSON root is not an array ({source}, {candidate}); trying next model");
            }
            Err(error) => {
                println!("remote-generate invalid JSON ({source}, {candidate}): {error}; trying next model");
            }
        }
    }
    let Some(items) = items else {
        println!("remote-generate got 0 rows; continue without remote samples");
        return Vec::new();
    };
    let mut rows = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let text = item
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let intent = item
            .get("intent")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty()
            || ![
                "cua_read",
                "cua_write",
                "cua_control",
                "qa",
                "search",
                "delegate",
            ]
            .contains(&intent.as_str())
        {
            continue;
        }
        let (action, route) = match intent.as_str() {
            "cua_read" => (Some("read".to_string()), "cua"),
            "cua_write" => (Some("write".to_string()), "cua"),
            "cua_control" => (Some("control".to_string()), "cua"),
            _ => (None, "other"),
        };
        let args = item
            .get("args")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let args = if action.is_some() && matches!(args.as_deref(), Some("complete" | "missing")) {
            args
        } else {
            None
        };
        rows.push(SampleRow {
            text,
            route: Some(route.to_string()),
            action,
            args,
            split: Some("train".into()),
            group: Some(format!("remote-gen-{}", index / 4)),
            source: Some("remote".into()),
            extra: BTreeMap::new(),
        });
    }
    println!(
        "remote-generate got {} rows via {source} model={used_model}",
        rows.len()
    );
    rows
}

struct EvolveLock {
    path: PathBuf,
}

impl Drop for EvolveLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// 防止产品内监督器与计划任务并发训练：同一时刻只允许一个自动进化进程。
fn acquire_evolve_lock(evo_dir: &Path) -> R<Option<EvolveLock>> {
    let path = evo_dir.join(".evolve.lock");
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
    {
        Ok(_) => Ok(Some(EvolveLock { path })),
        Err(_) => {
            let stale = fs::metadata(&path)
                .ok()
                .and_then(|meta| meta.modified().ok())
                .and_then(|time| time.elapsed().ok())
                .map(|age| age.as_secs() > 1800)
                .unwrap_or(false);
            if stale {
                let _ = fs::remove_file(&path);
                if fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .is_ok()
                {
                    return Ok(Some(EvolveLock { path }));
                }
            }
            Ok(None)
        }
    }
}

fn auto_evolve(args: &Args) -> R<()> {
    let client = find_client_root();
    let models_root = args
        .models
        .clone()
        .unwrap_or_else(|| default_models_root(&client));
    let evo_dir = models_root.join("jev/candidates/cua-evolve");
    fs::create_dir_all(&evo_dir)?;
    let Some(_evolve_lock) = acquire_evolve_lock(&evo_dir)? else {
        println!("auto: evolution already running; skip");
        return Ok(());
    };
    let samples_file = evo_dir.join("samples.jsonl");
    let state_file = evo_dir.join("state.json");
    let cache_root = evo_dir.join("feature-cache");
    let candidates_root = models_root.join("jev/candidates");
    let base_dataset = env_path("JEV_EVOLVE_BASE_DATASET")
        .unwrap_or_else(|| client.join("scripts/jev/data/cua-evolve-base.jsonl"));
    let base = load_base(&evo_dir.join("base"), &base_dataset, &client, &cache_root)?;
    println!(
        "base dataset loaded rows={} dim={}",
        base.rows.len(),
        base.dim
    );
    let telemetry = args
        .telemetry
        .clone()
        .or_else(|| {
            std::env::var("AI00_X_CUA_TELEMETRY")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| {
            client.join("target/release/data/data/island_cua/island_cua_telemetry.ndjson")
        });
    let mut fresh_rows = Vec::new();
    if args.episodes.is_some() {
        println!("episodes input ignored in this Rust build (not provided)");
    }
    let revoked = if telemetry.is_file() {
        revoked_task_ids(&telemetry)
    } else {
        HashSet::new()
    };
    if telemetry.is_file() {
        fresh_rows.extend(telemetry_examples(&telemetry));
    } else {
        println!("auto: telemetry not found: {}", telemetry.display());
    }
    let revoked_prefixes: Vec<String> = revoked
        .iter()
        .map(|id| format!("telemetry-{}", id.chars().take(8).collect::<String>()))
        .collect();
    let previous_rows = if samples_file.is_file() {
        read_jsonl_value(&samples_file)?
            .into_iter()
            .filter_map(|v| serde_json::from_value::<SampleRow>(v).ok())
            .filter(|r| !r.text.trim().is_empty())
            .filter(|r| {
                !(r.source.as_deref() == Some("telemetry")
                    && r.group
                        .as_deref()
                        .is_some_and(|group| revoked_prefixes.iter().any(|prefix| group == prefix)))
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut merged: Vec<SampleRow> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for row in previous_rows {
        let key = row.text.trim().to_lowercase();
        if !key.is_empty() && !index.contains_key(&key) {
            index.insert(key.clone(), merged.len());
            merged.push(row);
        }
    }
    for row in fresh_rows {
        let key = row.text.trim().to_lowercase();
        if key.is_empty() {
            continue;
        }
        if let Some(pos) = index.get(&key).copied() {
            merged[pos] = row;
        } else {
            index.insert(key, merged.len());
            merged.push(row);
        }
    }
    let now = Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false);
    let mut state: Value = if state_file.is_file() {
        serde_json::from_str(&fs::read_to_string(&state_file)?)?
    } else {
        json!({})
    };
    let revoked_hash = if revoked.is_empty() {
        String::new()
    } else {
        let mut ids: Vec<&str> = revoked.iter().map(String::as_str).collect();
        ids.sort_unstable();
        sha256_str(&ids.join("\n"))
    };
    let revocation_changed = !revoked_hash.is_empty()
        && state
            .get("applied_revocation_sha256")
            .and_then(Value::as_str)
            != Some(revoked_hash.as_str());
    let trained_count = state_i64(&state, "trained_sample_count")
        .max(0)
        .min(merged.len() as i64) as usize;
    let new_count = merged.len().saturating_sub(trained_count);
    if !merged.is_empty() {
        write_jsonl(&samples_file, &merged)?;
    }
    {
        let obj = state.as_object_mut().ok_or("state root not object")?;
        obj.insert("last_check".into(), json!(now));
        obj.insert("sample_count".into(), json!(merged.len()));
        obj.insert("last_new".into(), json!(new_count));
        obj.insert("untrained_samples".into(), json!(new_count));
    }
    println!(
        "auto samples total={} trained={} new={} min_new={}",
        merged.len(),
        trained_count,
        new_count,
        args.min_new
    );
    if new_count < args.min_new && !args.force && !revocation_changed {
        let skipped = format!(
            "new={} < min_new={} (total={}, trained={})",
            new_count,
            args.min_new,
            merged.len(),
            trained_count
        );
        state
            .as_object_mut()
            .unwrap()
            .insert("last_skipped".into(), json!(skipped));
        if let Some(parent) = state_file.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(
            &state_file,
            format!("{}\n", serde_json::to_string_pretty(&state)?),
        )?;
        println!("auto: not enough new verified samples; skip training");
        return Ok(());
    }
    let remote_rows: Vec<SampleRow> = if args.remote_generate > 0 {
        let seeds: Vec<String> = merged.iter().take(20).map(|r| r.text.clone()).collect();
        remote_examples(args.remote_generate, &seeds, &client)
    } else {
        Vec::new()
    };
    let holdout_n = if merged.len() >= 10 {
        Some(auto_positive_holdout_n(merged.len()))
    } else {
        None
    };
    let (holdout_rows, mut train_real): (Vec<SampleRow>, Vec<SampleRow>) = match holdout_n {
        Some(n) => group_aware_holdout(&merged, n),
        None => (Vec::new(), merged.clone()),
    };
    for row in &mut train_real {
        row.split = Some("train".into());
    }
    println!(
        "auto real holdout: total={} train={} holdout={}",
        merged.len(),
        train_real.len(),
        holdout_rows.len()
    );
    let negatives = routing_negatives(&telemetry, 300);
    let (negative_train, negative_eval) = split_real_negatives(&negatives);
    println!(
        "auto real routing negatives: total={} train={} eval={}",
        negatives.len(),
        negative_train.len(),
        negative_eval.len()
    );
    let negative_rows: Vec<SampleRow> = negative_train
        .iter()
        .enumerate()
        .map(|(index, text)| SampleRow {
            text: text.clone(),
            route: Some("other".into()),
            action: None,
            args: None,
            split: Some("train".into()),
            group: Some(format!("real-negative-{}", index / 2)),
            source: Some("real-negative".into()),
            extra: BTreeMap::new(),
        })
        .collect();
    let mut combined_real = train_real.clone();
    combined_real.extend(negative_rows);
    let real_extra_rows = dedup_rows(&combined_real);
    let mut combined_extra = real_extra_rows.clone();
    combined_extra.extend(remote_rows.iter().cloned());
    let extra_rows = dedup_rows(&combined_extra);
    println!("extra rows {}", extra_rows.len());
    let stamp = Utc::now().format("%Y%m%d-%H%M%S").to_string();
    let base_version = args
        .version
        .clone()
        .unwrap_or_else(|| format!("cua-heads-auto-{stamp}"));
    let unique_version = |base: &str| -> String {
        let mut version = base.to_string();
        let mut suffix = 2;
        while candidates_root.join(&version).exists() {
            version = format!("{base}-{suffix}");
            suffix += 1;
        }
        version
    };
    let version_aug = unique_version(&base_version);
    let (dest_aug, report_aug) = train_candidate(
        &base,
        &client,
        &cache_root,
        &candidates_root,
        &version_aug,
        &extra_rows,
    )?;
    let mut candidates = vec![Candidate {
        tag: if remote_rows.is_empty() {
            "real-only".into()
        } else {
            "real+remote".into()
        },
        version: version_aug,
        dest: dest_aug,
        report: report_aug,
        real: None,
    }];
    if !remote_rows.is_empty() {
        let version_real = unique_version(&format!("{base_version}-real"));
        let (dest_real, report_real) = train_candidate(
            &base,
            &client,
            &cache_root,
            &candidates_root,
            &version_real,
            &real_extra_rows,
        )?;
        candidates.push(Candidate {
            tag: "real-only".into(),
            version: version_real,
            dest: dest_real,
            report: report_real,
            real: None,
        });
    }
    let manifest_path = models_root.join("jev/manifest.json");
    let manifest: Value = if manifest_path.is_file() {
        serde_json::from_str(&fs::read_to_string(&manifest_path)?)?
    } else {
        json!({})
    };
    for candidate in &mut candidates {
        let mut temps = HashMap::new();
        for name in CUA_HEADS {
            let temp = candidate.report["heads"][name]["calibration"]["temperature"]
                .as_f64()
                .unwrap_or(1.0);
            temps.insert(name.to_string(), temp);
        }
        candidate.real = if holdout_rows.is_empty() {
            None
        } else {
            evaluate_real_split(
                &candidate.dest,
                &holdout_rows,
                &temps,
                &negative_eval,
                &client,
                &cache_root,
            )?
        };
    }
    let mut production_eval: Option<Value> = None;
    if !holdout_rows.is_empty() && !manifest.is_null() {
        if let Some(old_version) = manifest.get("model_version").and_then(|v| v.as_str()) {
            let old_release = models_root.join("jev/releases").join(old_version);
            let mut old_temps = HashMap::new();
            for name in CUA_HEADS {
                let t = manifest["cua_heads"]["calibration"][name]["temperature"]
                    .as_f64()
                    .unwrap_or(1.0);
                old_temps.insert(name.to_string(), t);
            }
            production_eval = evaluate_real_split(
                &old_release,
                &holdout_rows,
                &old_temps,
                &negative_eval,
                &client,
                &cache_root,
            )?;
        }
    }
    for candidate in &candidates {
        println!(
            "auto candidate {} tag={} real={}",
            candidate.version,
            candidate.tag,
            candidate.real.clone().unwrap_or(Value::Null)
        );
    }
    if let Some(eval) = &production_eval {
        println!(
            "auto production baseline {}: {eval}",
            manifest["model_version"].as_str().unwrap_or("")
        );
    }
    let mut installed: Option<String> = None;
    let mut blocked: Option<String> = None;
    let mut ranked = candidates.clone();
    ranked.sort_by(|a, b| {
        let ra = real_rank(a.real.as_ref());
        let rb = real_rank(b.real.as_ref());
        rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut chosen = ranked[0].clone();
    let mut selected_action_gate: Option<Value> = None;
    let baseline_rank = production_eval.as_ref().map(|v| real_rank(Some(v)));
    for candidate in &ranked {
        let mut candidate_action_gate: Option<Value> = None;
        let gates_ok = candidate.report["gates"]
            .as_object()
            .map(|m| m.values().all(|v| v.as_bool().unwrap_or(false)))
            .unwrap_or(false);
        if !gates_ok {
            blocked = Some(format!(
                "{} gates failed: {}",
                candidate.version, candidate.report["gates"]
            ));
            println!("auto skip {}: gates failed", candidate.tag);
            continue;
        }
        if !holdout_rows.is_empty() {
            let Some(real_metrics) = candidate.real.as_ref() else {
                blocked = Some(format!(
                    "{} real holdout evaluation unavailable",
                    candidate.version
                ));
                println!(
                    "auto skip {}: real holdout evaluation unavailable",
                    candidate.tag
                );
                continue;
            };
            if !real_floor_ok(real_metrics) {
                blocked = Some(format!(
                    "{} real holdout floor failed: {real_metrics}",
                    candidate.version
                ));
                println!("auto skip {}: real holdout floor failed", candidate.tag);
                continue;
            }
            // 方案 §5.3：按动作分层检查相对生产的退化——样本足够（每组 ≥30）时阻断晋级，
            // 样本不足仅打印观察项，不把偶然波动当显著退化。
            if let Some(prod_eval) = production_eval.as_ref() {
                let (action_blocking, action_observed) =
                    action_slice_regressions(real_metrics, prod_eval, ACTION_GATE_MIN_SAMPLES);
                // 记录分层门禁观察/阻断明细到状态（诊断页可见），供复盘样本不足时的单动作差异。
                candidate_action_gate = Some(json!({
                    "candidate": &candidate.version,
                    "blocking": &action_blocking,
                    "observed": &action_observed,
                }));
                if !action_observed.is_empty() {
                    println!(
                        "auto observe per-action gaps (n < {ACTION_GATE_MIN_SAMPLES}, non-blocking): {}",
                        action_observed.join("; ")
                    );
                }
                if !action_blocking.is_empty() {
                    blocked = Some(format!(
                        "{} per-action regression vs production: {}",
                        candidate.version,
                        action_blocking.join("; ")
                    ));
                    println!("auto skip {}: per-action regression", candidate.tag);
                    continue;
                }
            }
            if let (Some(baseline), Some(prod_eval)) = (baseline_rank, production_eval.as_ref()) {
                if real_rank(Some(real_metrics)) < baseline {
                    blocked = Some(format!(
                        "{} real holdout rank below production {} baseline",
                        candidate.version,
                        manifest["model_version"].as_str().unwrap_or("")
                    ));
                    println!(
                        "auto skip {}: below production baseline {} real={prod_eval}",
                        candidate.tag,
                        manifest["model_version"].as_str().unwrap_or("")
                    );
                    continue;
                }
            }
            let warnings = if !manifest.is_null() {
                regression_guard(&candidate.report, &manifest)
            } else {
                Vec::new()
            };
            if !warnings.is_empty() {
                println!(
                    "auto synthetic calibration warnings (non-blocking; real holdout decides): {}",
                    warnings.join("; ")
                );
            }
            chosen = candidate.clone();
            selected_action_gate = candidate_action_gate.clone();
            if args.install {
                match install_and_verify(
                    &candidate.dest,
                    &candidate.version,
                    &models_root,
                    true,
                    &client,
                ) {
                    Ok(version) => {
                        installed = Some(version.clone());
                        println!(
                            "auto installed {version} ({}, real-holdout selected) restart required",
                            candidate.tag
                        );
                    }
                    Err(error) => {
                        blocked = Some(error.to_string());
                        println!("auto install blocked: {error}");
                    }
                }
            }
            break;
        }
        chosen = candidate.clone();
        if args.install {
            match install_and_verify(
                &candidate.dest,
                &candidate.version,
                &models_root,
                args.allow_regression,
                &client,
            ) {
                Ok(version) => {
                    installed = Some(version.clone());
                    println!(
                        "auto installed {version} ({}) restart required",
                        candidate.tag
                    );
                }
                Err(error) => {
                    blocked = Some(error.to_string());
                    println!("auto install blocked: {error}");
                }
            }
        }
        break;
    }
    // 方案 §5.2 应用隔离探针：留出样本最多的应用，排除其样本后重训一个探针候选并在留出应用上评估，
    // 与生产版本同批对比（只写入 last_app_isolation，不参与安装/晋级）。
    let mut app_isolation: Option<Value> = None;
    if !manifest.is_null() {
        if let Some((excluded_app, app_train, app_eval)) = select_app_isolation_split(&merged, 4, 8)
        {
            println!(
                "auto app isolation probe: excluded={} train={} eval={}",
                excluded_app,
                app_train.len(),
                app_eval.len()
            );
            let iso_version = unique_version(&format!("{base_version}-appiso"));
            match train_candidate(
                &base,
                &client,
                &cache_root,
                &candidates_root,
                &iso_version,
                &app_train,
            ) {
                Ok((iso_dest, iso_report)) => {
                    let mut iso_temps = HashMap::new();
                    for name in CUA_HEADS {
                        let t = iso_report["heads"][name]["calibration"]["temperature"]
                            .as_f64()
                            .unwrap_or(1.0);
                        iso_temps.insert(name.to_string(), t);
                    }
                    let candidate_eval = evaluate_real_split(
                        &iso_dest,
                        &app_eval,
                        &iso_temps,
                        &negative_eval,
                        &client,
                        &cache_root,
                    )
                    .ok()
                    .flatten();
                    let production_eval_app = manifest
                        .get("model_version")
                        .and_then(|v| v.as_str())
                        .and_then(|old_version| {
                            let old_release = models_root.join("jev/releases").join(old_version);
                            if !old_release.is_dir() {
                                return None;
                            }
                            let mut old_temps = HashMap::new();
                            for name in CUA_HEADS {
                                let t = manifest["cua_heads"]["calibration"][name]["temperature"]
                                    .as_f64()
                                    .unwrap_or(1.0);
                                old_temps.insert(name.to_string(), t);
                            }
                            evaluate_real_split(
                                &old_release,
                                &app_eval,
                                &old_temps,
                                &negative_eval,
                                &client,
                                &cache_root,
                            )
                            .ok()
                            .flatten()
                        });
                    app_isolation = Some(json!({
                        "excluded_app": excluded_app,
                        "train_rows": app_train.len(),
                        "eval_rows": app_eval.len(),
                        "candidate_version": iso_version,
                        "candidate": candidate_eval,
                        "production": production_eval_app,
                    }));
                }
                Err(error) => {
                    println!("auto app isolation probe skipped: {error}");
                }
            }
        }
    }
    prune_old_appiso_candidates(&candidates_root, 3);
    let version = chosen.version.clone();
    let report = chosen.report.clone();
    {
        let obj = state.as_object_mut().ok_or("state root not object")?;
        obj.insert("last_trained".into(), json!(now));
        obj.remove("last_skipped");
        if !revoked_hash.is_empty() {
            obj.insert("applied_revocation_sha256".into(), json!(revoked_hash));
        }
        obj.insert("last_version".into(), json!(version));
        obj.insert("last_gates".into(), report["gates"].clone());
        obj.insert("trained_sample_count".into(), json!(merged.len()));
        obj.insert("untrained_samples".into(), json!(0));
        if !holdout_rows.is_empty() {
            let mut candidates_map = Map::new();
            for candidate in &candidates {
                candidates_map.insert(
                    candidate.version.clone(),
                    json!({
                        "tag": candidate.tag,
                        "gates": candidate.report["gates"],
                        "real": candidate.real.clone().unwrap_or(Value::Null),
                    }),
                );
            }
            let mut eval_obj = json!({
                "holdout_n": holdout_rows.len(),
                "chosen": chosen.tag,
                "chosen_version": version,
                "candidates": candidates_map,
            });
            if let Some(gate) = &selected_action_gate {
                eval_obj["action_gate"] = gate.clone();
            }
            if let Some(prod) = &production_eval {
                eval_obj["production"] = json!({
                    "version": manifest["model_version"],
                    "real": prod,
                });
            }
            obj.insert("last_real_eval".into(), eval_obj);
        }
        if let Some(probe) = &app_isolation {
            obj.insert("last_app_isolation".into(), probe.clone());
        }
        if let Some(installed_version) = &installed {
            obj.insert("installed_version".into(), json!(installed_version));
            obj.insert("installed_at".into(), json!(now));
            // install_and_verify 只在安装后全包冒烟通过才返回 Ok，因此 verified_version 与 installed_version 同步。
            obj.insert("verified_version".into(), json!(installed_version));
            obj.insert("verified_at".into(), json!(now));
            obj.remove("last_install_blocked");
        } else if let Some(reason) = &blocked {
            obj.insert("last_install_blocked".into(), json!(reason));
        }
    }
    if let Some(parent) = state_file.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(
        &state_file,
        format!("{}\n", serde_json::to_string_pretty(&state)?),
    )?;
    if let Some(reason) = &blocked {
        if let Err(error) = append_history(
            &models_root.join("jev"),
            &json!({
                "at": &now,
                "event": "install-blocked",
                "candidate": &version,
                "reason": reason,
            }),
        ) {
            println!("warning: evolve history not recorded: {error}");
        }
    }
    Ok(())
}

/// 产品内（Tauri 命令）调用入口参数：自动进化一轮。
#[derive(Debug, Clone, Default)]
pub struct AutoEvolveRequest {
    pub models_root: Option<PathBuf>,
    pub telemetry: Option<PathBuf>,
    pub install: bool,
    pub min_new: usize,
    pub remote_generate: usize,
    pub force: bool,
}

/// 产品内自动进化入口：由 Ai00-X 运行时调用（阻塞；调用方在 spawn_blocking 中执行）。
pub fn run_auto(request: AutoEvolveRequest) -> Result<(), String> {
    let args = Args {
        auto: true,
        rollback: false,
        verify: false,
        install: request.install,
        min_new: if request.min_new == 0 {
            8
        } else {
            request.min_new
        },
        remote_generate: request.remote_generate,
        force: request.force,
        models: request.models_root,
        version: None,
        allow_regression: false,
        telemetry: request.telemetry,
        episodes: None,
    };
    auto_evolve(&args).map_err(|error| error.to_string())
}

/// CLI 入口（`jev-cua-evolve.exe --auto ...`、`--rollback` 或 `--verify`），供计划任务/命令行使用。
pub fn cli_main() {
    let args = parse_args();
    let models_root = || {
        args.models
            .clone()
            .unwrap_or_else(|| default_models_root(&find_client_root()))
    };
    let result = if args.rollback {
        rollback_previous_manifest(&models_root()).map(|version| {
            println!(
                "rollback complete: active JEV release is {version}; restart client to load it"
            );
        })
    } else if args.verify {
        verify_active_release(&models_root()).map(|summary| {
            println!("{summary}");
        })
    } else if args.auto {
        auto_evolve(&args)
    } else {
        Err(
            "usage: jev-cua-evolve --auto [...] | --rollback [--models DIR] | --verify [--models DIR]"
                .into(),
        )
    };
    if let Err(error) = result {
        eprintln!("jev-cua-evolve failed: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_and_softmax_basics() {
        assert_eq!(round_to(0.12345, 4), 0.1235);
        let probs = softmax(&[1.0, 1.0]);
        assert!((probs[0] - 0.5).abs() < 1e-9);
        assert!((probs[1] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn decode_chunked_parses_chunks() {
        let data = b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n";
        assert_eq!(decode_chunked(data), b"Wikipedia");
    }

    #[test]
    fn fit_linear_separates_two_classes_and_calibrates() {
        let x = vec![2.0f32, 0.0, 1.5, 0.1, -2.0, 0.0, -1.5, -0.1];
        let data = FitData {
            x: &x,
            dim: 2,
            indices: vec![0, 1, 2, 3],
            labels: vec![0, 0, 1, 1],
            groups: vec!["g0".into(), "g0".into(), "g1".into(), "g1".into()],
            train: vec![true; 4],
            cal: vec![true; 4],
        };
        let mut head = fit_linear(&data, &["neg", "pos"]);
        let probs = head_probabilities(&head, &x, &[0, 1, 2, 3], 2, 1.0);
        assert!(probs[0][0] > probs[0][1]);
        assert!(probs[2][1] > probs[2][0]);
        let report = calibrate(&mut head, &data);
        assert_eq!(report.correct, 4);
        assert_eq!(report.n, 4);
        assert_eq!(report.by_label.get("neg"), Some(&[2, 2]));
        assert_eq!(report.by_label.get("pos"), Some(&[2, 2]));
    }

    #[test]
    fn combined_action_prefers_write_and_marks_control() {
        assert_eq!(
            combined_action(&["inspect".into()]).as_deref(),
            Some("read")
        );
        assert_eq!(
            combined_action(&["inspect".into(), "input-text".into()]).as_deref(),
            Some("write")
        );
        assert_eq!(
            combined_action(&["new-tab".into()]).as_deref(),
            Some("control")
        );
        assert_eq!(
            combined_action(&["reload-tab".into()]).as_deref(),
            Some("control")
        );
    }

    #[test]
    fn rollback_restores_newest_verified_previous_manifest() {
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("jev-evolve-{}-{stamp}", std::process::id()));
        let jev = base.join("jev");
        let route = linear_head_bytes(&ROUTE_LABELS);
        let make_release = |version: &str, head: &[u8]| -> Value {
            let dir = jev.join("releases").join(version);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("island-cua-route-head.json"), head).unwrap();
            json!({
                "enabled": true,
                "model_version": version,
                "feature_version": FEATURE_VERSION,
                "model_sha256": MODEL_SHA,
                "vocab_sha256": VOCAB_SHA,
                "locale": "zh",
                "files": {"island-cua-route-head.json": sha256_bytes(head)}
            })
        };
        let old = make_release("jev-zh-01b-r1", &route);
        let active = make_release("jev-zh-01b-r2", &route);
        fs::write(
            jev.join("manifest.json"),
            serde_json::to_vec(&active).unwrap(),
        )
        .unwrap();
        fs::write(
            jev.join("previous-good.json"),
            serde_json::to_vec(&old).unwrap(),
        )
        .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        // 更新但损坏的快照（头形状/标签与桌面端契约不兼容）必须被跳过，而不是恢复到坏版本。
        let bad_head = b"not a linear head".to_vec();
        let dir3 = jev.join("releases/jev-zh-01b-r3");
        fs::create_dir_all(&dir3).unwrap();
        fs::write(dir3.join("island-cua-route-head.json"), &bad_head).unwrap();
        let broken = json!({
            "enabled": true,
            "model_version": "jev-zh-01b-r3",
            "feature_version": FEATURE_VERSION,
            "model_sha256": MODEL_SHA,
            "vocab_sha256": VOCAB_SHA,
            "locale": "zh",
            "files": {"island-cua-route-head.json": sha256_bytes(&bad_head)}
        });
        fs::write(
            jev.join("previous-broken.json"),
            serde_json::to_vec(&broken).unwrap(),
        )
        .unwrap();

        let version = rollback_previous_manifest(&base).unwrap();
        assert_eq!(version, "jev-zh-01b-r1");
        let restored: Value =
            serde_json::from_slice(&fs::read(jev.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(restored["model_version"], "jev-zh-01b-r1");
        assert!(jev.join("evolve-history.ndjson").is_file());
        assert!(!jev.join("candidates/cua-evolve/.evolve.lock").exists());
        // 再回滚一次：当前已是 r1，唯一完好快照就是 r1，必须报错而不是原地弹跳。
        assert!(rollback_previous_manifest(&base).is_err());
        fs::remove_dir_all(&base).unwrap();
    }

    fn linear_head_bytes(labels: &[&str]) -> Vec<u8> {
        let bytes = json!({
            "kind": "linear",
            "mean": vec![0.0f64; HEAD_DIM],
            "scale": vec![1.0f64; HEAD_DIM],
            "weight": vec![vec![0.0f64; HEAD_DIM]; labels.len()],
            "bias": vec![0.0f64; labels.len()],
            "labels": labels,
        });
        serde_json::to_vec(&bytes).unwrap()
    }

    #[test]
    fn head_smoke_rejects_wrong_shape_labels_and_non_finite_values() {
        let good = linear_head_bytes(&ROUTE_LABELS);
        validate_head_bytes("island-cua-route-head.json", &good, &ROUTE_LABELS).unwrap();
        assert!(validate_head_bytes("island-cua-route-head.json", &good, &ACTION_LABELS).is_err());
        let mut wrong_dim: Value = serde_json::from_slice(&good).unwrap();
        wrong_dim["mean"] = json!(vec![0.0f64; HEAD_DIM - 1]);
        let stored = serde_json::to_vec(&wrong_dim).unwrap();
        assert!(validate_head_bytes("island-cua-route-head.json", &stored, &ROUTE_LABELS).is_err());
        let mut zero_scale: Value = serde_json::from_slice(&good).unwrap();
        zero_scale["scale"][0] = json!(0.0);
        let stored = serde_json::to_vec(&zero_scale).unwrap();
        assert!(validate_head_bytes("island-cua-route-head.json", &stored, &ROUTE_LABELS).is_err());
        let mut bad_weight: Value = serde_json::from_slice(&good).unwrap();
        bad_weight["weight"][1][3] = json!("oops");
        let stored = serde_json::to_vec(&bad_weight).unwrap();
        assert!(validate_head_bytes("island-cua-route-head.json", &stored, &ROUTE_LABELS).is_err());
    }

    #[test]
    fn verify_release_checks_manifest_digests_and_head_contract() {
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("jev-verify-{}-{stamp}", std::process::id()));
        let jev = base.join("jev");
        let dir = jev.join("releases/test-r1");
        fs::create_dir_all(&dir).unwrap();
        let route = linear_head_bytes(&ROUTE_LABELS);
        let action = linear_head_bytes(&ACTION_LABELS);
        fs::write(dir.join("island-cua-route-head.json"), &route).unwrap();
        fs::write(dir.join("island-cua-action-head.json"), &action).unwrap();
        let manifest = json!({
            "enabled": true,
            "model_version": "test-r1",
            "feature_version": FEATURE_VERSION,
            "model_sha256": MODEL_SHA,
            "vocab_sha256": VOCAB_SHA,
            "locale": "zh",
            "files": {
                "island-cua-route-head.json": sha256_bytes(&route),
                "island-cua-action-head.json": sha256_bytes(&action),
            }
        });
        fs::write(
            jev.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let summary = verify_active_release(&base).unwrap();
        assert_eq!(summary["ok"], true);
        assert_eq!(summary["version"], "test-r1");
        assert_eq!(summary["files"], 2);
        // 活动头被篡改 → 摘要不符，verify 必须报错。
        fs::write(
            dir.join("island-cua-action-head.json"),
            linear_head_bytes(&ROUTE_LABELS),
        )
        .unwrap();
        assert!(verify_active_release(&base).is_err());
        assert!(verify_release(&base).is_err());
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn auto_holdout_sizes_scale_and_stay_bounded() {
        assert_eq!(auto_positive_holdout_n(9), 0);
        assert_eq!(auto_positive_holdout_n(10), 4);
        assert_eq!(auto_positive_holdout_n(40), 8);
        assert_eq!(auto_positive_holdout_n(100), 20);
        assert_eq!(auto_positive_holdout_n(365), 32);
        assert!(auto_positive_holdout_n(50) <= 25);
        assert_eq!(auto_negative_holdout_n(3), 3);
        assert_eq!(auto_negative_holdout_n(4), 2);
        assert_eq!(auto_negative_holdout_n(100), 20);
        assert_eq!(auto_negative_holdout_n(400), 59);
    }

    #[test]
    fn telemetry_examples_respects_audit_fields_and_keeps_legacy_compat() {
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "jev-telemetry-{}-{stamp}.ndjson",
            std::process::id()
        ));
        let lines = [
            json!({"kind": "routing", "text": "忽略的路由记录"}),
            json!({
                "outcome": "verified",
                "eligibleForTraining": true,
                "goalStatus": "pass",
                "userFeedback": "none",
                "evidenceKind": "teacher-contract-receipt",
                "learning": {
                    "text": "打开计算器并读当前值",
                    "appId": "calc",
                    "verified": true,
                    "commands": ["inspect"],
                    "action": "read"
                }
            }),
            json!({
                "outcome": "verified",
                "eligibleForTraining": false,
                "goalStatus": "fail",
                "userFeedback": "approval-rejected",
                "evidenceKind": "none",
                "learning": {
                    "text": "被拒绝的写任务",
                    "appId": "notepad",
                    "verified": true,
                    "commands": ["clear-document"],
                    "action": "write"
                }
            }),
            json!({
                "outcome": "verified",
                "learning": {
                    "text": "历史旧记录无审计字段",
                    "appId": "chrome",
                    "verified": true,
                    "commands": ["next-tab"],
                    "action": "control"
                }
            }),
            json!({
                "outcome": "verified",
                "eligibleForTraining": true,
                "goalStatus": "unknown",
                "evidenceKind": "unknown",
                "learning": {
                    "text": "证据未知样本",
                    "appId": "chrome",
                    "verified": true,
                    "commands": ["inspect"],
                    "action": "read"
                }
            }),
            json!({
                "outcome": "verified",
                "eligibleForTraining": true,
                "goalStatus": "pass",
                "userFeedback": "none",
                "evidenceKind": "deterministic-skill-receipt",
                "taskId": "task-revoked",
                "ticketId": "task-revoked",
                "learning": {
                    "text": "被撤销样本",
                    "appId": "notepad-type-last",
                    "verified": true,
                    "commands": ["input-text"],
                    "action": "write"
                }
            }),
            json!({"at": "2026-12-20T12:00:00Z", "kind": "correction", "action": "revoke", "taskId": "task-revoked", "reason": "user-correction"}),
        ];
        let body = lines
            .iter()
            .map(|line| line.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(&path, body).unwrap();
        let rows = telemetry_examples(&path);
        let texts: Vec<String> = rows.iter().map(|row| row.text.clone()).collect();
        assert_eq!(texts, vec!["打开计算器并读当前值", "历史旧记录无审计字段"]);
        assert!(rows.iter().all(|row| row.route.as_deref() == Some("cua")));
        // 方案 §5.2：遥测样本保留 app_id 供按应用分层评估。
        assert_eq!(rows[0].extra.get("app_id"), Some(&json!("calc")));
        assert_eq!(rows[1].extra.get("app_id"), Some(&json!("chrome")));
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn select_app_isolation_split_holds_out_top_app_without_leaking_into_train() {
        let make = |text: &str, app: Option<&str>| {
            let mut extra = BTreeMap::new();
            if let Some(app) = app {
                extra.insert("app_id".into(), json!(app));
            }
            SampleRow {
                text: text.into(),
                extra,
                ..Default::default()
            }
        };
        let rows = vec![
            make("c1", Some("chrome")),
            make("c2", Some("chrome")),
            make("c3", Some("chrome")),
            make("c4", Some("chrome")),
            make("n1", Some("notepad")),
            make("n2", Some("notepad")),
            make("n3", Some("notepad")),
            make("u1", None),
        ];
        let (app, train, eval) = select_app_isolation_split(&rows, 4, 4).unwrap();
        assert_eq!(app, "chrome");
        assert_eq!(eval.len(), 4);
        assert_eq!(train.len(), 4);
        assert!(eval
            .iter()
            .all(|row| { row.extra.get("app_id").and_then(Value::as_str) == Some("chrome") }));
        assert!(train
            .iter()
            .all(|row| { row.extra.get("app_id").and_then(Value::as_str) != Some("chrome") }));
        // 留出应用样本不足，或排除后训练集不足时不做隔离探针。
        assert!(select_app_isolation_split(&rows, 5, 4).is_none());
        assert!(select_app_isolation_split(&rows, 4, 5).is_none());
    }

    #[test]
    fn prune_old_appiso_candidates_keeps_latest_and_other_candidates() {
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("jev-prune-{}-{stamp}", std::process::id()));
        for name in [
            "cua-heads-auto-20260101-000000-appiso",
            "cua-heads-auto-20260102-000000-appiso",
            "cua-heads-auto-20260103-000000-appiso",
            "cua-heads-auto-20260103-000000-appiso-2",
            "cua-heads-auto-20260101-000000",
        ] {
            fs::create_dir_all(root.join(name)).unwrap();
        }
        prune_old_appiso_candidates(&root, 2);
        let mut names: Vec<String> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| entry.file_name().into_string().ok())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "cua-heads-auto-20260101-000000",
                "cua-heads-auto-20260103-000000-appiso",
                "cua-heads-auto-20260103-000000-appiso-2",
            ]
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn install_and_verify_installs_valid_release_with_governance_and_rolls_back() {
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("jev-install-{}-{stamp}", std::process::id()));
        let jev = base.join("jev");
        let old_release = jev.join("releases/test-r1");
        fs::create_dir_all(&old_release).unwrap();
        let route = linear_head_bytes(&ROUTE_LABELS);
        let action = linear_head_bytes(&ACTION_LABELS);
        let args = linear_head_bytes(&ARGS_LABELS);
        for (name, bytes) in [
            ("island-cua-route-head.json", &route),
            ("island-cua-action-head.json", &action),
            ("island-cua-args-head.json", &args),
        ] {
            fs::write(old_release.join(name), bytes).unwrap();
        }
        let old_manifest = json!({
            "enabled": true,
            "model_version": "test-r1",
            "feature_version": FEATURE_VERSION,
            "model_sha256": MODEL_SHA,
            "vocab_sha256": VOCAB_SHA,
            "locale": "zh",
            "files": {
                "island-cua-route-head.json": sha256_bytes(&route),
                "island-cua-action-head.json": sha256_bytes(&action),
                "island-cua-args-head.json": sha256_bytes(&args),
            }
        });
        fs::write(
            jev.join("manifest.json"),
            serde_json::to_vec(&old_manifest).unwrap(),
        )
        .unwrap();
        let candidate = base.join("candidate");
        fs::create_dir_all(&candidate).unwrap();
        let mut heads = Map::new();
        for (name, bytes) in [
            ("island-cua-route-head.json", &route),
            ("island-cua-action-head.json", &action),
            ("island-cua-args-head.json", &args),
        ] {
            fs::write(candidate.join(name), bytes).unwrap();
            heads.insert(
                name.to_string(),
                json!({"sha256": sha256_bytes(bytes), "calibration": {}}),
            );
        }
        let report = json!({
            "model_version": "cand-v1",
            "gates": {"action": true, "args": true, "route": true},
            "heads": Value::Object(heads),
            "route_threshold_scan": {},
        });
        fs::write(
            candidate.join("report.json"),
            serde_json::to_vec(&report).unwrap(),
        )
        .unwrap();

        let installed =
            install_and_verify(&candidate, "cand-v1", &base, false, &base.join("client")).unwrap();
        assert_eq!(installed, "test-r2");
        verify_active_release(&base).unwrap();
        let active: Value =
            serde_json::from_slice(&fs::read(jev.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(active["model_version"], "test-r2");
        let history = fs::read_to_string(jev.join("evolve-history.ndjson")).unwrap();
        assert!(history.contains("\"event\":\"installed\""));
        assert!(history.contains("\"event\":\"install-verified\""));
        // 新版本清单保留发布治理字段：训练器版本 + 验证器版本 + 规则/技能/脚本契约摘要。
        let installed_manifest: Value =
            serde_json::from_slice(&fs::read(jev.join("releases/test-r2/manifest.json")).unwrap())
                .unwrap();
        assert_eq!(installed_manifest["evolve"]["trainer"], "jev-evolve");
        assert_eq!(
            installed_manifest["evolve"]["governance"]["validator_version"],
            "cua-audit-v1"
        );
        assert_eq!(
            installed_manifest["evolve"]["governance"]["runtime_contract"]["combined_sha256"]
                .as_str()
                .map(|value| value.len()),
            Some(64)
        );
        // 安装后的上一版本快照通过完整契约校验，可回滚到 test-r1。
        let rolled_back = rollback_previous_manifest(&base).unwrap();
        assert_eq!(rolled_back, "test-r1");
        let active: Value =
            serde_json::from_slice(&fs::read(jev.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(active["model_version"], "test-r1");
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn group_aware_holdout_keeps_groups_intact_and_skips_huge_groups() {
        let make = |text: &str, group: Option<&str>| SampleRow {
            text: text.into(),
            group: group.map(str::to_string),
            ..Default::default()
        };
        let rows = vec![
            make("1", Some("core")),
            make("2", Some("core")),
            make("3", Some("a")),
            make("4", Some("a")),
            make("5", Some("b")),
            make("6", Some("huge")),
            make("7", Some("huge")),
            make("8", Some("huge")),
        ];
        let (train, holdout) = group_aware_holdout(&rows, 2);
        // 从末尾按组累计：huge 组(3) 超过 n=2 跳过；选入 b(1)+a(2)，a 组整组进入留出。
        assert_eq!(
            holdout.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
            vec!["3", "4", "5"]
        );
        assert_eq!(
            train.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
            vec!["1", "2", "6", "7", "8"]
        );
        // 无 group 的行按独立行从尾部选择。
        let ungrouped = vec![make("u1", None), make("u2", None), make("u3", None)];
        let (train2, holdout2) = group_aware_holdout(&ungrouped, 2);
        assert_eq!(
            holdout2.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(),
            vec!["u2", "u3"]
        );
        assert_eq!(train2.len(), 1);
        // 全是超大组时回退按行切分，不返回空留出。
        let huge = vec![
            make("h1", Some("g")),
            make("h2", Some("g")),
            make("h3", Some("g")),
        ];
        let (train3, holdout3) = group_aware_holdout(&huge, 1);
        assert_eq!(holdout3.len(), 1);
        assert_eq!(train3.len(), 2);
    }

    #[test]
    fn runtime_contract_binds_rules_skills_scripts_and_verifiers() {
        // 方案 §5.3：版本清单绑定规则、技能、脚本及验证器摘要（含声明式验证器与执行/验收链路）。
        for expected in [
            "src/web-ui/src/tools/island/store/islandDispatchRules.ts",
            "src/web-ui/src/tools/island/store/islandCuaSkills.ts",
            "src/web-ui/src/tools/island/store/islandDeclarativeSkills.ts",
            "src/web-ui/src/tools/island/store/islandCua.ts",
            "packages/cua-driver-proxy/window-cli/engine.cjs",
        ] {
            assert!(
                GOVERNANCE_FILES.contains(&expected),
                "missing governance file {expected}"
            );
        }
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let client =
            std::env::temp_dir().join(format!("jev-contract-{}-{stamp}", std::process::id()));
        let rule_path = client.join(GOVERNANCE_FILES[0]);
        fs::create_dir_all(rule_path.parent().unwrap()).unwrap();
        fs::write(&rule_path, b"rules-v1").unwrap();
        let contract = runtime_contract(&client);
        assert_eq!(contract["files"].as_object().unwrap().len(), 1);
        assert_eq!(
            contract["files"][GOVERNANCE_FILES[0]]
                .as_str()
                .map(str::len),
            Some(64)
        );
        let first_sha = contract["combined_sha256"].as_str().unwrap().to_string();
        assert_eq!(first_sha.len(), 64);
        // 文件内容变化 → 契约摘要随变化（缺失文件不虚构摘要）。
        fs::write(&rule_path, b"rules-v2").unwrap();
        let changed = runtime_contract(&client);
        assert_ne!(changed["combined_sha256"].as_str().unwrap(), first_sha);
        fs::remove_dir_all(&client).unwrap();
    }

    #[test]
    fn slice_agg_reports_task_action_and_route_by_slice() {
        let mut agg = SliceAgg::default();
        agg.record(0.95, Some(true), true);
        agg.record(0.50, Some(false), false);
        agg.record(0.70, None, false);
        let value = agg.to_json();
        assert_eq!(value["n"], 3);
        assert_eq!(value["task_acc90"], 0.3333);
        assert_eq!(value["action_n"], 2);
        assert_eq!(value["action_acc"], 0.5);
        assert_eq!(value["route_mean"], 0.7167);
        // 无动作标签的切片 action_acc 为 null（不虚构正确率）。
        let mut unlabeled = SliceAgg::default();
        unlabeled.record(0.8, None, false);
        assert!(unlabeled.to_json()["action_acc"].is_null());
    }

    #[test]
    fn action_slice_regressions_block_only_with_enough_samples() {
        let candidate = json!({
            "by_action": {
                "read": {"n": 40, "task_acc90": 0.80},
                "write": {"n": 10, "task_acc90": 0.70},
                "control": {"n": 35, "task_acc90": 0.90},
            }
        });
        let production = json!({
            "by_action": {
                "read": {"n": 40, "task_acc90": 0.90},
                "write": {"n": 10, "task_acc90": 0.90},
                "control": {"n": 35, "task_acc90": 0.90},
            }
        });
        let (blocking, observed) = action_slice_regressions(&candidate, &production, 30);
        // read 样本足够且退化 → 阻断；write 样本不足 → 仅观察；control 持平 → 不报。
        assert_eq!(blocking.len(), 1);
        assert!(blocking[0].contains("action read"));
        assert_eq!(observed.len(), 1);
        assert!(observed[0].contains("action write"));
        // 候选全面不劣于生产：不产生任何项。
        let (blocking2, observed2) = action_slice_regressions(&production, &production, 30);
        assert!(blocking2.is_empty());
        assert!(observed2.is_empty());
        // 缺少 by_action（旧记录/无标签）：不虚构，返回空。
        let (blocking3, observed3) = action_slice_regressions(&json!({}), &production, 30);
        assert!(blocking3.is_empty());
        assert!(observed3.is_empty());
    }
}
