//! Versioned island heads. Keep the unversioned installation available for rollback.
//! The bytes parsed here are the same bytes whose SHA-256 we verify.

use super::{chinese_locale, parse_head, Head, ROUTE_LABELS, WORKBENCH_LABELS};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

pub(super) const FEATURE: &str = "spec-base-seedq";
const G1N: &str = "d6f7507f3ab62f8ca66de55e27d37455b7ea739141cc73810ef38b2ac9d5e483";
const VOCAB: &str = "d0240333485ed4e21265d76a1b053dd3837f56c6f86f3a11202c7452803a6ed0";
const SEMANTIC: [&str; 10] = [
    "qa", "search", "desktop", "navigate", "delegate", "projects", "tasks", "followup", "clarify",
    "cancel",
];
const CONTINUATION: [&str; 2] = ["new", "followup"];
const COMPLETENESS: [&str; 2] = ["complete", "missing"];
const LOOKUP: [&str; 2] = ["local", "search"];
const CUA_ROUTE: [&str; 2] = ["other", "cua"];
const CUA_ACTION: [&str; 3] = ["read", "write", "control"];
const CUA_ARGS: [&str; 2] = ["complete", "missing"];

#[derive(Deserialize)]
struct Manifest {
    model_version: String,
    feature_version: String,
    model_sha256: String,
    vocab_sha256: String,
    locale: String,
    enabled: bool,
    files: BTreeMap<String, String>,
    #[serde(default)]
    evolve: Option<ManifestEvolve>,
}

#[derive(Deserialize, Default)]
struct ManifestEvolve {
    #[serde(default)]
    governance: Option<ManifestGovernance>,
}

#[derive(Deserialize, Default)]
struct ManifestGovernance {
    #[serde(default)]
    validator_version: Option<String>,
    #[serde(default)]
    runtime_contract: Option<ManifestRuntimeContract>,
}

#[derive(Deserialize, Default)]
struct ManifestRuntimeContract {
    #[serde(default)]
    combined_sha256: Option<String>,
    #[serde(default)]
    files: BTreeMap<String, String>,
}

#[derive(Default)]
pub(super) struct Release {
    pub path: Option<PathBuf>,
    pub version: Option<String>,
    pub route: Option<Head>,
    pub workbench: Option<Head>,
    pub expects_workbench: bool,
    pub semantic: Option<Head>,
    pub fallback_semantic: Option<Head>,
    pub continuation: Option<Head>,
    pub completeness: Option<Head>,
    pub lookup: Option<Head>,
    pub cua_route: Option<Head>,
    pub cua_action: Option<Head>,
    pub cua_args: Option<Head>,
    pub governance_validator: Option<String>,
    pub governance_combined_sha256: Option<String>,
    pub governance_files: usize,
    pub errors: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Installed,
    External,
    Preview,
}

fn load_active() -> Release {
    let enabled = std::env::var("AI00_X_JEV_MULTIDIM");
    if enabled.as_deref() == Ok("0") {
        return Release::default();
    }
    let explicit = std::env::var_os("AI00_X_JEV_MANIFEST").map(PathBuf::from);
    let active = crate::runtime::get_models_dir()
        .join("jev")
        .join("manifest.json");
    if explicit.is_none() && !active.is_file() {
        if let Some(mut fallback) = previous_usable_manifest(&active) {
            fallback.errors.insert(
                0,
                "active JEV manifest missing; fell back to previous snapshot".into(),
            );
            return fallback;
        }
        return Release::default();
    }
    let path = explicit.as_deref().unwrap_or(&active);
    let source = if path == active {
        Source::Installed
    } else if enabled.as_deref() == Ok("1") {
        Source::Preview
    } else {
        Source::External
    };
    if source == Source::Installed {
        load_installed_manifest(path)
    } else {
        load_release(path, source)
    }
}

fn log_errors(release: &Release) {
    for error in &release.errors {
        log::warn!("[jev] {error}");
    }
}

/// 活动清单指纹：路径 + 内容 SHA-256；清单缺失时记 missing。
/// 同时覆盖产品内热重载与外部计划任务/CLI 安装或回滚（无需重启进程）。
fn file_fingerprint(path: &Path) -> String {
    match std::fs::read(path) {
        Ok(bytes) => format!("{}|{}", path.display(), hex::encode(Sha256::digest(&bytes))),
        Err(_) => format!("{}|missing", path.display()),
    }
}

fn active_fingerprint() -> String {
    if std::env::var("AI00_X_JEV_MULTIDIM").as_deref() == Ok("0") {
        return "disabled".into();
    }
    let path = std::env::var_os("AI00_X_JEV_MANIFEST")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            crate::runtime::get_models_dir()
                .join("jev")
                .join("manifest.json")
        });
    file_fingerprint(&path)
}

struct CachedRelease {
    fingerprint: String,
    release: Arc<Release>,
}

/// 当前活动版本包的读写缓存：首次访问懒加载，清单指纹变化（自动进化安装/回滚/外部更新）时
/// 自动重新加载，下一次分类立即使用新头而无需重启进程。
struct ReleaseCache {
    slot: RwLock<Option<CachedRelease>>,
}

impl ReleaseCache {
    const fn new() -> Self {
        Self {
            slot: RwLock::new(None),
        }
    }

    fn get_or_init(&self, fingerprint: &str, load: impl FnOnce() -> Release) -> Arc<Release> {
        if let Ok(guard) = self.slot.read() {
            if let Some(entry) = guard.as_ref() {
                if entry.fingerprint == fingerprint {
                    return Arc::clone(&entry.release);
                }
            }
        }
        let mut guard = self.slot.write().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.as_ref() {
            if entry.fingerprint == fingerprint {
                return Arc::clone(&entry.release);
            }
        }
        let release = Arc::new(load());
        *guard = Some(CachedRelease {
            fingerprint: fingerprint.to_owned(),
            release: Arc::clone(&release),
        });
        release
    }

    fn replace(&self, fingerprint: String, release: Release) -> Arc<Release> {
        let release = Arc::new(release);
        let mut guard = self.slot.write().unwrap_or_else(|e| e.into_inner());
        *guard = Some(CachedRelease {
            fingerprint,
            release: Arc::clone(&release),
        });
        release
    }
}

static RELEASE: ReleaseCache = ReleaseCache::new();

pub(super) fn installed() -> Arc<Release> {
    let fingerprint = active_fingerprint();
    RELEASE.get_or_init(&fingerprint, || {
        let release = load_active();
        log_errors(&release);
        release
    })
}

/// 热重载活动版本包：自动进化安装新版本后立即生效（无需重启进程）。
pub(super) fn reload() -> (Option<String>, Vec<String>) {
    let release = load_active();
    log_errors(&release);
    let version = release.version.clone();
    let errors = release.errors.clone();
    RELEASE.replace(active_fingerprint(), release);
    (version, errors)
}

fn load_release(path: &Path, source: Source) -> Release {
    let mut release = Release {
        path: Some(path.to_owned()),
        ..Release::default()
    };
    if let Err(error) = release.load(path, source) {
        release.errors.push(error);
    }
    release
}

fn manifest_explicitly_disabled(path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|value| value.get("enabled").and_then(serde_json::Value::as_bool))
        == Some(false)
}

fn previous_manifests(dir: &Path) -> Vec<PathBuf> {
    let mut items: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("previous-") || !name.ends_with(".json") {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        items.push((modified, entry.path()));
    }
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    items.into_iter().map(|(_, path)| path).collect()
}

/// 回滚候选：按修改时间倒序找到第一份「能通过 SHA-256/契约校验且有可用中文头」的旧清单。
fn previous_usable_manifest(active: &Path) -> Option<Release> {
    let parent = active.parent()?;
    for candidate in previous_manifests(parent) {
        let fallback = load_release(&candidate, Source::Installed);
        if fallback.version.is_some() && fallback.applies(Some("zh-CN")) {
            return Some(fallback);
        }
    }
    None
}

/// 重启回滚：活动清单损坏/不兼容/所有头摘要不符时，自动回退到最近可用旧快照；
/// 显式 `enabled:false` 的清单视为主动停用，不允许被旧快照“复活”。
fn load_installed_manifest(active: &Path) -> Release {
    let mut release = load_release(active, Source::Installed);
    if release.version.is_some() || manifest_explicitly_disabled(active) {
        return release;
    }
    let mut errors = std::mem::take(&mut release.errors);
    if let Some(mut fallback) = previous_usable_manifest(active) {
        let snapshot = fallback
            .path
            .as_deref()
            .map(|path| path.display().to_string())
            .unwrap_or_default();
        errors.push(format!("fell back to previous JEV manifest {snapshot}"));
        errors.append(&mut fallback.errors);
        fallback.errors = errors;
        return fallback;
    }
    release.errors = errors;
    release
}

impl Release {
    fn load(&mut self, path: &Path, source: Source) -> Result<(), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read JEV manifest: {e}"))?;
        let manifest: Manifest =
            serde_json::from_slice(&bytes).map_err(|e| format!("invalid JEV manifest: {e}"))?;
        if !manifest.enabled && source != Source::Preview {
            return Ok(());
        }
        let version = &manifest.model_version;
        if version.is_empty()
            || version.len() > 96
            || !version.as_bytes()[0].is_ascii_alphanumeric()
            || !version
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            || manifest.locale != "zh"
            || manifest.feature_version != FEATURE
            || !manifest.model_sha256.eq_ignore_ascii_case(G1N)
            || !manifest.vocab_sha256.eq_ignore_ascii_case(VOCAB)
            || manifest.files.is_empty()
        {
            return Err("incompatible JEV version, locale or feature contract".into());
        }
        let root = path.parent().ok_or("missing JEV package directory")?;
        let root = if source == Source::Installed {
            root.join("releases").join(version)
        } else {
            root.to_owned()
        };
        // A semantic package owns the delegate decision as well.  If it omits
        // its matching workbench head, fail closed instead of borrowing an
        // unrelated M0 head from the host process.
        self.expects_workbench = manifest.files.contains_key("island-workbench-head.json")
            || manifest.files.contains_key("island-semantic-head.json");
        if let Some(governance) = manifest
            .evolve
            .as_ref()
            .and_then(|evolve| evolve.governance.as_ref())
        {
            self.governance_validator = governance.validator_version.clone();
            if let Some(contract) = governance.runtime_contract.as_ref() {
                self.governance_combined_sha256 = contract.combined_sha256.clone();
                self.governance_files = contract.files.len();
            }
        }
        for (name, expected) in &manifest.files {
            if !head_enabled(name) {
                continue;
            }
            let (slot, labels): (&mut Option<Head>, &[&str]) = match name.as_str() {
                "island-route-head.json" => (&mut self.route, &ROUTE_LABELS),
                "island-workbench-head.json" => (&mut self.workbench, &WORKBENCH_LABELS),
                "island-semantic-head.json" => (&mut self.semantic, &SEMANTIC),
                "island-fallback-semantic-head.json" => (&mut self.fallback_semantic, &SEMANTIC),
                "island-continuation-head.json" => (&mut self.continuation, &CONTINUATION),
                "island-completeness-head.json" => (&mut self.completeness, &COMPLETENESS),
                "island-lookup-head.json" => (&mut self.lookup, &LOOKUP),
                "island-cua-route-head.json" => (&mut self.cua_route, &CUA_ROUTE),
                "island-cua-action-head.json" => (&mut self.cua_action, &CUA_ACTION),
                "island-cua-args-head.json" => (&mut self.cua_args, &CUA_ARGS),
                _ => {
                    self.errors.push(format!("unknown JEV head: {name}"));
                    continue;
                }
            };
            match verified_head(&root.join(name), expected, labels) {
                Ok(head) => {
                    *slot = Some(head);
                    self.version = Some(version.clone());
                }
                Err(error) => self.errors.push(format!("ignored {name}: {error}")),
            }
        }
        Ok(())
    }

    pub fn applies(&self, locale: Option<&str>) -> bool {
        self.version.is_some()
            && if chinese_locale(locale) {
                self.route.is_some()
                    || self.workbench.is_some()
                    || self.semantic.is_some()
                    || self.continuation.is_some()
                    || self.completeness.is_some()
                    || self.lookup.is_some()
                    || self.cua_route.is_some()
                    || self.cua_action.is_some()
                    || self.cua_args.is_some()
            } else {
                locale.is_some_and(|s| !s.trim().is_empty()) && self.fallback_semantic.is_some()
            }
    }

    pub fn semantic_for(&self, locale: Option<&str>) -> Option<&Head> {
        if chinese_locale(locale) {
            self.semantic.as_ref()
        } else if locale.is_some_and(|s| !s.trim().is_empty()) {
            self.fallback_semantic.as_ref()
        } else {
            None
        }
    }
}

fn head_enabled(file: &str) -> bool {
    let key = match file {
        "island-continuation-head.json" => "AI00_X_JEV_CONTINUATION",
        "island-completeness-head.json" => "AI00_X_JEV_COMPLETENESS",
        "island-lookup-head.json" => "AI00_X_JEV_LOOKUP",
        "island-semantic-head.json" | "island-fallback-semantic-head.json" => "AI00_X_JEV_SEMANTIC",
        "island-cua-route-head.json"
        | "island-cua-action-head.json"
        | "island-cua-args-head.json" => "AI00_X_JEV_CUA",
        _ => return true,
    };
    std::env::var(key).as_deref() != Ok("0")
}

fn verified_head(path: &Path, expected: &str, labels: &[&str]) -> Result<Head, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read JEV head: {e}"))?;
    if !hex::encode(Sha256::digest(&bytes)).eq_ignore_ascii_case(expected) {
        return Err("SHA-256 mismatch".into());
    }
    parse_head(&bytes, labels, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jev::{dimension, HIDDEN_DIM};
    use serde_json::json;

    fn manifest() -> serde_json::Value {
        json!({
            "enabled": true,
            "model_version": "test-v1",
            "feature_version": FEATURE,
            "model_sha256": G1N,
            "vocab_sha256": VOCAB,
            "locale": "zh",
            "files": {"island-route-head.json": "bad"}
        })
    }

    fn head(labels: &[&str]) -> Vec<u8> {
        let bytes = json!({
            "kind": "linear",
            "mean": vec![0.0; HIDDEN_DIM],
            "scale": vec![1.0; HIDDEN_DIM],
            "weight": vec![vec![0.0; HIDDEN_DIM]; labels.len()],
            "bias": (0..labels.len()).collect::<Vec<_>>(),
            "labels": labels
        });
        serde_json::to_vec(&bytes).unwrap()
    }

    #[test]
    fn verified_heads_are_usable_even_if_another_head_is_bad() {
        let base = std::env::temp_dir().join(format!("jev-{}", uuid::Uuid::new_v4()));
        let root = base.join("releases/test-v1");
        std::fs::create_dir_all(&root).unwrap();
        let path = base.join("manifest.json");
        let mut data = manifest();
        let route = head(&ROUTE_LABELS);
        let digest = hex::encode(Sha256::digest(&route));
        data["files"]["island-route-head.json"] = json!(digest);
        data["files"]["island-workbench-head.json"] = json!("bad hash");
        data["files"]["../invalid"] = json!(digest);
        std::fs::write(root.join("island-route-head.json"), &route).unwrap();
        std::fs::write(root.join("island-workbench-head.json"), &route).unwrap();
        std::fs::write(&path, data.to_string()).unwrap();
        let mut package = Release::default();
        package.load(&path, Source::Installed).unwrap();
        assert_eq!(package.version.as_deref(), Some("test-v1"));
        assert!(package.applies(Some("zh-CN")));
        assert!(!package.applies(Some("en-US")));
        assert!(!package.applies(Some("ja-JP")));
        assert!(!package.applies(None));
        assert!(package.workbench.is_none());
        assert!(package.expects_workbench);
        assert_eq!(package.errors.len(), 2);
        assert!(package.errors.iter().any(|e| e.contains("SHA-256")));
        assert_eq!(
            dimension(package.route.as_ref(), &vec![0.0; HIDDEN_DIM])
                .unwrap()
                .label,
            "workbench"
        );
        let wrong = root.join("island-workbench-head.json");
        assert!(verified_head(&wrong, &digest, &WORKBENCH_LABELS).is_err());
        std::fs::remove_file(wrong).unwrap();
        assert!(verified_head(
            &root.join("island-workbench-head.json"),
            &digest,
            &WORKBENCH_LABELS
        )
        .is_err());
        std::fs::remove_file(root.join("island-route-head.json")).unwrap();
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
        std::fs::remove_dir(base.join("releases")).unwrap();
        std::fs::remove_dir(base).unwrap();
    }

    #[test]
    fn disabled_incompatible_and_invalid_packages_cannot_supply_heads() {
        let path = std::env::temp_dir().join(format!("jev-{}.json", uuid::Uuid::new_v4()));
        for (field, bad) in [
            ("model_version", "../escape"),
            ("model_version", ""),
            ("locale", "en"),
            ("feature_version", "other"),
            ("model_sha256", VOCAB),
            ("vocab_sha256", G1N),
        ] {
            let mut data = manifest();
            data[field] = json!(bad);
            std::fs::write(&path, data.to_string()).unwrap();
            let mut package = Release::default();
            assert!(package.load(&path, Source::External).is_err());
            assert!(!package.applies(Some("zh")));
        }
        let mut data = manifest();
        data["enabled"] = json!(false);
        std::fs::write(&path, data.to_string()).unwrap();
        let mut package = Release::default();
        package.load(&path, Source::External).unwrap();
        assert!(!package.applies(Some("zh")));
        assert!(package.errors.is_empty());
        package.load(&path, Source::Installed).unwrap();
        assert!(package.errors.is_empty());
        package.load(&path, Source::Preview).unwrap();
        assert!(!package.errors.is_empty());
        std::fs::write(&path, "{").unwrap();
        assert!(package.load(&path, Source::External).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn semantic_package_without_workbench_cannot_borrow_a_legacy_delegate() {
        let root = std::env::temp_dir().join(format!("jev-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("manifest.json");
        let mut data = manifest();
        let semantic = head(&SEMANTIC);
        data["files"] = json!({
            "island-semantic-head.json": hex::encode(Sha256::digest(&semantic)),
        });
        std::fs::write(root.join("island-semantic-head.json"), &semantic).unwrap();
        std::fs::write(&path, data.to_string()).unwrap();
        let mut package = Release::default();
        package.load(&path, Source::External).unwrap();
        assert!(package.applies(Some("zh-CN")));
        assert!(package.expects_workbench);
        assert!(package.workbench.is_none());
        std::fs::remove_file(root.join("island-semantic-head.json")).unwrap();
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn semantic_scores_share_the_same_feature_contract() {
        let semantic = parse_head(&head(&SEMANTIC), &SEMANTIC, false).unwrap();
        let result = dimension(Some(&semantic), &vec![0.0; HIDDEN_DIM]).unwrap();
        assert_eq!(result.label, "cancel");
        assert_eq!(result.probabilities.len(), 10);
        assert!(result.probabilities.contains_key("search"));
        assert!(!result.probabilities.contains_key("vision"));
        assert!(parse_head(&head(&CONTINUATION), &COMPLETENESS, false).is_err());
        let lookup = parse_head(&head(&LOOKUP), &LOOKUP, false).unwrap();
        let confirmation = dimension(Some(&lookup), &vec![0.0; HIDDEN_DIM]).unwrap();
        assert_eq!(confirmation.label, "search");
        assert!(parse_head(&head(&CONTINUATION), &LOOKUP, false).is_err());
    }

    #[test]
    fn locale_switches_cannot_leak_the_chinese_semantic_head() {
        let mut package = Release {
            version: Some("test-v2".into()),
            semantic: Some(parse_head(&head(&SEMANTIC), &SEMANTIC, false).unwrap()),
            ..Release::default()
        };
        assert!(package.semantic_for(Some("zh-Hant")).is_some());
        assert!(package.semantic_for(Some("en")).is_none());
        let mut fallback = parse_head(&head(&SEMANTIC), &SEMANTIC, false).unwrap();
        fallback.bias[9] = -100.0;
        package.fallback_semantic = Some(fallback);
        for (locale, expected) in [
            (Some("zh-CN"), Some("cancel")),
            (Some("en-US"), Some("clarify")),
            (Some("ja"), Some("clarify")),
            (None, None),
            (Some(""), None),
            (Some("zh_TW"), Some("cancel")),
        ] {
            assert_eq!(package.applies(locale), expected.is_some());
            let result = dimension(package.semantic_for(locale), &vec![0.0; HIDDEN_DIM]);
            assert_eq!(result.as_ref().map(|r| r.label.as_str()), expected);
        }
    }

    #[test]
    fn manifest_governance_metadata_is_surfaced() {
        let base = std::env::temp_dir().join(format!("jev-gov-{}", uuid::Uuid::new_v4()));
        let jev = base.join("jev");
        let dir = jev.join("releases/test-gov");
        std::fs::create_dir_all(&dir).unwrap();
        let route = head(&ROUTE_LABELS);
        std::fs::write(dir.join("island-route-head.json"), &route).unwrap();
        let mut data = manifest();
        data["model_version"] = json!("test-gov");
        data["files"] = json!({"island-route-head.json": hex::encode(Sha256::digest(&route))});
        data["evolve"] = json!({
            "governance": {
                "validator_version": "cua-audit-v1",
                "runtime_contract": {
                    "combined_sha256": "deadbeef",
                    "files": {"islandCuaSkills.ts": "abc", "islandCua.ts": "def"}
                }
            }
        });
        let active = jev.join("manifest.json");
        std::fs::write(&active, data.to_string()).unwrap();
        let mut package = Release::default();
        package.load(&active, Source::Installed).unwrap();
        assert_eq!(
            package.governance_validator.as_deref(),
            Some("cua-audit-v1")
        );
        assert_eq!(
            package.governance_combined_sha256.as_deref(),
            Some("deadbeef")
        );
        assert_eq!(package.governance_files, 2);
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn release_cache_loads_once_and_hot_replaces_snapshot() {
        let cache = ReleaseCache::new();
        let mut loads = 0;
        let first = cache.get_or_init("manifest-v1", || {
            loads += 1;
            Release {
                version: Some("test-r1".into()),
                ..Release::default()
            }
        });
        let cached = cache.get_or_init("manifest-v1", || {
            loads += 1;
            Release {
                version: Some("test-r2".into()),
                ..Release::default()
            }
        });
        assert_eq!(loads, 1);
        assert_eq!(first.version.as_deref(), Some("test-r1"));
        assert_eq!(cached.version.as_deref(), Some("test-r1"));
        // 外部安装/回滚改变清单指纹后，下次访问自动重新加载。
        let refreshed = cache.get_or_init("manifest-v2", || {
            loads += 1;
            Release {
                version: Some("test-r2".into()),
                ..Release::default()
            }
        });
        assert_eq!(loads, 2);
        assert_eq!(refreshed.version.as_deref(), Some("test-r2"));
        let replaced = cache.replace(
            "manifest-v3".into(),
            Release {
                version: Some("test-r3".into()),
                ..Release::default()
            },
        );
        assert_eq!(replaced.version.as_deref(), Some("test-r3"));
        let after = cache.get_or_init("manifest-v3", || {
            loads += 1;
            Release::default()
        });
        assert_eq!(loads, 2);
        assert_eq!(after.version.as_deref(), Some("test-r3"));
    }

    #[test]
    fn manifest_fingerprint_changes_with_content_or_missing_state() {
        let path = std::env::temp_dir().join(format!("jev-fp-{}.json", uuid::Uuid::new_v4()));
        let missing = file_fingerprint(&path);
        assert!(missing.ends_with("|missing"));
        std::fs::write(&path, r#"{"model_version":"v1"}"#).unwrap();
        let v1 = file_fingerprint(&path);
        assert!(!v1.ends_with("|missing"));
        assert_ne!(v1, missing);
        // 同长度不同内容也必须触发指纹变化。
        std::fs::write(&path, r#"{"model_version":"v2"}"#).unwrap();
        let v2 = file_fingerprint(&path);
        assert_ne!(v2, v1);
        std::fs::write(&path, r#"{"model_version":"v2"}"#).unwrap();
        assert_eq!(file_fingerprint(&path), v2);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn unusable_active_manifest_falls_back_to_previous_compatible_snapshot() {
        let base = std::env::temp_dir().join(format!("jev-fallback-{}", uuid::Uuid::new_v4()));
        let jev = base.join("jev");
        let route = head(&ROUTE_LABELS);
        for version in ["test-r1", "test-r2"] {
            let dir = jev.join("releases").join(version);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("island-route-head.json"), &route).unwrap();
        }
        let valid_manifest = |version: &str| {
            let mut data = manifest();
            data["model_version"] = json!(version);
            data["files"] = json!({"island-route-head.json": hex::encode(Sha256::digest(&route))});
            data
        };
        let active_path = jev.join("manifest.json");
        // 活动 r2 清单损坏（摘要不符）：应回退到 previous r1 快照。
        let mut broken = valid_manifest("test-r2");
        broken["files"]["island-route-head.json"] = json!("bad hash");
        std::fs::write(&active_path, broken.to_string()).unwrap();
        let old = valid_manifest("test-r1");
        std::fs::write(jev.join("previous-a.json"), old.to_string()).unwrap();
        let release = load_installed_manifest(&active_path);
        assert_eq!(release.version.as_deref(), Some("test-r1"));
        assert!(release
            .path
            .as_deref()
            .is_some_and(|path| path.ends_with("previous-a.json")));
        assert!(release
            .errors
            .iter()
            .any(|error| error.contains("fell back")));
        // 活动清单有效时直接使用，不回退。
        let valid = valid_manifest("test-r2");
        std::fs::write(&active_path, valid.to_string()).unwrap();
        let release = load_installed_manifest(&active_path);
        assert_eq!(release.version.as_deref(), Some("test-r2"));
        assert!(release.errors.is_empty());
        // 显式停用的清单不得被旧快照“复活”。
        let mut disabled = valid_manifest("test-r2");
        disabled["enabled"] = json!(false);
        std::fs::write(&active_path, disabled.to_string()).unwrap();
        let release = load_installed_manifest(&active_path);
        assert!(release.version.is_none());
        // 活动清单缺失时同样可从旧快照恢复。
        std::fs::remove_file(&active_path).unwrap();
        let release = previous_usable_manifest(&active_path).unwrap();
        assert_eq!(release.version.as_deref(), Some("test-r1"));
        std::fs::remove_dir_all(&base).unwrap();
    }
}
