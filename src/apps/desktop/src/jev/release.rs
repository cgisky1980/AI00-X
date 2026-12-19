//! Versioned island heads. Keep the unversioned installation available for rollback.
//! The bytes parsed here are the same bytes whose SHA-256 we verify.

use super::{chinese_locale, parse_head, Head, ROUTE_LABELS, WORKBENCH_LABELS};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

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
    pub errors: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Installed,
    External,
    Preview,
}

pub(super) fn installed() -> &'static Release {
    static RELEASE: OnceLock<Release> = OnceLock::new();
    RELEASE.get_or_init(|| {
        let enabled = std::env::var("AI00_X_JEV_MULTIDIM");
        if enabled.as_deref() == Ok("0") {
            return Release::default();
        }
        let explicit = std::env::var_os("AI00_X_JEV_MANIFEST").map(PathBuf::from);
        let active = crate::runtime::get_models_dir()
            .join("jev")
            .join("manifest.json");
        if explicit.is_none() && !active.is_file() {
            return Release::default();
        }
        let path = explicit.as_deref().unwrap_or(&active);
        let mut release = Release {
            path: Some(path.to_owned()),
            ..Release::default()
        };
        let source = if path == active {
            Source::Installed
        } else if enabled.as_deref() == Ok("1") {
            Source::Preview
        } else {
            Source::External
        };
        if let Err(error) = release.load(path, source) {
            release.errors.push(error);
        }
        for error in &release.errors {
            log::warn!("[jev] {error}");
        }
        release
    })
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
}
