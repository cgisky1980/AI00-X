//! 个人叫法持久化。
//!
//! 只保存「短语 → 目标描述」，不保存原始录音。作用域固定为灵动岛；
//! 用户可在岛内查看、撤销或清除。目标程序被卸载时由解析层报告不可用，
//! 不自动删除别名（保留用户意图，等待重新安装或手动撤销）。

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::island_launch::rules::normalize_phrase;
use crate::island_launch::LaunchTarget;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AliasEntry {
    pub phrase: String,
    pub target: LaunchTarget,
    #[serde(default)]
    pub created_at: i64,
    #[serde(default)]
    pub updated_at: i64,
    #[serde(default = "default_scope")]
    pub scope: String,
}

fn default_scope() -> String {
    "island".to_string()
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AliasFile {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default)]
    aliases: Vec<AliasEntry>,
}

fn default_version() -> u32 {
    1
}

fn store_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn store_path() -> PathBuf {
    if let Some(path) = std::env::var_os("AI00_X_ISLAND_ALIAS_PATH") {
        return PathBuf::from(path);
    }
    ai00_x_core::infrastructure::get_path_manager_arc()
        .user_data_dir()
        .join("island_aliases.json")
}

fn read_file() -> AliasFile {
    let path = store_path();
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return AliasFile {
            version: 1,
            aliases: Vec::new(),
        };
    };
    match serde_json::from_str::<AliasFile>(&raw) {
        Ok(mut file) => {
            file.version = 1;
            file
        }
        Err(error) => {
            log::warn!(
                "island_launch: alias file is corrupt at {}: {}",
                path.display(),
                error
            );
            AliasFile {
                version: 1,
                aliases: Vec::new(),
            }
        }
    }
}

fn write_file(file: &AliasFile) -> Result<(), String> {
    let path = store_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create alias dir failed: {error}"))?;
    }
    let payload = serde_json::to_string_pretty(file)
        .map_err(|error| format!("serialize aliases failed: {error}"))?;
    let temp = path.with_extension("json.tmp");
    std::fs::write(&temp, payload).map_err(|error| format!("write alias temp failed: {error}"))?;
    match std::fs::rename(&temp, &path) {
        Ok(()) => Ok(()),
        Err(_) => {
            // Windows 不允许 rename 覆盖已存在文件：退化为先删后改。
            let _ = std::fs::remove_file(&path);
            std::fs::rename(&temp, &path)
                .map_err(|error| format!("replace alias file failed: {error}"))
        }
    }
}

/// 列出全部个人叫法（最近更新的在前）。
pub fn list() -> Result<Vec<AliasEntry>, String> {
    let _guard = store_lock()
        .lock()
        .map_err(|_| "alias store lock poisoned".to_string())?;
    let mut aliases = read_file().aliases;
    aliases.sort_by_key(|entry| std::cmp::Reverse(entry.updated_at));
    Ok(aliases)
}

/// 按原短语查找（规范化后精确匹配）。
pub fn lookup(phrase: &str) -> Result<Option<AliasEntry>, String> {
    let normalized = normalize_phrase(phrase);
    if normalized.is_empty() {
        return Ok(None);
    }
    let _guard = store_lock()
        .lock()
        .map_err(|_| "alias store lock poisoned".to_string())?;
    Ok(read_file()
        .aliases
        .into_iter()
        .find(|entry| normalize_phrase(&entry.phrase) == normalized))
}

/// 新增或覆盖一个叫法。
pub fn upsert(phrase: &str, target: LaunchTarget) -> Result<AliasEntry, String> {
    let display_phrase = phrase.trim().to_string();
    let normalized = normalize_phrase(&display_phrase);
    if normalized.is_empty() {
        return Err("叫法不能为空".to_string());
    }
    if target.label.trim().is_empty() {
        return Err("目标不能为空".to_string());
    }
    let _guard = store_lock()
        .lock()
        .map_err(|_| "alias store lock poisoned".to_string())?;
    let mut file = read_file();
    let now = chrono::Utc::now().timestamp_millis();
    let entry = if let Some(existing) = file
        .aliases
        .iter_mut()
        .find(|entry| normalize_phrase(&entry.phrase) == normalized)
    {
        existing.phrase = display_phrase.clone();
        existing.target = target;
        existing.updated_at = now;
        existing.clone()
    } else {
        let entry = AliasEntry {
            phrase: display_phrase.clone(),
            target,
            created_at: now,
            updated_at: now,
            scope: default_scope(),
        };
        file.aliases.push(entry.clone());
        entry
    };
    write_file(&file)?;
    log::info!(
        "island_launch: alias saved phrase={} target={}",
        display_phrase,
        entry.target.label
    );
    Ok(entry)
}

/// 删除一个叫法；返回是否真的删除了。
pub fn delete(phrase: &str) -> Result<bool, String> {
    let normalized = normalize_phrase(phrase);
    if normalized.is_empty() {
        return Ok(false);
    }
    let _guard = store_lock()
        .lock()
        .map_err(|_| "alias store lock poisoned".to_string())?;
    let mut file = read_file();
    let before = file.aliases.len();
    file.aliases
        .retain(|entry| normalize_phrase(&entry.phrase) != normalized);
    let removed = file.aliases.len() != before;
    if removed {
        write_file(&file)?;
        log::info!("island_launch: alias removed phrase={phrase}");
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_phrases_for_matching() {
        assert_eq!(normalize_phrase(" 工作 浏览器 "), "工作浏览器");
        assert_eq!(normalize_phrase("“工作浏览器”"), "工作浏览器");
        assert_eq!(normalize_phrase("Edge。"), "edge");
    }
}
