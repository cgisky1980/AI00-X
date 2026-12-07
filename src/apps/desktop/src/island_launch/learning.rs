//! 本地学习事件池（不保存原始录音）。
//!
//! 记录四类可改进信号：没找到的叫法、歧义候选、用户明确纠正、启动失败。
//! 相同「类型 + 查询 + 目标」在 24 小时内聚合计数，最多保留 200 条；
//! 供后续别名建议、公共路由分析和待审核池使用。

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LearningEvent {
    /// notFound | ambiguous | correction | launchFailed
    pub kind: String,
    pub query: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default = "default_count")]
    pub count: u32,
    pub at: i64,
}

fn default_count() -> u32 {
    1
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LearningFile {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default)]
    events: Vec<LearningEvent>,
}

fn default_version() -> u32 {
    1
}

fn store_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn store_path() -> PathBuf {
    if let Some(path) = std::env::var_os("AI00_X_ISLAND_LEARNING_PATH") {
        return PathBuf::from(path);
    }
    ai00_x_core::infrastructure::get_path_manager_arc()
        .user_data_dir()
        .join("island_learning_events.json")
}

fn read_file() -> LearningFile {
    let path = store_path();
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return LearningFile {
            version: 1,
            events: Vec::new(),
        };
    };
    match serde_json::from_str::<LearningFile>(&raw) {
        Ok(mut file) => {
            file.version = 1;
            file
        }
        Err(error) => {
            log::warn!(
                "island_launch: learning file is corrupt at {}: {}",
                path.display(),
                error
            );
            LearningFile {
                version: 1,
                events: Vec::new(),
            }
        }
    }
}

fn write_file(file: &LearningFile) -> Result<(), String> {
    let path = store_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create learning dir failed: {error}"))?;
    }
    let payload = serde_json::to_string_pretty(file)
        .map_err(|error| format!("serialize learning events failed: {error}"))?;
    let temp = path.with_extension("json.tmp");
    std::fs::write(&temp, payload)
        .map_err(|error| format!("write learning temp failed: {error}"))?;
    match std::fs::rename(&temp, &path) {
        Ok(()) => Ok(()),
        Err(_) => {
            let _ = std::fs::remove_file(&path);
            std::fs::rename(&temp, &path)
                .map_err(|error| format!("replace learning file failed: {error}"))
        }
    }
}

/// 记录一条学习信号；24 小时内相同 kind+query+target 聚合计数。
pub fn record(
    kind: &str,
    query: &str,
    target: Option<&str>,
    candidates: Vec<String>,
    message: Option<&str>,
) -> Result<(), String> {
    let query = query.trim();
    if query.is_empty() && target.is_none() {
        return Ok(());
    }
    let _guard = store_lock()
        .lock()
        .map_err(|_| "learning store lock poisoned".to_string())?;
    let mut file = read_file();
    let now = chrono::Utc::now().timestamp_millis();
    let day_ago = now - 24 * 60 * 60 * 1000;
    if let Some(existing) = file.events.iter_mut().find(|event| {
        event.kind == kind
            && event.query == query
            && event.target.as_deref() == target
            && event.at >= day_ago
    }) {
        existing.count = existing.count.saturating_add(1);
        existing.at = now;
        if !candidates.is_empty() {
            existing.candidates = candidates;
        }
        if let Some(message) = message {
            existing.message = Some(message.to_string());
        }
    } else {
        file.events.push(LearningEvent {
            kind: kind.to_string(),
            query: query.to_string(),
            target: target.map(str::to_string),
            candidates,
            message: message.map(str::to_string),
            count: 1,
            at: now,
        });
    }
    file.events.sort_by_key(|event| std::cmp::Reverse(event.at));
    file.events.truncate(200);
    write_file(&file)
}

pub fn list() -> Result<Vec<LearningEvent>, String> {
    let _guard = store_lock()
        .lock()
        .map_err(|_| "learning store lock poisoned".to_string())?;
    let mut events = read_file().events;
    events.sort_by_key(|event| std::cmp::Reverse(event.at));
    Ok(events)
}

pub fn clear() -> Result<(), String> {
    let _guard = store_lock()
        .lock()
        .map_err(|_| "learning store lock poisoned".to_string())?;
    write_file(&LearningFile {
        version: 1,
        events: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_same_signal() {
        let path = std::env::temp_dir().join("ai00-island-learning-test.json");
        let _ = std::fs::remove_file(&path);
        std::env::set_var("AI00_X_ISLAND_LEARNING_PATH", &path);
        clear().expect("clear");
        record("notFound", "工作浏览器", None, Vec::new(), None).expect("record");
        record("notFound", "工作浏览器", None, Vec::new(), None).expect("record");
        let events = list().expect("list");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].count, 2);
        clear().expect("clear");
        assert!(list().expect("list").is_empty());
        let _ = std::fs::remove_file(&path);
    }
}
