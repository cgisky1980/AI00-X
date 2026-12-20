//! 岛内 Computer Use 遥测落盘（P1.1）。
//!
//! 前端每轮 CUA 结束（或超时）时上报一条结构化 span 记录，宿主按 NDJSON 追加到
//! `<user_data>/island_cua/island_cua_telemetry.ndjson`，供离线复算各阶段中位数。
//!
//! 只落盘耗时与计数，不落盘用户原文、窗口标题或截图路径。

use std::io::Write;
use std::path::PathBuf;

use serde_json::Value;

pub fn telemetry_path() -> PathBuf {
    if let Some(path) = std::env::var_os("AI00_X_ISLAND_CUA_DIR") {
        return PathBuf::from(path).join("island_cua_telemetry.ndjson");
    }
    ai00_x_core::infrastructure::get_path_manager_arc()
        .user_data_dir()
        .join("island_cua")
        .join("island_cua_telemetry.ndjson")
}

fn append_telemetry_record(record: Value) -> Result<(), String> {
    let path = telemetry_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create telemetry dir: {e}"))?;
    }
    let mut line = serde_json::to_string(&record).map_err(|e| format!("serialize record: {e}"))?;
    line.push('\n');
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("open telemetry file: {e}"))?;
    file.write_all(line.as_bytes())
        .map_err(|e| format!("append telemetry: {e}"))?;
    log::debug!("[island-cua] telemetry appended to {}", path.display());
    Ok(())
}

/// 追加一条遥测记录（单行 JSON）。写失败只告警，不阻断前端流程。
#[tauri::command]
pub async fn island_cua_telemetry(record: Value) -> Result<(), String> {
    tokio::task::spawn_blocking(move || append_telemetry_record(record))
        .await
        .map_err(|error| format!("island telemetry task failed: {error}"))?
}

/// 列出近期可入训的 CUA 学习样本（只读、文本截断 120 字），已撤销任务不再返回。
#[tauri::command]
pub async fn island_cua_recent_samples(limit: Option<usize>) -> Result<serde_json::Value, String> {
    tokio::task::spawn_blocking(move || {
        let path = telemetry_path();
        let max = limit.unwrap_or(10).clamp(1, 50);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(serde_json::json!({"samples": [], "revoked": 0}));
        };
        let mut revoked = std::collections::HashSet::new();
        let mut rows: Vec<Value> = Vec::new();
        for line in text.lines() {
            let Ok(record) = serde_json::from_str::<Value>(line.trim()) else {
                continue;
            };
            if record.get("kind").and_then(Value::as_str) == Some("correction")
                && record.get("action").and_then(Value::as_str) == Some("revoke")
            {
                if let Some(id) = record
                    .get("taskId")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                {
                    revoked.insert(id.to_string());
                }
                continue;
            }
            if record.get("eligibleForTraining").and_then(Value::as_bool) != Some(true) {
                continue;
            }
            let Some(learn) = record.get("learning").and_then(Value::as_object) else {
                continue;
            };
            let text = learn
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let task_id = record
                .get("taskId")
                .or_else(|| record.get("ticketId"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .unwrap_or("")
                .to_string();
            if text.is_empty() || task_id.is_empty() || revoked.contains(&task_id) {
                continue;
            }
            let skill = record
                .get("directSkill")
                .and_then(|value| value.get("skillId"))
                .and_then(Value::as_str)
                .or_else(|| {
                    record
                        .get("shadow")
                        .and_then(|value| value.get("skillId"))
                        .and_then(Value::as_str)
                })
                .or_else(|| {
                    record
                        .get("directLesson")
                        .and_then(|value| value.get("command"))
                        .and_then(Value::as_str)
                });
            rows.push(serde_json::json!({
                "taskId": task_id,
                "at": record.get("at").cloned().unwrap_or(Value::Null),
                "text": text.chars().take(120).collect::<String>(),
                "appId": learn.get("appId").and_then(Value::as_str).unwrap_or("unknown"),
                "action": learn.get("action").and_then(Value::as_str).unwrap_or("unknown"),
                "skillId": skill,
                "jevVersion": record.get("jevVersion").and_then(Value::as_str),
            }));
        }
        let mut seen = std::collections::HashSet::new();
        let mut recent = Vec::new();
        for row in rows.into_iter().rev() {
            let id = row
                .get("taskId")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if seen.insert(id) {
                recent.push(row);
                if recent.len() >= max {
                    break;
                }
            }
        }
        recent.reverse();
        Ok(serde_json::json!({"samples": recent, "revoked": revoked.len()}))
    })
    .await
    .map_err(|error| format!("recent samples task failed: {error}"))?
}

/// 用户纠错：按原任务 ID 撤销样本（追加 correction/revoke 遥测，后续自动进化加载样本时排除该任务）。
#[tauri::command]
pub async fn island_cua_revoke_sample(
    task_id: String,
    reason: Option<String>,
) -> Result<serde_json::Value, String> {
    let trimmed = task_id.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err("invalid task id".to_string());
    }
    let at = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let reason = reason
        .unwrap_or_default()
        .trim()
        .chars()
        .take(120)
        .collect::<String>();
    let reason = if reason.is_empty() {
        "user-correction".to_string()
    } else {
        reason
    };
    let record = serde_json::json!({
        "at": at,
        "kind": "correction",
        "action": "revoke",
        "taskId": trimmed,
        "reason": reason,
        "source": "product"
    });
    let task_id_out = trimmed.to_string();
    tokio::task::spawn_blocking(move || append_telemetry_record(record))
        .await
        .map_err(|error| format!("revoke sample task failed: {error}"))??;
    Ok(serde_json::json!({"ok": true, "taskId": task_id_out, "at": at}))
}

/// 产品内自动进化（Rust `jev-evolve` 训练器）：由灵动岛监督器在后台按需触发。
/// 训练/评估/安装在阻塞线程执行；未达 `min_new` 时快速跳过返回 skipped。
#[tauri::command]
pub async fn island_cua_evolve(
    min_new: Option<usize>,
    remote_generate: Option<usize>,
    install: Option<bool>,
    force: Option<bool>,
) -> Result<serde_json::Value, String> {
    let models_root = crate::runtime::get_models_dir();
    let telemetry = telemetry_path();
    let state_path = models_root
        .join("jev")
        .join("candidates")
        .join("cua-evolve")
        .join("state.json");
    let request = jev_evolve::AutoEvolveRequest {
        models_root: Some(models_root),
        telemetry: Some(telemetry),
        install: install.unwrap_or(true),
        min_new: min_new.unwrap_or(8),
        remote_generate: remote_generate.unwrap_or(24),
        force: force.unwrap_or(false),
    };
    tokio::task::spawn_blocking(move || {
        let started = std::time::Instant::now();
        let read_state = || {
            std::fs::read_to_string(&state_path)
                .ok()
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        };
        let before = read_state();
        match jev_evolve::run_auto(request) {
            Ok(()) => {
                let mut result = serde_json::json!({
                    "ok": true,
                    "elapsed_ms": started.elapsed().as_millis() as u64,
                });
                if let Some(state) = read_state() {
                    let str_changed = |key: &str| -> bool {
                        let Some(after_value) = state.get(key).and_then(Value::as_str) else {
                            return false;
                        };
                        before
                            .as_ref()
                            .and_then(|value| value.get(key))
                            .and_then(Value::as_str)
                            != Some(after_value)
                    };
                    let trained_changed = before
                        .as_ref()
                        .and_then(|value| value.get("trained_sample_count"))
                        .and_then(Value::as_u64)
                        != state.get("trained_sample_count").and_then(Value::as_u64);
                    let version_changed = before
                        .as_ref()
                        .and_then(|value| value.get("last_version"))
                        .and_then(Value::as_str)
                        != state.get("last_version").and_then(Value::as_str);
                    let outcome = if str_changed("last_install_blocked") {
                        "blocked"
                    } else if trained_changed || version_changed {
                        "trained"
                    } else {
                        "skipped"
                    };
                    result["outcome"] = Value::String(outcome.to_string());
                    for key in [
                        "installed_version",
                        "last_version",
                        "last_skipped",
                        "last_install_blocked",
                        "last_new",
                        "sample_count",
                        "trained_sample_count",
                    ] {
                        if let Some(value) = state.get(key) {
                            result[key] = value.clone();
                        }
                    }
                    // 自动进化安装并冒烟通过新版本后，热切换当前进程的活动版本包（无需重启即可用新头）。
                    let before_installed = before
                        .as_ref()
                        .and_then(|value| value.get("installed_version"))
                        .and_then(Value::as_str);
                    let after_installed = state.get("installed_version").and_then(Value::as_str);
                    if after_installed.is_some() && before_installed != after_installed {
                        let (active_version, errors) = crate::jev::reload_release();
                        log::info!(
                            "[jev] evolve installed {:?}, active version now {:?}",
                            after_installed,
                            active_version
                        );
                        result["active_version"] =
                            active_version.map(Value::String).unwrap_or(Value::Null);
                        if !errors.is_empty() {
                            result["reload_errors"] = serde_json::json!(errors);
                        }
                    }
                }
                Ok(result)
            }
            Err(error) => Err(format!("jev evolve failed: {error}")),
        }
    })
    .await
    .map_err(|error| format!("jev evolve task failed: {error}"))?
}

/// 产品内回滚：切回上一份摘要/契约校验通过的兼容 JEV 版本包，并立即热重载（无需重启进程）。
#[tauri::command]
pub async fn island_cua_rollback() -> Result<serde_json::Value, String> {
    let models_root = crate::runtime::get_models_dir();
    tokio::task::spawn_blocking(move || {
        let started = std::time::Instant::now();
        let from_version = crate::jev::status().model_version;
        match jev_evolve::rollback_previous(&models_root) {
            Ok(rolled_back_to) => {
                let (active_version, reload_errors) = crate::jev::reload_release();
                log::info!(
                    "[jev] rollback {:?} -> rolled_back_to={rolled_back_to:?} active={active_version:?}",
                    from_version
                );
                Ok(serde_json::json!({
                    "ok": true,
                    "elapsed_ms": started.elapsed().as_millis() as u64,
                    "from_version": from_version,
                    "rolled_back_to": rolled_back_to,
                    "active_version": active_version,
                    "reload_errors": reload_errors,
                }))
            }
            Err(error) => Err(format!("jev rollback failed: {error}")),
        }
    })
    .await
    .map_err(|error| format!("jev rollback task failed: {error}"))?
}

/// 重启后只读冒烟（方案 §5.3）：按活动清单核对版本、文件摘要与全部已知头加载契约，不改动任何文件。
#[tauri::command]
pub async fn island_cua_verify_release() -> Result<serde_json::Value, String> {
    let models_root = crate::runtime::get_models_dir();
    tokio::task::spawn_blocking(move || jev_evolve::verify_release(&models_root))
        .await
        .map_err(|error| format!("jev verify task failed: {error}"))?
}
