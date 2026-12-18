//! 灵动岛桌面启动路由 Tauri 命令。

use std::time::Instant;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

use crate::island_cua::{self, CaptureError, WindowBrief, WindowContext};
use crate::island_launch::aliases::{self, AliasEntry};
use crate::island_launch::catalog::{self, Resolution};
use crate::island_launch::launch;
use crate::island_launch::learning::{self, LearningEvent};
use crate::island_launch::rules::{self, ActionDecision};
use crate::island_launch::{
    target_available, IslandRoute, LaunchReceipt, LaunchRequest, LaunchTarget,
};
use crate::usage_stats::storage::UsageStatsStore;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IslandRouteInput {
    pub text: String,
    #[serde(default)]
    pub intent_label: Option<String>,
    #[serde(default)]
    pub intent_confidence: Option<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetAliasRequest {
    pub phrase: String,
    pub target: LaunchTarget,
}

fn usage_store(app: &AppHandle) -> Option<UsageStatsStore> {
    app.try_state::<UsageStatsStore>()
        .map(|state| state.inner().clone())
}

fn new_request_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

fn route_blocking(app: &AppHandle, input: IslandRouteInput) -> Result<IslandRoute, String> {
    let started = Instant::now();
    let app_names = catalog::installed_app_names();
    let decision =
        rules::classify_action_with_apps(&input.text, input.intent_label.as_deref(), &app_names);
    log::debug!(
        "island_launch: route text_len={} jev={:?} confidence={:?} decision={}",
        input.text.chars().count(),
        input.intent_label,
        input.intent_confidence,
        rules::decision_label(&decision)
    );
    let usage = usage_store(app);
    match decision {
        ActionDecision::None => Ok(IslandRoute::None),
        ActionDecision::NoLaunch { reason } => Ok(IslandRoute::NotLaunch {
            reason: reason.as_str().to_string(),
            message: reason.message().to_string(),
        }),
        ActionDecision::Alias {
            phrase,
            target_query,
        } => {
            let request_id = new_request_id();
            match catalog::resolve_alias_target(&target_query, usage.as_ref()) {
                Resolution::One(target) => {
                    let entry = aliases::upsert(&phrase, target.clone())?;
                    let _ = learning::record(
                        "correction",
                        &entry.phrase,
                        Some(&entry.target.label),
                        Vec::new(),
                        None,
                    );
                    let message = format!(
                        "记住了：以后「{}」=「{}」。",
                        entry.phrase, entry.target.label
                    );
                    Ok(IslandRoute::AliasSaved {
                        phrase: entry.phrase,
                        target,
                        message,
                    })
                }
                Resolution::Many(candidates) => {
                    let _ = learning::record(
                        "ambiguous",
                        &target_query,
                        None,
                        candidates
                            .iter()
                            .map(|target| target.label.clone())
                            .collect(),
                        None,
                    );
                    Ok(IslandRoute::Ambiguous {
                        request_id,
                        query: target_query,
                        candidates,
                        latency_ms: started.elapsed().as_millis() as u64,
                    })
                }
                Resolution::None => {
                    let _ = learning::record("notFound", &target_query, None, Vec::new(), None);
                    Ok(IslandRoute::NotFound {
                        request_id,
                        query: target_query.clone(),
                        message: format!("没有找到「{target_query}」，这句话还没有保存。"),
                    })
                }
            }
        }
        ActionDecision::UiTask { launch_query } => {
            let launch =
                launch_query.and_then(|query| match catalog::resolve(&query, usage.as_ref()) {
                    Resolution::One(mut target) => {
                        catalog::enrich_shortcut(&mut target);
                        Some(target)
                    }
                    _ => None,
                });
            let message = match &launch {
                Some(target) => format!(
                    "会先打开「{}」，再把界面操作交给岛内界面代理。",
                    target.label
                ),
                None => "这句需要观察当前界面，已交给岛内界面代理。".to_string(),
            };
            Ok(IslandRoute::UiTask {
                request_id: new_request_id(),
                text: input.text.clone(),
                message,
                launch,
            })
        }
        ActionDecision::UiStop => Ok(IslandRoute::UiStop {
            message: "当前没有正在执行的界面操作；工作台任务没有停。".to_string(),
        }),
        ActionDecision::Launch { query, .. } => {
            let request_id = new_request_id();
            if let Some(entry) = aliases::lookup(&query)? {
                if target_available(&entry.target) {
                    return Ok(IslandRoute::Launch {
                        request_id,
                        target: entry.target.clone(),
                        candidates: Vec::new(),
                        decision: "alias".to_string(),
                        latency_ms: started.elapsed().as_millis() as u64,
                    });
                }
                let _ = learning::record(
                    "notFound",
                    &query,
                    Some(&entry.target.label),
                    Vec::new(),
                    Some("别名目标不可用"),
                );
                return Ok(IslandRoute::NotFound {
                    request_id,
                    query: query.clone(),
                    message: format!(
                        "「{}」记的是「{}」，但程序已不可用。可以重新安装，或在岛内撤销这个叫法。",
                        entry.phrase, entry.target.label
                    ),
                });
            }
            match catalog::resolve(&query, usage.as_ref()) {
                Resolution::One(target) => Ok(IslandRoute::Launch {
                    request_id,
                    target,
                    candidates: Vec::new(),
                    decision: "rule".to_string(),
                    latency_ms: started.elapsed().as_millis() as u64,
                }),
                Resolution::Many(candidates) => {
                    let _ = learning::record(
                        "ambiguous",
                        &query,
                        None,
                        candidates
                            .iter()
                            .map(|target| target.label.clone())
                            .collect(),
                        None,
                    );
                    Ok(IslandRoute::Ambiguous {
                        request_id,
                        query,
                        candidates,
                        latency_ms: started.elapsed().as_millis() as u64,
                    })
                }
                Resolution::None => {
                    let _ = learning::record("notFound", &query, None, Vec::new(), None);
                    Ok(IslandRoute::NotFound {
                        request_id,
                        query: query.clone(),
                        message: format!("没有找到「{query}」。可以换个叫法，或先安装这个程序。"),
                    })
                }
            }
        }
    }
}

#[tauri::command]
pub async fn island_route_input(
    app: AppHandle,
    request: IslandRouteInput,
) -> Result<IslandRoute, String> {
    tokio::task::spawn_blocking(move || route_blocking(&app, request))
        .await
        .map_err(|error| format!("island route task failed: {error}"))?
}

/// 按应用名聚焦已运行的窗口（最小化则还原），没运行则启动；
/// 供界面操作点名了应用却不在可见窗口列表里（最小化/托盘/未启动）时兜底。
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FocusAppRequest {
    pub query: String,
}

#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FocusAppResult {
    pub ok: bool,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
}

#[tauri::command]
pub async fn island_focus_app(
    app: AppHandle,
    request: FocusAppRequest,
) -> Result<FocusAppResult, String> {
    tokio::task::spawn_blocking(move || {
        let usage = usage_store(&app);
        let query = request.query.trim().to_string();
        if query.is_empty() {
            return FocusAppResult {
                ok: false,
                message: "缺少应用名。".to_string(),
                target: None,
            };
        }
        match catalog::resolve(&query, usage.as_ref()) {
            Resolution::One(mut target) => {
                catalog::enrich_shortcut(&mut target);
                let label = target.label.clone();
                let receipt = launch::launch(&LaunchRequest {
                    request_id: new_request_id(),
                    target,
                });
                let ok = matches!(receipt.status.as_str(), "focused" | "launched");
                FocusAppResult {
                    ok,
                    message: receipt.message,
                    target: Some(label),
                }
            }
            _ => FocusAppResult {
                ok: false,
                message: format!("没有找到应用「{query}」。"),
                target: None,
            },
        }
    })
    .await
    .map_err(|error| format!("island focus app task failed: {error}"))
}

#[tauri::command]
pub async fn island_launch_target(request: LaunchRequest) -> Result<LaunchReceipt, String> {
    let query = request.target.label.clone();
    let target_label = request.target.label.clone();
    let receipt = tokio::task::spawn_blocking(move || launch::launch(&request))
        .await
        .map_err(|error| format!("island launch task failed: {error}"))?;
    if receipt.status == "failed" || receipt.status == "unavailable" {
        let _ = learning::record(
            "launchFailed",
            &query,
            Some(&target_label),
            Vec::new(),
            Some(&receipt.message),
        );
    }
    Ok(receipt)
}

#[tauri::command]
pub async fn island_capture_context() -> Result<WindowContext, CaptureError> {
    tokio::task::spawn_blocking(island_cua::capture_foreground)
        .await
        .map_err(|error| CaptureError::Other {
            reason: format!("island capture task failed: {error}"),
        })?
}

#[tauri::command]
pub async fn island_list_windows() -> Result<Vec<WindowBrief>, String> {
    tokio::task::spawn_blocking(island_cua::list_windows)
        .await
        .map_err(|error| format!("island window list task failed: {error}"))
}

#[tauri::command]
pub async fn island_capture_window(window_id: String) -> Result<WindowContext, CaptureError> {
    tokio::task::spawn_blocking(move || island_cua::capture_window(&window_id))
        .await
        .map_err(|error| CaptureError::Other {
            reason: format!("island capture task failed: {error}"),
        })?
}

/// 瞄准模式：采集鼠标指针下（根窗口）的上下文。
#[tauri::command]
pub async fn island_capture_window_at_cursor() -> Result<WindowContext, CaptureError> {
    tokio::task::spawn_blocking(island_cua::capture_at_cursor)
        .await
        .map_err(|error| CaptureError::Other {
            reason: format!("island cursor capture task failed: {error}"),
        })?
}

/// 给没有绑定项目的岛内 CUA 会话准备一个独立工作目录。
#[tauri::command]
pub async fn island_cua_workspace(request_id: String) -> Result<String, String> {
    let safe: String = request_id
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'))
        .take(64)
        .collect();
    let name = if safe.is_empty() {
        "default".to_string()
    } else {
        safe
    };
    let dir = ai00_x_core::infrastructure::get_path_manager_arc()
        .user_data_dir()
        .join("island_cua")
        .join("workspace")
        .join(name);
    std::fs::create_dir_all(&dir).map_err(|error| format!("创建岛内 CUA 工作目录失败：{error}"))?;
    Ok(dir.to_string_lossy().to_string())
}

/// 保存远端模型总结生成的窗口专用 CLI（manifest + 脚本）到
/// `DSH_HOME/window-cli/apps/<id>/`；cua-driver-proxy 下次启动时加载，
/// 同名命令覆盖内置清单，实现窗口 CLI 的自动进化。
#[tauri::command]
pub async fn window_cli_save_app(
    app_id: String,
    manifest_json: String,
    script: String,
) -> Result<String, String> {
    let id: String = app_id
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'))
        .take(40)
        .collect();
    if id.is_empty() || id != app_id {
        return Err(format!("非法窗口 CLI 应用 id：{app_id}"));
    }
    if manifest_json.len() > 64 * 1024 {
        return Err("窗口 CLI 清单过大（上限 64KB）".to_string());
    }
    if script.len() > 64 * 1024 {
        return Err("窗口 CLI 脚本过大（上限 64KB）".to_string());
    }
    let manifest: serde_json::Value = serde_json::from_str(&manifest_json)
        .map_err(|error| format!("窗口 CLI 清单不是合法 JSON：{error}"))?;
    if manifest.get("id").and_then(|value| value.as_str()) != Some(id.as_str()) {
        return Err("窗口 CLI 清单 id 与 app_id 不一致".to_string());
    }
    if manifest.get("script").and_then(|value| value.as_str()) != Some("script.cjs") {
        return Err("窗口 CLI 清单 script 字段必须为 script.cjs".to_string());
    }
    let dir = crate::dsh_manager::dsh_home()
        .join("window-cli")
        .join("apps")
        .join(&id);
    std::fs::create_dir_all(&dir).map_err(|error| format!("创建窗口 CLI 目录失败：{error}"))?;
    std::fs::write(dir.join("manifest.json"), manifest_json.as_bytes())
        .map_err(|error| format!("写入窗口 CLI 清单失败：{error}"))?;
    std::fs::write(dir.join("script.cjs"), script.as_bytes())
        .map_err(|error| format!("写入窗口 CLI 脚本失败：{error}"))?;
    log::info!("[window-cli] saved evolved app {} to {}", id, dir.display());
    Ok(dir.to_string_lossy().to_string())
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowCliCommandInfo {
    pub name: String,
    pub risk: String,
    pub usage: String,
    pub description: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowCliStats {
    pub calls: u64,
    pub ok: u64,
    pub fails: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_command: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowCliAppInfo {
    pub id: String,
    pub name: String,
    pub processes: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub window_classes: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<u64>,
    pub verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<WindowCliStats>,
    pub commands: Vec<WindowCliCommandInfo>,
}

/// 列出远端模型已保存的窗口 CLI 清单（DSH_HOME/window-cli/apps/*/manifest.json），
/// 供前端同步命令目录与审批风险；与代理写盘位置一致。
#[tauri::command]
pub async fn window_cli_list_apps() -> Result<Vec<WindowCliAppInfo>, String> {
    let apps_dir = crate::dsh_manager::dsh_home()
        .join("window-cli")
        .join("apps");
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(&apps_dir) else {
        return Ok(out);
    };
    for entry in entries.flatten() {
        let manifest_path = entry.path().join("manifest.json");
        let Ok(text) = std::fs::read_to_string(&manifest_path) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        let Some(id) = value.get("id").and_then(|item| item.as_str()) else {
            continue;
        };
        let name = value
            .get("name")
            .and_then(|item| item.as_str())
            .unwrap_or(id)
            .to_string();
        let processes = value
            .pointer("/match/process")
            .and_then(|item| item.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_str().map(|text| text.to_lowercase()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let window_classes = value
            .pointer("/match/windowClass")
            .and_then(|item| item.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_str().map(|text| text.to_lowercase()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let commands = value
            .get("commands")
            .and_then(|item| item.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|cmd| {
                        let name = cmd.get("name").and_then(|item| item.as_str())?.to_string();
                        let risk = cmd
                            .get("risk")
                            .and_then(|item| item.as_str())
                            .unwrap_or("read")
                            .to_lowercase();
                        let mut signature_parts = Vec::new();
                        if let Some(args) = cmd.get("args").and_then(|item| item.as_array()) {
                            for arg in args {
                                let Some(arg_name) = arg.get("name").and_then(|item| item.as_str())
                                else {
                                    continue;
                                };
                                let required = arg
                                    .get("required")
                                    .and_then(|item| item.as_bool())
                                    .unwrap_or(false);
                                if required {
                                    signature_parts.push(format!("<{arg_name}>"));
                                } else if let Some(default) = arg.get("default") {
                                    let default_text = default
                                        .as_str()
                                        .map(|text| text.to_string())
                                        .unwrap_or_else(|| default.to_string());
                                    signature_parts.push(format!("[{arg_name}={default_text}]"));
                                } else {
                                    signature_parts.push(format!("[{arg_name}]"));
                                }
                            }
                        }
                        let canonical = if signature_parts.is_empty() {
                            name.clone()
                        } else {
                            format!("{name} {}", signature_parts.join(" "))
                        };
                        let raw_usage = cmd
                            .get("usage")
                            .and_then(|item| item.as_str())
                            .map(|text| text.trim())
                            .unwrap_or("");
                        let usage = if raw_usage.to_lowercase().starts_with(&name.to_lowercase()) {
                            raw_usage.to_string()
                        } else {
                            canonical
                        };
                        let description = cmd
                            .get("description")
                            .and_then(|item| item.as_str())
                            .unwrap_or(&name)
                            .to_string();
                        Some(WindowCliCommandInfo {
                            name,
                            risk,
                            usage,
                            description,
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if commands.is_empty() || processes.is_empty() {
            continue;
        }
        let version = value
            .pointer("/source/version")
            .and_then(|item| item.as_u64());
        let verified = value
            .pointer("/source/verified")
            .and_then(|item| item.as_bool())
            .unwrap_or(false);
        let stats = std::fs::read_to_string(entry.path().join("stats.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .map(|stats| WindowCliStats {
                calls: stats
                    .get("calls")
                    .and_then(|item| item.as_u64())
                    .unwrap_or(0),
                ok: stats.get("ok").and_then(|item| item.as_u64()).unwrap_or(0),
                fails: stats
                    .get("fails")
                    .and_then(|item| item.as_u64())
                    .unwrap_or(0),
                last_command: stats
                    .get("lastCommand")
                    .and_then(|item| item.as_str())
                    .map(|text| text.to_string()),
                last_error: stats
                    .get("lastError")
                    .and_then(|item| item.as_str())
                    .map(|text| text.to_string()),
            });
        out.push(WindowCliAppInfo {
            id: id.to_string(),
            name,
            processes,
            window_classes,
            version,
            verified,
            stats,
            commands,
        });
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

#[tauri::command]
pub async fn island_list_aliases() -> Result<Vec<AliasEntry>, String> {
    aliases::list()
}

#[tauri::command]
pub async fn island_set_alias(request: SetAliasRequest) -> Result<AliasEntry, String> {
    if !target_available(&request.target) {
        return Err(format!(
            "「{}」不可用：程序可能已卸载或被移动。",
            request.target.label
        ));
    }
    aliases::upsert(&request.phrase, request.target)
}

#[tauri::command]
pub async fn island_delete_alias(phrase: String) -> Result<bool, String> {
    aliases::delete(&phrase)
}

#[tauri::command]
pub async fn island_list_learning_events() -> Result<Vec<LearningEvent>, String> {
    learning::list()
}

#[tauri::command]
pub async fn island_clear_learning_events() -> Result<(), String> {
    learning::clear()
}
