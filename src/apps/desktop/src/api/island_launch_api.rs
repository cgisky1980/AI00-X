//! 灵动岛桌面启动路由 Tauri 命令。

use std::time::Instant;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

use crate::island_cua::{self, CaptureError, WindowBrief, WindowContext};
use crate::island_launch::aliases::{self, AliasEntry};
use crate::island_launch::catalog::{self, Resolution};
use crate::island_launch::launch;
use crate::island_launch::learning::{self, LearningEvent};
use crate::island_launch::{
    target_available, IslandRoute, LaunchReceipt, LaunchRequest, LaunchTarget,
};
use crate::usage_stats::storage::UsageStatsStore;

/// 模型判定为「启动本机应用」后传入的应用名/叫法，宿主只做目录解析，不再跑语言词面规则。
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IslandRouteInput {
    pub text: String,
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
    let query = input.text.trim().to_string();
    if query.is_empty() {
        return Ok(IslandRoute::None);
    }
    log::debug!("island_launch: resolve query_len={}", query.chars().count());
    let usage = usage_store(app);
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
            decision: "catalog".to_string(),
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

/// 确定性只读技能直连：原生 UIA 读取计算器显示值（不创建生成会话/不调用模型）。
#[tauri::command]
pub async fn island_direct_calculator_read(
    window_id: String,
    window_title: String,
) -> Result<String, String> {
    tokio::task::spawn_blocking(move || {
        island_cua::direct_calculator_read(&window_id, &window_title)
    })
    .await
    .map_err(|error| format!("direct skill task failed: {error}"))?
}

/// 确定性控制技能直连：原生 UIA 读 Chrome 标签页、前台快捷键并复核状态变化。
#[tauri::command]
pub async fn island_direct_chrome_control(
    action: String,
    window_id: String,
) -> Result<island_cua::DirectControlResult, String> {
    tokio::task::spawn_blocking(move || island_cua::direct_chrome_control(&action, &window_id))
        .await
        .map_err(|error| format!("direct chrome control task failed: {error}"))?
}

/// 确定性只读技能直连：原生 UIA 读取 Chrome 标签页列表（不创建生成会话/不调用模型）。
#[tauri::command]
pub async fn island_direct_chrome_inspect(window_id: String) -> Result<String, String> {
    tokio::task::spawn_blocking(move || island_cua::direct_chrome_inspect(&window_id))
        .await
        .map_err(|error| format!("direct chrome inspect task failed: {error}"))?
}

/// 确定性控制技能直连：原生 UIA 点击计算器「清除」并复核显示值归零（不创建生成会话/不调用模型）。
#[tauri::command]
pub async fn island_direct_calculator_clear(
    window_id: String,
) -> Result<island_cua::DirectControlResult, String> {
    tokio::task::spawn_blocking(move || island_cua::direct_calculator_clear(&window_id))
        .await
        .map_err(|error| format!("direct calculator clear task failed: {error}"))?
}

/// 确定性只读技能直连：原生 UIA 读取记事本当前文档内容（不创建生成会话/不调用模型）。
#[tauri::command]
pub async fn island_direct_notepad_read(
    window_id: String,
    window_title: String,
) -> Result<String, String> {
    tokio::task::spawn_blocking(move || island_cua::direct_notepad_read(&window_id, &window_title))
        .await
        .map_err(|error| format!("direct notepad read task failed: {error}"))?
}

/// 确定性写技能直连：原生 UIA 清空记事本当前文档并回读确认为空（不创建生成会话/不调用模型）。
#[tauri::command]
pub async fn island_direct_notepad_clear(
    window_id: String,
    window_title: String,
) -> Result<island_cua::DirectControlResult, String> {
    tokio::task::spawn_blocking(move || island_cua::direct_notepad_clear(&window_id, &window_title))
        .await
        .map_err(|error| format!("direct notepad clear task failed: {error}"))?
}

/// 确定性写技能直连：原生 UIA 将显式文本替换写入记事本当前文档并回读比对（不创建生成会话/不调用模型）。
#[tauri::command]
pub async fn island_direct_notepad_write(
    window_id: String,
    window_title: String,
    text: String,
) -> Result<island_cua::DirectControlResult, String> {
    tokio::task::spawn_blocking(move || {
        island_cua::direct_notepad_write(&window_id, &window_title, &text)
    })
    .await
    .map_err(|error| format!("direct notepad write task failed: {error}"))?
}

/// 确定性写技能直连：原生 UIA 读取原文后在记事本末尾追加显式文本并回读比对（不创建生成会话/不调用模型）。
#[tauri::command]
pub async fn island_direct_notepad_append(
    window_id: String,
    window_title: String,
    text: String,
) -> Result<island_cua::DirectControlResult, String> {
    tokio::task::spawn_blocking(move || {
        island_cua::direct_notepad_append(&window_id, &window_title, &text)
    })
    .await
    .map_err(|error| format!("direct notepad append task failed: {error}"))?
}

/// 窗口 CLI 只读命令直连请求（已保存脚本命令 + 目标窗口）。
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DirectWindowCliReadRequest {
    pub app: String,
    pub command: String,
    #[serde(default)]
    pub args: serde_json::Value,
    pub pid: u32,
    pub window_id: u32,
}

/// 读取窗口 CLI 命令清单里的 risk：数据目录覆盖清单优先，其次内置清单。
fn window_cli_command_risk(
    app_id: &str,
    command: &str,
    bundled_dir: &std::path::Path,
) -> Option<String> {
    let data_dir = crate::dsh_manager::dsh_home()
        .join("window-cli")
        .join("apps");
    for (index, dir) in [data_dir, bundled_dir.join("apps")].into_iter().enumerate() {
        let manifest = dir.join(app_id).join("manifest.json");
        let Ok(raw) = std::fs::read_to_string(&manifest) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(commands) = value.get("commands").and_then(|item| item.as_array()) else {
            continue;
        };
        for item in commands {
            let name = item
                .get("name")
                .and_then(|value| value.as_str())
                .unwrap_or("");
            if name != command {
                continue;
            }
            return item
                .get("risk")
                .and_then(|value| value.as_str())
                .map(|risk| risk.to_string());
        }
        // 数据目录存在该应用清单时覆盖内置清单：命令不存在按未找到处理。
        if index == 0 {
            return None;
        }
    }
    None
}

/// 窗口 CLI 只读命令直连：独立 Node 进程直接驱动 cua-driver MCP + window-cli 引擎执行已保存脚本，
/// 不创建 dsh 生成会话、不调用模型；仅允许清单 risk=read 的命令。
#[tauri::command]
pub async fn island_direct_window_cli_read(
    request: DirectWindowCliReadRequest,
) -> Result<String, String> {
    if request.app.trim().is_empty() || request.command.trim().is_empty() {
        return Err("缺少窗口 CLI 应用或命令".to_string());
    }
    let (node, argv, window_cli_dir) = crate::dsh_manager::window_cli_direct_launch()
        .ok_or_else(|| "窗口 CLI 只读直连运行器不可用".to_string())?;
    let risk = window_cli_command_risk(&request.app, &request.command, &window_cli_dir);
    // 内置 inspect 命令由引擎只读分支实现（仅调用 get_window_state），即使应用没有专用清单也允许。
    let read_allowed =
        request.command.trim().eq_ignore_ascii_case("inspect") || risk.as_deref() == Some("read");
    if !read_allowed {
        return Err(format!(
            "只读直连仅允许 risk=read 的窗口 CLI 命令（{}:{} risk={}）",
            request.app,
            request.command,
            risk.as_deref().unwrap_or("missing")
        ));
    }
    let args = if request.args.is_null() {
        serde_json::json!({})
    } else {
        request.args
    };
    let payload = serde_json::json!({
        "app": request.app,
        "command": request.command,
        "args": args,
        "pid": request.pid,
        "window_id": request.window_id,
    });
    let dsh_home = crate::dsh_manager::dsh_home();
    tokio::task::spawn_blocking(move || -> Result<String, String> {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mut child = Command::new(&node)
            .args(&argv)
            .env("DSH_HOME", &dsh_home)
            .envs(crate::dsh_manager::cua_visual_env())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("启动窗口 CLI 直连运行器失败：{error}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(payload.to_string().as_bytes())
                .map_err(|error| format!("写入窗口 CLI 直连请求失败：{error}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|error| format!("等待窗口 CLI 直连结果失败：{error}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let line = stdout
            .lines()
            .rev()
            .find(|item| !item.trim().is_empty())
            .unwrap_or("");
        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(line) else {
            let out_preview: String = stdout.chars().take(160).collect();
            let err_preview: String = stderr.chars().take(160).collect();
            return Err(format!(
                "窗口 CLI 直连无有效输出（status={}）：{out_preview} {err_preview}",
                output.status
            ));
        };
        if parsed.get("ok").and_then(|item| item.as_bool()) == Some(true) {
            Ok(parsed
                .get("text")
                .and_then(|item| item.as_str())
                .unwrap_or("")
                .to_string())
        } else {
            Err(parsed
                .get("error")
                .and_then(|item| item.as_str())
                .unwrap_or("窗口 CLI 直连执行失败")
                .to_string())
        }
    })
    .await
    .map_err(|error| format!("窗口 CLI 直连任务失败：{error}"))?
}

/// 窗口 CLI 写/控制命令直连：仅允许清单 risk=write/navigate 的已登记命令，
/// 必须由前端先完成用户审批与目标窗口复核后调用；与只读直连共用独立 Node 运行器。
#[tauri::command]
pub async fn island_direct_window_cli_execute(
    request: DirectWindowCliReadRequest,
) -> Result<String, String> {
    if request.app.trim().is_empty() || request.command.trim().is_empty() {
        return Err("缺少窗口 CLI 应用或命令".to_string());
    }
    let (node, argv, window_cli_dir) = crate::dsh_manager::window_cli_direct_launch()
        .ok_or_else(|| "窗口 CLI 写/控制直连运行器不可用".to_string())?;
    let risk = window_cli_command_risk(&request.app, &request.command, &window_cli_dir);
    if !matches!(risk.as_deref(), Some("write") | Some("navigate")) {
        return Err(format!(
            "写/控制直连仅允许 risk=write/navigate 的窗口 CLI 命令（{}:{} risk={}）",
            request.app,
            request.command,
            risk.as_deref().unwrap_or("missing")
        ));
    }
    let args = if request.args.is_null() {
        serde_json::json!({})
    } else {
        request.args
    };
    let payload = serde_json::json!({
        "app": request.app,
        "command": request.command,
        "args": args,
        "pid": request.pid,
        "window_id": request.window_id,
    });
    let dsh_home = crate::dsh_manager::dsh_home();
    tokio::task::spawn_blocking(move || -> Result<String, String> {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mut child = Command::new(&node)
            .args(&argv)
            .env("DSH_HOME", &dsh_home)
            .envs(crate::dsh_manager::cua_visual_env())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("启动窗口 CLI 直连运行器失败：{error}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(payload.to_string().as_bytes())
                .map_err(|error| format!("写入窗口 CLI 直连请求失败：{error}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|error| format!("等待窗口 CLI 直连结果失败：{error}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let line = stdout
            .lines()
            .rev()
            .find(|item| !item.trim().is_empty())
            .unwrap_or("");
        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(line) else {
            let out_preview: String = stdout.chars().take(160).collect();
            let err_preview: String = stderr.chars().take(160).collect();
            return Err(format!(
                "窗口 CLI 直连无有效输出（status={}）：{out_preview} {err_preview}",
                output.status
            ));
        };
        if parsed.get("ok").and_then(|item| item.as_bool()) == Some(true) {
            Ok(parsed
                .get("text")
                .and_then(|item| item.as_str())
                .unwrap_or("")
                .to_string())
        } else {
            Err(parsed
                .get("error")
                .and_then(|item| item.as_str())
                .unwrap_or("窗口 CLI 直连执行失败")
                .to_string())
        }
    })
    .await
    .map_err(|error| format!("窗口 CLI 直连任务失败：{error}"))?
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
    /// 清单 source.windowApp：共用宿主下按窗口标题隔离的应用身份（如「计算器」），
    /// 供前端语义匹配时从指令/命令描述中剔除应用名，避免应用名本身充当动作证据。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_app: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<u64>,
    /// 窗口脚本内容摘要（方案 §2.1 绑定脚本摘要）：同版本号脚本内容变化也能识别过期。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub script_sha256: Option<String>,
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
        let window_app = value
            .pointer("/source/windowApp")
            .and_then(|item| item.as_str())
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(|item| item.to_string());
        let version = value
            .pointer("/source/version")
            .and_then(|item| item.as_u64());
        let script_sha256 = std::fs::read(entry.path().join("script.cjs"))
            .ok()
            .map(|bytes| {
                use sha2::{Digest, Sha256};
                hex::encode(Sha256::digest(&bytes))
            });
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
            window_app,
            version,
            script_sha256,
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
