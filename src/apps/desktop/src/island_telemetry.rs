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

/// 追加一条遥测记录（单行 JSON）。写失败只告警，不阻断前端流程。
#[tauri::command]
pub async fn island_cua_telemetry(record: Value) -> Result<(), String> {
    tokio::task::spawn_blocking(move || {
        let path = telemetry_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create telemetry dir: {e}"))?;
        }
        let mut line =
            serde_json::to_string(&record).map_err(|e| format!("serialize record: {e}"))?;
        line.push('\n');
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("open telemetry file: {e}"))?;
        file.write_all(line.as_bytes())
            .map_err(|e| format!("append telemetry: {e}"))?;
        log::debug!("[island-cua] telemetry appended to {}", path.display());
        Ok::<(), String>(())
    })
    .await
    .map_err(|error| format!("island telemetry task failed: {error}"))?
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
        match jev_evolve::run_auto(request) {
            Ok(()) => Ok(serde_json::json!({
                "ok": true,
                "elapsed_ms": started.elapsed().as_millis() as u64,
            })),
            Err(error) => Err(format!("jev evolve failed: {error}")),
        }
    })
    .await
    .map_err(|error| format!("jev evolve task failed: {error}"))?
}
