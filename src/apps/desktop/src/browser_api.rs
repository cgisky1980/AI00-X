//! 宿主受控浏览器 API：dsh `@ai00-x/dsh-browser` 插件回呼宿主的薄 HTTP 层。
//!
//! 端点（挂本地内嵌 Salvo 2100 的 `/ai00-internal/browser/*`，仅本机监听）：
//! - `POST /ai00-internal/browser/navigate`   — `{sessionId, url, waitUntil?}`
//! - `POST /ai00-internal/browser/snapshot`   — `{sessionId, scope?}`
//! - `POST /ai00-internal/browser/click`      — `{sessionId, target}`
//! - `POST /ai00-internal/browser/fill`       — `{sessionId, target, text}`
//! - `POST /ai00-internal/browser/screenshot` — `{sessionId, fullPage?}`
//! - `POST /ai00-internal/browser/close`      — `{sessionId}`
//!
//! 业务逻辑全在 `ai00-x-browser-cdp`（直接 CDP，无 CLI 多跳）；本层只做鉴权、
//! 参数解析与错误映射。进度经 Tauri 事件 `browser-cdp://progress` 推给前端，
//! 灵动岛据此实时刷新「正在打开 / 已连接 / 页面就绪」。

use std::sync::Arc;
use std::sync::OnceLock;

use salvo::http::StatusCode;
use salvo::prelude::*;
use serde_json::{json, Value};

use ai00_x_browser_cdp::{BrowserCdpError, WaitUntil};

use crate::internal_api::{authorize, err, no_cache, parse_body, SCOPE_BROWSER};

/// 截图落盘目录（宿主托管，模型不能指定路径）。
fn screenshot_dir() -> std::path::PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("Ai00-X")
        .join("browser-cdp")
        .join("shots")
}

fn status_for(error: &BrowserCdpError) -> StatusCode {
    match error {
        BrowserCdpError::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        BrowserCdpError::NoSession(_) | BrowserCdpError::ElementNotFound(_) => {
            StatusCode::NOT_FOUND
        }
        BrowserCdpError::InvalidArgument(_) => StatusCode::BAD_REQUEST,
        BrowserCdpError::Operation(_) => StatusCode::BAD_GATEWAY,
        BrowserCdpError::Timeout(_) => StatusCode::GATEWAY_TIMEOUT,
    }
}

fn ok(res: &mut Response, value: Value) {
    res.body(value.to_string());
}

fn fail(res: &mut Response, error: BrowserCdpError) {
    let status = status_for(&error);
    err(res, status, error.to_string());
}

fn text_field(body: &Value, key: &str) -> Option<String> {
    body.get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

/// 首次请求时把 CDP 进度接到 Tauri 事件总线（前端灵动岛监听）。
fn ensure_progress_sink() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        ai00_x_browser_cdp::set_progress_sink(Arc::new(|event| {
            if let Some(app) = crate::dsh_manager::app_handle() {
                let _ = tauri::Emitter::emit(&app, "browser-cdp://progress", &event);
            }
        }));
    });
}

#[handler]
async fn navigate(req: &mut Request, res: &mut Response) {
    if !authorize(req, res, SCOPE_BROWSER) {
        return;
    }
    ensure_progress_sink();
    let Some(body) = parse_body(req, res).await else {
        return;
    };
    let (Some(session), Some(url)) = (text_field(&body, "sessionId"), text_field(&body, "url"))
    else {
        err(
            res,
            StatusCode::BAD_REQUEST,
            "missing field: sessionId/url".into(),
        );
        return;
    };
    let wait_until = body
        .get("waitUntil")
        .and_then(|v| v.as_str())
        .and_then(|value| serde_json::from_value::<WaitUntil>(json!(value)).ok())
        .unwrap_or_default();
    match ai00_x_browser_cdp::navigate(&session, &url, wait_until).await {
        Ok(value) => ok(
            res,
            serde_json::to_value(value).unwrap_or_else(|_| json!({})),
        ),
        Err(error) => fail(res, error),
    }
}

#[handler]
async fn snapshot(req: &mut Request, res: &mut Response) {
    if !authorize(req, res, SCOPE_BROWSER) {
        return;
    }
    ensure_progress_sink();
    let Some(body) = parse_body(req, res).await else {
        return;
    };
    let Some(session) = text_field(&body, "sessionId") else {
        err(
            res,
            StatusCode::BAD_REQUEST,
            "missing field: sessionId".into(),
        );
        return;
    };
    let scope = body.get("scope").and_then(|v| v.as_str());
    let since_revision = body.get("sinceRevision").and_then(|v| v.as_u64());
    match ai00_x_browser_cdp::snapshot(&session, scope, since_revision).await {
        Ok(value) => ok(
            res,
            serde_json::to_value(value).unwrap_or_else(|_| json!({})),
        ),
        Err(error) => fail(res, error),
    }
}

#[handler]
async fn click(req: &mut Request, res: &mut Response) {
    if !authorize(req, res, SCOPE_BROWSER) {
        return;
    }
    ensure_progress_sink();
    let Some(body) = parse_body(req, res).await else {
        return;
    };
    let (Some(session), Some(target)) =
        (text_field(&body, "sessionId"), text_field(&body, "target"))
    else {
        err(
            res,
            StatusCode::BAD_REQUEST,
            "missing field: sessionId/target".into(),
        );
        return;
    };
    match ai00_x_browser_cdp::click(&session, &target).await {
        Ok(value) => ok(
            res,
            serde_json::to_value(value).unwrap_or_else(|_| json!({})),
        ),
        Err(error) => fail(res, error),
    }
}

#[handler]
async fn fill(req: &mut Request, res: &mut Response) {
    if !authorize(req, res, SCOPE_BROWSER) {
        return;
    }
    ensure_progress_sink();
    let Some(body) = parse_body(req, res).await else {
        return;
    };
    let (Some(session), Some(target)) =
        (text_field(&body, "sessionId"), text_field(&body, "target"))
    else {
        err(
            res,
            StatusCode::BAD_REQUEST,
            "missing field: sessionId/target".into(),
        );
        return;
    };
    let text = body
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    match ai00_x_browser_cdp::fill(&session, &target, &text).await {
        Ok(value) => ok(
            res,
            serde_json::to_value(value).unwrap_or_else(|_| json!({})),
        ),
        Err(error) => fail(res, error),
    }
}

#[handler]
async fn screenshot(req: &mut Request, res: &mut Response) {
    if !authorize(req, res, SCOPE_BROWSER) {
        return;
    }
    ensure_progress_sink();
    let Some(body) = parse_body(req, res).await else {
        return;
    };
    let Some(session) = text_field(&body, "sessionId") else {
        err(
            res,
            StatusCode::BAD_REQUEST,
            "missing field: sessionId".into(),
        );
        return;
    };
    let full_page = body
        .get("fullPage")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let annotate = body
        .get("annotate")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    match ai00_x_browser_cdp::screenshot(&session, full_page, annotate, &screenshot_dir()).await {
        Ok(value) => ok(
            res,
            serde_json::to_value(value).unwrap_or_else(|_| json!({})),
        ),
        Err(error) => fail(res, error),
    }
}

#[handler]
async fn eval(req: &mut Request, res: &mut Response) {
    if !authorize(req, res, SCOPE_BROWSER) {
        return;
    }
    ensure_progress_sink();
    let Some(body) = parse_body(req, res).await else {
        return;
    };
    let (Some(session), Some(expression)) = (
        text_field(&body, "sessionId"),
        text_field(&body, "expression"),
    ) else {
        err(
            res,
            StatusCode::BAD_REQUEST,
            "missing field: sessionId/expression".into(),
        );
        return;
    };
    match ai00_x_browser_cdp::eval(&session, &expression).await {
        Ok(value) => ok(
            res,
            serde_json::to_value(value).unwrap_or_else(|_| json!({})),
        ),
        Err(error) => fail(res, error),
    }
}

#[handler]
async fn close(req: &mut Request, res: &mut Response) {
    if !authorize(req, res, SCOPE_BROWSER) {
        return;
    }
    let Some(body) = parse_body(req, res).await else {
        return;
    };
    let Some(session) = text_field(&body, "sessionId") else {
        err(
            res,
            StatusCode::BAD_REQUEST,
            "missing field: sessionId".into(),
        );
        return;
    };
    match ai00_x_browser_cdp::close_session(&session).await {
        Ok(()) => ok(res, json!({"ok": true})),
        Err(error) => fail(res, error),
    }
}

/// 挂到主 router 的受控浏览器子路由（外层 server.rs 已挂 "ai00-internal" 前缀）。
pub fn router() -> Router {
    Router::with_path("browser")
        .hoop(no_cache)
        .push(Router::with_path("navigate").post(navigate))
        .push(Router::with_path("snapshot").post(snapshot))
        .push(Router::with_path("click").post(click))
        .push(Router::with_path("fill").post(fill))
        .push(Router::with_path("screenshot").post(screenshot))
        .push(Router::with_path("eval").post(eval))
        .push(Router::with_path("close").post(close))
}
