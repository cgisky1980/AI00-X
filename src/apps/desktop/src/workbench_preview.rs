//! 游戏工作台试玩页的受限静态服务。
//!
//! URL：`GET /workbench-preview/game/{projectId}/{*path}`
//!
//! 安全边界：
//! - 只服务 `game` 工作台内部项目（`<exe_dir>/workspaces/game/<projectId>`）；
//! - 只允许项目内 `build/app/` 下的白名单扩展名；
//! - 路径 canonicalize 后必须仍在项目根内（防 `..` 与符号链接越界）；
//! - 所有响应带限制性 CSP 与 `no-store`，HTML 注入运行错误回传脚本；
//! - 通过 `localhost` / `127.0.0.1` 主机名切换提供独立 origin，iframe 可保留 localStorage。

use std::path::{Path, PathBuf};

use salvo::http::header::{CACHE_CONTROL, CONTENT_TYPE};
use salvo::http::{HeaderName, HeaderValue, StatusCode};
use salvo::prelude::*;

const DATA_DIR: &str = "game";
const ENTRY_PREFIX: &str = "build/app";
const CSP: &str = "default-src 'self' data: blob:; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' data: blob:; worker-src 'self' blob:";

fn safe_slug(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn content_type(path: &Path) -> Option<&'static str> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    match extension.as_str() {
        "html" | "htm" => Some("text/html; charset=utf-8"),
        "js" | "mjs" => Some("text/javascript; charset=utf-8"),
        "css" => Some("text/css; charset=utf-8"),
        "json" => Some("application/json; charset=utf-8"),
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        "svg" => Some("image/svg+xml"),
        "mp3" => Some("audio/mpeg"),
        "ogg" => Some("audio/ogg"),
        "wav" => Some("audio/wav"),
        "mp4" => Some("video/mp4"),
        "webm" => Some("video/webm"),
        "woff" => Some("font/woff"),
        "woff2" => Some("font/woff2"),
        "ttf" => Some("font/ttf"),
        "otf" => Some("font/otf"),
        "wasm" => Some("application/wasm"),
        _ => None,
    }
}

fn is_html(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm"))
}

fn fail(res: &mut Response, status: StatusCode, message: &str) {
    res.status_code(status);
    res.body(message.to_string());
}

/// 注入错误回传脚本：跨域 iframe 不能读父页面，但可以 `postMessage` 给父页面。
fn inject_error_bridge(mut html: String) -> String {
    const MARKER: &str = "ai00x-game-preview-error";
    if html.contains(MARKER) {
        return html;
    }
    const SHIM: &str = r#"<script>
(function () {
  function post(payload) {
    try { parent.postMessage(Object.assign({ type: 'ai00x-game-preview-error' }, payload), '*'); } catch (_) {}
  }
  window.addEventListener('error', function (event) {
    post({ message: event.message || String(event.error || 'script error'), filename: event.filename || '', lineno: event.lineno || 0, colno: event.colno || 0 });
  });
  window.addEventListener('unhandledrejection', function (event) {
    var reason = event.reason;
    post({ message: reason && reason.message ? reason.message : String(reason || 'unhandled rejection'), filename: '', lineno: 0, colno: 0 });
  });
})();
</script>"#;
    let lower = html.to_ascii_lowercase();
    if let Some(head) = lower.find("<head") {
        if let Some(close) = lower[head..].find('>') {
            let at = head + close + 1;
            html.insert_str(at, SHIM);
            return html;
        }
    }
    format!("{SHIM}{html}")
}

fn resolve_target(project_root: &Path, relative: &str) -> Result<PathBuf, StatusCode> {
    let relative = relative.replace('\\', "/");
    let relative = relative.trim_start_matches('/');
    if relative
        .split('/')
        .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err(StatusCode::FORBIDDEN);
    }
    if relative != ENTRY_PREFIX && !relative.starts_with(&format!("{ENTRY_PREFIX}/")) {
        return Err(StatusCode::FORBIDDEN);
    }
    let mut relative = relative.to_string();
    if relative == ENTRY_PREFIX || relative.ends_with('/') {
        relative.push_str("/index.html");
    }
    Ok(project_root.join(relative))
}

#[handler]
pub async fn serve_workbench_preview(req: &mut Request, res: &mut Response) {
    let data_dir = req.param::<String>("data_dir").unwrap_or_default();
    let project_id = req.param::<String>("project_id").unwrap_or_default();
    let raw_path = req.param::<String>("path").unwrap_or_default();

    if data_dir != DATA_DIR || !safe_slug(&project_id) {
        fail(res, StatusCode::FORBIDDEN, "unknown workbench preview");
        return;
    }
    let decoded = match urlencoding::decode(&raw_path) {
        Ok(value) => value.into_owned(),
        Err(_) => {
            fail(res, StatusCode::BAD_REQUEST, "invalid preview path");
            return;
        }
    };

    let root = match crate::api::workbench_api::resolve_workbench_root(DATA_DIR, Some(DATA_DIR)) {
        Ok(root) => root,
        Err(error) => {
            fail(res, StatusCode::INTERNAL_SERVER_ERROR, &error);
            return;
        }
    };
    let project_root = root.join(&project_id);
    let canonical_root = match tokio::fs::canonicalize(&project_root).await {
        Ok(path) => path,
        Err(_) => {
            fail(res, StatusCode::NOT_FOUND, "game project not found");
            return;
        }
    };
    let target = match resolve_target(&canonical_root, &decoded) {
        Ok(path) => path,
        Err(status) => {
            fail(res, status, "preview path is outside build/app");
            return;
        }
    };
    let canonical_target = match tokio::fs::canonicalize(&target).await {
        Ok(path) => path,
        Err(_) => {
            fail(res, StatusCode::NOT_FOUND, "preview file not found");
            return;
        }
    };
    if !canonical_target.starts_with(&canonical_root) {
        fail(
            res,
            StatusCode::FORBIDDEN,
            "preview path escapes the project",
        );
        return;
    }
    let metadata = match tokio::fs::metadata(&canonical_target).await {
        Ok(value) => value,
        Err(_) => {
            fail(res, StatusCode::NOT_FOUND, "preview file not found");
            return;
        }
    };
    let final_path = if metadata.is_dir() {
        canonical_target.join("index.html")
    } else {
        canonical_target
    };
    let Some(content_type) = content_type(&final_path) else {
        fail(
            res,
            StatusCode::FORBIDDEN,
            "preview file type is not allowed",
        );
        return;
    };
    let bytes = match tokio::fs::read(&final_path).await {
        Ok(value) => value,
        Err(_) => {
            fail(res, StatusCode::NOT_FOUND, "preview file not found");
            return;
        }
    };
    let bytes = if is_html(&final_path) {
        match String::from_utf8(bytes) {
            Ok(html) => inject_error_bridge(html).into_bytes(),
            Err(error) => error.into_bytes(),
        }
    } else {
        bytes
    };

    res.headers_mut().insert(
        CACHE_CONTROL,
        HeaderValue::from_static("no-store, max-age=0, must-revalidate"),
    );
    res.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_str(content_type)
            .unwrap_or(HeaderValue::from_static("application/octet-stream")),
    );
    res.headers_mut().insert(
        HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static(CSP),
    );
    res.headers_mut().insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    res.body(bytes);
}
