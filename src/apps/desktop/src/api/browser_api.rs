//! Browser API — commands for the embedded browser feature.
//!
//! Browser webviews are created on the Rust side so that we can attach an
//! `on_page_load` handler that safely catches panics from the upstream wry
//! `url_from_webview` bug (WKWebView.URL() returning nil).
//! See: <https://github.com/tauri-apps/wry/pull/1554>

use serde::Deserialize;
use tauri::Manager;

#[tauri::command]
pub async fn browser_task_action(
    caller: tauri::Webview,
    app: tauri::AppHandle,
    label: String,
    action: serde_json::Value,
) -> Result<serde_json::Value, String> {
    if caller.label() != "overlay" || !label.starts_with("embedded-browser-task-") {
        return Err("Invalid task view".into());
    }
    let view = app.get_webview(&label).ok_or("Task page closed")?;
    let url = view.url().map_err(|e| e.to_string())?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err("Task page is not ready".into());
    }
    #[cfg(windows)]
    {
        let script = format!("{}({action})", include_str!("browser_task.js"));
        let (send, mut recv) = tokio::sync::mpsc::channel(1);
        view.with_webview(move |platform| unsafe {
            let done = send.clone();
            let callback = webview2_com::ExecuteScriptCompletedHandler::create(Box::new(
                move |status, value| {
                    let _ = done.try_send(status.map(|_| value).map_err(|e| e.to_string()));
                    Ok(())
                },
            ));
            let started = platform.controller().CoreWebView2().and_then(|core| {
                core.ExecuteScript(&wv_windows::core::HSTRING::from(script), &callback)
            });
            if let Err(error) = started {
                let _ = send.try_send(Err(error.to_string()));
            }
        })
        .map_err(|e| e.to_string())?;
        let value = tokio::time::timeout(std::time::Duration::from_secs(5), recv.recv())
            .await
            .map_err(|_| "Task page timed out")?
            .ok_or("Task page closed")??;
        serde_json::from_str(&value).map_err(|e| e.to_string())
    }
    #[cfg(not(windows))]
    {
        let _ = action;
        Err("Embedded task automation requires Windows WebView2".into())
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebviewEvalRequest {
    pub label: String,
    pub script: String,
}

#[tauri::command]
pub async fn browser_webview_eval(
    app: tauri::AppHandle,
    request: WebviewEvalRequest,
) -> Result<(), String> {
    let webview = app
        .get_webview(&request.label)
        .ok_or_else(|| format!("Webview not found: {}", request.label))?;

    webview
        .eval(&request.script)
        .map_err(|e| format!("eval failed: {e}"))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebviewLabelRequest {
    pub label: String,
}

/// Return the current URL of a browser webview.
///
/// Uses `catch_unwind` to guard against a known wry bug where
/// `WKWebView::URL()` returns nil (e.g. after navigating to an invalid
/// address), causing an `unwrap()` panic inside `url_from_webview`.
#[tauri::command]
pub async fn browser_get_url(
    app: tauri::AppHandle,
    request: WebviewLabelRequest,
) -> Result<String, String> {
    let webview = app
        .get_webview(&request.label)
        .ok_or_else(|| format!("Webview not found: {}", request.label))?;

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| webview.url()));

    match result {
        Ok(Ok(url)) => Ok(url.to_string()),
        Ok(Err(e)) => Err(format!("url failed: {e}")),
        Err(_) => Err("url unavailable (webview URL is nil)".to_string()),
    }
}

/// Turn WebView2 popups (`target="_blank"` / `window.open`) into browser tabs.
///
/// WebView2 raises `NewWindowRequested`; the handler cancels the native popup
/// and emits the URL to the browser shell, which appends a tab. The injected
/// `BLANK_TARGET_INTERCEPT_SCRIPT` keeps a same-tab fallback for platforms
/// where this command is unavailable.
#[tauri::command]
pub async fn browser_watch_popups(
    app: tauri::AppHandle,
    request: WebviewLabelRequest,
) -> Result<(), String> {
    let webview = app
        .get_webview(&request.label)
        .ok_or_else(|| format!("Webview not found: {}", request.label))?;
    #[cfg(windows)]
    {
        let browser_window = app.clone();
        let parent_label = request.label.clone();
        webview
            .with_webview(move |platform| unsafe {
                use tauri::Emitter;
                use webview2_com::NewWindowRequestedEventHandler;
                use wv_windows::core::PWSTR;

                let Ok(core) = platform.controller().CoreWebView2() else {
                    return;
                };
                let handler =
                    NewWindowRequestedEventHandler::create(Box::new(move |_sender, args| {
                        let Some(args) = args else { return Ok(()) };
                        let mut uri = PWSTR::null();
                        if args.Uri(&mut uri).is_ok() {
                            let url = webview2_com::take_pwstr(uri);
                            if url.starts_with("http://") || url.starts_with("https://") {
                                let _ = args.SetHandled(true);
                                let _ = browser_window.emit_to(
                                    "browser",
                                    "browser:popup",
                                    serde_json::json!({
                                        "url": url,
                                        "parent": parent_label,
                                    }),
                                );
                                return Ok(());
                            }
                        }
                        let _ = args.SetHandled(true);
                        Ok(())
                    }));
                let mut token = 0i64;
                let _ = core.add_NewWindowRequested(&handler, &mut token);
            })
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = webview;
        Err("Popup tabs require Windows WebView2".into())
    }
}
