//! ai00-x-browser-cdp —— 直接用 CDP 驱动系统 Edge/Chrome 的受控浏览器会话。
//!
//! 取代「Agent → Bash → agent-browser / Playwright CLI → CDP → Chromium」的多跳
//! 链路：宿主自己拉起浏览器进程、连 DevTools 协议，把 navigate / snapshot /
//! click / fill / screenshot 暴露成进程内 API，再由 dsh 插件薄壳转成工具。
//!
//! 设计要点：
//! - 单浏览器实例常驻（惰性启动），每个 agent 会话一个 page；空闲自动回收。
//! - 端口模式拉起（`--remote-debugging-port`）+ `/json/version` 探测：Windows 上
//!   chromiumoxide 自带的 pipe 模式会让 Edge/Chrome 静默退出（踩坑记录见
//!   desktop `headless_fetch.rs`）。
//! - 快照给可交互元素打 `data-ai00-ref="@eN"`，click/fill 按 ref 定位；ref 随
//!   页面导航自然失效——必须重新快照，模型不会拿旧 ref 点到新页面上。
//! - profile 目录固定：cookie / localStorage 跨会话保留。
//! - 进度经 `set_progress_sink` 外推（宿主转成前端事件），不依赖引擎帧类型。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::{Duration, Instant};

use chromiumoxide::cdp::browser_protocol::network::CookieParam;
use chromiumoxide::cdp::browser_protocol::page::CaptureScreenshotFormat;
use chromiumoxide::cdp::js_protocol::runtime::{
    CallArgument, CallFunctionOnParams, EvaluateParams,
};
use chromiumoxide::page::ScreenshotParams;
use chromiumoxide::{Browser, Page};
use futures::StreamExt;
use serde::{Deserialize, Serialize};

/// 快照脚本（给可交互元素打 ref 并回传正文）。
const SNAPSHOT_FN: &str = include_str!("snapshot.js");
/// 标注截图：在页面里画一层 @eN 标签。
const ANNOTATE_FN: &str = r#"function () {
  const host = document.createElement('div');
  host.id = '__ai00_annot';
  host.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:2147483647;';
  for (const el of document.querySelectorAll('[data-ai00-ref]')) {
    const rect = el.getBoundingClientRect();
    const tag = document.createElement('span');
    tag.textContent = el.getAttribute('data-ai00-ref');
    tag.style.cssText = 'position:absolute;left:' + rect.left + 'px;top:' + rect.top
      + 'px;background:#e11d48;color:#fff;font:bold 11px monospace;padding:0 3px;';
    host.appendChild(tag);
  }
  document.body.appendChild(host);
  return true;
}"#;
/// 移除标注层。
const UNANNOTATE_FN: &str = r#"function () {
  const host = document.getElementById('__ai00_annot');
  if (host) host.remove();
  return true;
}"#;
/// 读当前 origin 的 localStorage。
const READ_STORAGE_FN: &str = r#"function () {
  const entries = [];
  try {
    for (let i = 0; i < localStorage.length; i += 1) {
      const key = localStorage.key(i);
      if (key !== null) entries.push([key, localStorage.getItem(key) ?? '']);
    }
  } catch (error) {
    return { origin: location.origin, entries: [] };
  }
  return { origin: location.origin, entries: entries };
}"#;
/// 把状态写进当前 origin 的 localStorage（origin 不匹配则跳过）。
const WRITE_STORAGE_FN: &str = r#"function (payload) {
  if (!payload || payload.origin !== location.origin) return false;
  try {
    for (const pair of payload.entries ?? []) {
      localStorage.setItem(String(pair[0]), String(pair[1]));
    }
  } catch (error) {
    return false;
  }
  return true;
}"#;
/// 清空输入框当前值（走原生 setter + 事件，受控组件也能跟上）。
const CLEAR_FN: &str = r#"function () {
  const el = this;
  if (el.isContentEditable) {
    el.textContent = '';
  } else {
    const proto = el instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype;
    const descriptor = Object.getOwnPropertyDescriptor(proto, 'value');
    if (descriptor && descriptor.set) descriptor.set.call(el, '');
    else el.value = '';
  }
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  return true;
}"#;

const NAV_TIMEOUT: Duration = Duration::from_secs(30);
const ACTION_TIMEOUT: Duration = Duration::from_secs(20);
const LAUNCH_TIMEOUT: Duration = Duration::from_secs(20);
const SESSION_IDLE: Duration = Duration::from_secs(900);
const BROWSER_IDLE: Duration = Duration::from_secs(300);
const REAP_INTERVAL: Duration = Duration::from_secs(60);

// ---------------------------------------------------------------------------
// 错误与结果类型
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum BrowserCdpError {
    #[error("browser unavailable: {0}")]
    Unavailable(String),
    #[error("session not found: {0}")]
    NoSession(String),
    #[error("element not found: {0}")]
    ElementNotFound(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("browser operation failed: {0}")]
    Operation(String),
    #[error("browser operation timed out: {0}")]
    Timeout(String),
}

pub type Result<T> = std::result::Result<T, BrowserCdpError>;

/// 导航完成判据（networkidle 降级为 load + 静置，见 `navigate`）。
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum WaitUntil {
    #[default]
    Load,
    DomContentLoaded,
    NetworkIdle,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NavigationResult {
    pub url: String,
    pub title: String,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotElement {
    #[serde(rename = "ref")]
    pub reference: String,
    pub tag: String,
    #[serde(default)]
    pub r#type: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub href: Option<String>,
    #[serde(default)]
    pub disabled: bool,
    /// 稳定 CSS 路径（ref 缓存用）。
    #[serde(default)]
    pub selector: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    pub url: String,
    pub title: String,
    /// 页面可见正文（截断），供验收核对。
    pub text: String,
    pub elements: Vec<SnapshotElement>,
    pub truncated: bool,
    /// 快照版本号：导航后失效，click/fill 用它判断 ref 是否陈旧。
    pub revision: u64,
    /// 页面与 `since_revision` 时完全一致：elements/text 为空，省掉整份重读。
    pub unchanged: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ActionResult {
    pub target: String,
    pub text: Option<String>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenshotResult {
    pub path: String,
    pub bytes: usize,
    pub annotated: bool,
}

/// 一次操作的进度（宿主转前端事件）。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProgressEvent {
    pub session: String,
    pub stage: String,
    pub message: String,
    pub percent: Option<u8>,
}

pub type ProgressSink = Arc<dyn Fn(ProgressEvent) + Send + Sync>;

/// 状态加载器：宿主按话题密钥解密落盘状态后交回（crate 不碰加密）。
pub type StateLoader = Arc<dyn Fn(&str) -> Option<BrowserState> + Send + Sync>;

static PROGRESS: OnceLock<StdMutex<Option<ProgressSink>>> = OnceLock::new();
static STATE_LOADER: OnceLock<StdMutex<Option<StateLoader>>> = OnceLock::new();
/// 会话 → 状态绑定（话题 id + 是否要求干净会话）。
static STATE_BINDINGS: OnceLock<StdMutex<HashMap<String, (String, bool)>>> = OnceLock::new();

/// 注册进度回调（宿主启动时设置一次；重复设置覆盖旧的）。
pub fn set_progress_sink(sink: ProgressSink) {
    let cell = PROGRESS.get_or_init(|| StdMutex::new(None));
    *cell.lock().unwrap_or_else(|e| e.into_inner()) = Some(sink);
}

/// 注册状态加载器（宿主提供解密后的状态）。
pub fn set_state_loader(loader: StateLoader) {
    let cell = STATE_LOADER.get_or_init(|| StdMutex::new(None));
    *cell.lock().unwrap_or_else(|e| e.into_inner()) = Some(loader);
}

/// 绑定会话与话题状态：首次用到浏览器时按绑定自动恢复（`clean=true` 则不恢复）。
pub fn bind_state(session: &str, key: &str, clean: bool) {
    STATE_BINDINGS
        .get_or_init(|| StdMutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(session.to_string(), (key.to_string(), clean));
}

/// 该会话是否已经开过受控页面（没开过就不必导出状态）。
pub fn has_session(session: &str) -> bool {
    sessions()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(session)
}

fn emit(session: &str, stage: &str, message: impl Into<String>, percent: Option<u8>) {
    let sink = PROGRESS
        .get()
        .and_then(|cell| cell.lock().unwrap_or_else(|e| e.into_inner()).clone());
    if let Some(sink) = sink {
        sink(ProgressEvent {
            session: session.to_string(),
            stage: stage.to_string(),
            message: message.into(),
            percent,
        });
    }
}

// ---------------------------------------------------------------------------
// 浏览器池与会话表
// ---------------------------------------------------------------------------

struct PoolState {
    child: tokio::process::Child,
    browser: Arc<Browser>,
    handler: tokio::task::JoinHandle<()>,
    last_used: Instant,
}

struct SessionState {
    page: Page,
    last_used: Instant,
    /// 快照 ref → 稳定 CSS 路径（P3.5：DOM 属性被重渲染抹掉时兜底定位）。
    refs: HashMap<String, RefEntry>,
    /// 快照版本号：导航即失效，防止拿旧 ref 点到新页面。
    revision: u64,
    /// 上一次快照（版本号 + 元素 + 正文），用于 `since_revision` 的「未变化」判定。
    last_snapshot: Option<(u64, Vec<SnapshotElement>, String)>,
    /// 待注入的 localStorage（按 origin；导航到该 origin 后写入，P3.4）。
    pending_storage: HashMap<String, Vec<(String, String)>>,
}

#[derive(Debug, Clone)]
struct RefEntry {
    selector: String,
    role: Option<String>,
    name: String,
}

/// 浏览器会话状态（P3.4：cookie + localStorage，按话题加密落盘）。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BrowserState {
    /// CDP cookie 原始形状（透传，避免字段漂移）。
    #[serde(default)]
    pub cookies: Vec<serde_json::Value>,
    /// origin → localStorage 键值。
    #[serde(default)]
    pub local_storage: HashMap<String, Vec<(String, String)>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalResult {
    pub value: String,
    pub duration_ms: u64,
}

static POOL: OnceLock<StdMutex<Option<PoolState>>> = OnceLock::new();
static SESSIONS: OnceLock<StdMutex<HashMap<String, SessionState>>> = OnceLock::new();
static LAUNCH_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

fn pool_cell() -> &'static StdMutex<Option<PoolState>> {
    POOL.get_or_init(|| StdMutex::new(None))
}

fn sessions() -> &'static StdMutex<HashMap<String, SessionState>> {
    SESSIONS.get_or_init(|| StdMutex::new(HashMap::new()))
}

fn launch_lock() -> &'static tokio::sync::Mutex<()> {
    LAUNCH_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

fn mark_unhealthy() {
    if let Ok(mut guard) = pool_cell().lock() {
        if let Some(mut state) = guard.take() {
            state.handler.abort();
            let _ = state.child.start_kill();
        }
    }
    sessions().lock().unwrap_or_else(|e| e.into_inner()).clear();
}

async fn ensure_browser() -> Result<Arc<Browser>> {
    let reused = pool_cell()
        .lock()
        .ok()
        .and_then(|guard| guard.as_ref().map(|state| Arc::clone(&state.browser)));
    if let Some(browser) = reused {
        touch_pool();
        ensure_reaper();
        return Ok(browser);
    }
    let _guard = launch_lock().lock().await;
    let reused = pool_cell()
        .lock()
        .ok()
        .and_then(|guard| guard.as_ref().map(|state| Arc::clone(&state.browser)));
    if let Some(browser) = reused {
        touch_pool();
        ensure_reaper();
        return Ok(browser);
    }
    let (child, browser, handler) = launch_browser().await?;
    let browser = Arc::new(browser);
    if let Ok(mut guard) = pool_cell().lock() {
        *guard = Some(PoolState {
            child,
            browser: Arc::clone(&browser),
            handler,
            last_used: Instant::now(),
        });
    }
    ensure_reaper();
    Ok(browser)
}

fn touch_pool() {
    if let Ok(mut guard) = pool_cell().lock() {
        if let Some(state) = guard.as_mut() {
            state.last_used = Instant::now();
        }
    }
}

fn profile_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("AI00_X_CDP_BROWSER_PROFILE") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir.trim());
        }
    }
    dirs::data_local_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("Ai00-X")
        .join("browser-cdp-profile")
}

async fn launch_browser() -> Result<(tokio::process::Child, Browser, tokio::task::JoinHandle<()>)> {
    use std::process::Stdio;

    let exe = detect_browser()?;
    let headless = std::env::var("AI00_X_CDP_BROWSER_HEADLESS")
        .map(|value| value.trim() == "1" || value.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let user_data_dir = profile_dir();
    std::fs::create_dir_all(&user_data_dir)
        .map_err(|e| BrowserCdpError::Unavailable(format!("create profile dir: {e}")))?;
    // 独立 profile：不指定时 Edge/Chrome 会把启动请求转交给正在运行的实例然后自己退出。
    let debug_port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")
            .map_err(|e| BrowserCdpError::Unavailable(format!("bind probe port: {e}")))?;
        listener
            .local_addr()
            .map_err(|e| BrowserCdpError::Unavailable(e.to_string()))?
            .port()
    };
    let mut command = tokio::process::Command::new(&exe);
    command
        .args([
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--window-size=1280,900",
        ])
        .arg(format!("--remote-debugging-port={debug_port}"))
        .arg(format!("--user-data-dir={}", user_data_dir.display()))
        .arg("about:blank")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    if headless {
        command.args(["--headless=new", "--disable-gpu"]);
    }
    let mut child = command
        .spawn()
        .map_err(|e| BrowserCdpError::Unavailable(format!("spawn {}: {e}", exe.display())))?;
    bind_to_kill_on_close_job(&child);
    log::info!(
        "[browser-cdp] launching {} (headless={headless}, port={debug_port})",
        exe.display()
    );

    let version_url = format!("http://127.0.0.1:{debug_port}/json/version");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(1))
        .build()
        .map_err(|e| BrowserCdpError::Unavailable(format!("http client: {e}")))?;
    let deadline = Instant::now() + LAUNCH_TIMEOUT;
    let ws_url = loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(BrowserCdpError::Unavailable(format!(
                "browser exited early: {status}（常见原因：profile 目录被占用或参数不兼容）"
            )));
        }
        if Instant::now() > deadline {
            let _ = child.start_kill();
            return Err(BrowserCdpError::Unavailable(
                "devtools endpoint timeout".to_string(),
            ));
        }
        if let Ok(response) = client.get(&version_url).send().await {
            if response.status().is_success() {
                if let Ok(value) = response.json::<serde_json::Value>().await {
                    if let Some(ws) = value["webSocketDebuggerUrl"].as_str() {
                        break ws.to_string();
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    };

    let (browser, mut handler) = Browser::connect(ws_url)
        .await
        .map_err(|e| BrowserCdpError::Unavailable(format!("cdp connect: {e}")))?;
    let task = tokio::spawn(async move {
        // CDP 事件泵：必须持续消费，否则连接阻塞。
        while let Some(_event) = handler.next().await {}
    });
    Ok((child, browser, task))
}

/// Windows：把浏览器绑进 kill-on-close Job，主进程被强杀时内核回收整棵树。
#[cfg(windows)]
fn bind_to_kill_on_close_job(child: &tokio::process::Child) {
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    static JOB: OnceLock<isize> = OnceLock::new();
    let job = *JOB.get_or_init(|| unsafe {
        let job = match CreateJobObjectW(None, PCWSTR::null()) {
            Ok(handle) => handle,
            Err(e) => {
                log::warn!("[browser-cdp] CreateJobObjectW failed: {e}");
                return 0;
            }
        };
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if let Err(e) = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION as *const core::ffi::c_void,
            core::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ) {
            log::warn!("[browser-cdp] SetInformationJobObject failed: {e}");
        }
        job.0 as isize
    });
    if job == 0 {
        return;
    }
    if let Some(handle) = child.raw_handle() {
        unsafe {
            match AssignProcessToJobObject(HANDLE(job as *mut _), HANDLE(handle)) {
                Ok(()) => log::info!("[browser-cdp] browser bound to kill-on-close job"),
                Err(e) => log::warn!("[browser-cdp] AssignProcessToJobObject failed: {e}"),
            }
        }
    }
}

#[cfg(not(windows))]
fn bind_to_kill_on_close_job(_child: &tokio::process::Child) {}

fn ensure_reaper() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(REAP_INTERVAL).await;
                reap_idle_sessions();
                let expired = {
                    let Ok(guard) = pool_cell().lock() else {
                        continue;
                    };
                    match guard.as_ref() {
                        Some(state) => state.last_used.elapsed() > BROWSER_IDLE,
                        None => false,
                    }
                };
                if expired {
                    if let Ok(mut guard) = pool_cell().lock() {
                        if let Some(mut state) = guard.take() {
                            state.handler.abort();
                            let _ = state.child.start_kill();
                            log::info!("[browser-cdp] idle shutdown");
                        }
                    }
                }
            }
        });
    });
}

fn reap_idle_sessions() {
    let stale: Vec<Page> = {
        let Ok(mut guard) = sessions().lock() else {
            return;
        };
        let stale_ids: Vec<String> = guard
            .iter()
            .filter(|(_, state)| state.last_used.elapsed() > SESSION_IDLE)
            .map(|(id, _)| id.clone())
            .collect();
        stale_ids
            .into_iter()
            .filter_map(|id| guard.remove(&id).map(|state| state.page))
            .collect()
    };
    for page in stale {
        tokio::spawn(async move {
            let _ = page.close().await;
        });
    }
}

/// 探测系统 Edge/Chrome/Chromium（`AI00_X_CDP_BROWSER` 优先，其次 `AI00_X_HEADLESS_BROWSER`）。
fn detect_browser() -> Result<PathBuf> {
    for key in ["AI00_X_CDP_BROWSER", "AI00_X_HEADLESS_BROWSER"] {
        if let Ok(value) = std::env::var(key) {
            if !value.trim().is_empty() {
                let path = PathBuf::from(value.trim());
                if path.exists() {
                    return Ok(path);
                }
                return Err(BrowserCdpError::Unavailable(format!(
                    "{key} 指向的浏览器不存在: {}",
                    path.display()
                )));
            }
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if cfg!(windows) {
        let program_files =
            std::env::var("ProgramFiles").unwrap_or_else(|_| r"C:\Program Files".into());
        let program_files_x86 =
            std::env::var("ProgramFiles(x86)").unwrap_or_else(|_| r"C:\Program Files (x86)".into());
        let local = std::env::var("LOCALAPPDATA").unwrap_or_default();
        for base in [program_files_x86, program_files, local] {
            if base.is_empty() {
                continue;
            }
            candidates.push(PathBuf::from(&base).join(r"Microsoft\Edge\Application\msedge.exe"));
            candidates.push(PathBuf::from(&base).join(r"Google\Chrome\Application\chrome.exe"));
        }
    } else if cfg!(target_os = "macos") {
        candidates.push(PathBuf::from(
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        ));
        candidates.push(PathBuf::from(
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ));
        candidates.push(PathBuf::from(
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ));
    } else {
        for name in [
            "chromium",
            "chromium-browser",
            "google-chrome",
            "google-chrome-stable",
            "microsoft-edge",
        ] {
            candidates.push(PathBuf::from("/usr/bin").join(name));
            candidates.push(PathBuf::from("/usr/local/bin").join(name));
        }
    }
    for candidate in &candidates {
        if candidate.exists() {
            return Ok(candidate.clone());
        }
    }
    Err(BrowserCdpError::Unavailable(
        "未找到可用的 Edge/Chrome/Chromium；可设置 AI00_X_CDP_BROWSER 指定浏览器路径".to_string(),
    ))
}

// ---------------------------------------------------------------------------
// 会话操作
// ---------------------------------------------------------------------------

async fn page_for(session: &str) -> Result<Page> {
    if session.trim().is_empty() {
        return Err(BrowserCdpError::InvalidArgument(
            "session is required".to_string(),
        ));
    }
    let existing = sessions()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(session)
        .map(|state| state.page.clone());
    if let Some(page) = existing {
        touch_session(session);
        return Ok(page);
    }
    emit(session, "launching", "正在启动受控浏览器…", Some(10));
    let browser = ensure_browser().await?;
    let page = browser.new_page("about:blank").await.map_err(|e| {
        mark_unhealthy();
        BrowserCdpError::Operation(format!("new page: {e}"))
    })?;
    sessions().lock().unwrap_or_else(|e| e.into_inner()).insert(
        session.to_string(),
        SessionState {
            page: page.clone(),
            last_used: Instant::now(),
            refs: HashMap::new(),
            revision: 0,
            last_snapshot: None,
            pending_storage: HashMap::new(),
        },
    );
    // P3.4：首次开页面时按绑定自动恢复话题状态（干净会话不恢复）。
    let binding = STATE_BINDINGS.get().and_then(|cell| {
        cell.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(session)
            .cloned()
    });
    if let Some((key, clean)) = binding {
        if !clean {
            let loader = STATE_LOADER
                .get()
                .and_then(|cell| cell.lock().unwrap_or_else(|e| e.into_inner()).clone());
            if let Some(loader) = loader {
                if let Some(state) = loader(&key) {
                    if let Err(error) = apply_state(session, &page, &state).await {
                        log::warn!("[browser-cdp] state restore skipped: {error}");
                    } else {
                        log::info!("[browser-cdp] state restored for session");
                    }
                }
            }
        }
    }
    Ok(page)
}

fn touch_session(session: &str) {
    if let Ok(mut guard) = sessions().lock() {
        if let Some(state) = guard.get_mut(session) {
            state.last_used = Instant::now();
        }
    }
}

/// 导航即失效：清空 ref 缓存并抬版本号，模型必须重新快照。
fn invalidate_refs(session: &str) {
    if let Ok(mut guard) = sessions().lock() {
        if let Some(state) = guard.get_mut(session) {
            state.refs.clear();
            state.revision += 1;
            state.last_snapshot = None;
        }
    }
}

/// 关闭一个会话的页面（会话结束或换窗口时调用；不存在时是 no-op）。
pub async fn close_session(session: &str) -> Result<()> {
    let page = sessions()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(session)
        .map(|state| state.page);
    if let Some(page) = page {
        page.close()
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("close page: {e}")))?;
    }
    Ok(())
}

fn validate_url(url: &str) -> Result<String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(BrowserCdpError::InvalidArgument("url is required".into()));
    }
    let parsed = reqwest::Url::parse(trimmed)
        .map_err(|e| BrowserCdpError::InvalidArgument(format!("invalid url: {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(BrowserCdpError::InvalidArgument(format!(
            "only http/https urls are allowed: {trimmed}"
        )));
    }
    Ok(parsed.to_string())
}

/// 把 `@e12` 形式的快照 ref 转成属性选择器；其余按 CSS 选择器处理。
fn selector_for(target: &str) -> Result<String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(BrowserCdpError::InvalidArgument(
            "target is required".into(),
        ));
    }
    if let Some(rest) = trimmed.strip_prefix('@') {
        if rest.is_empty()
            || !rest
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(BrowserCdpError::InvalidArgument(format!(
                "invalid ref: {trimmed}"
            )));
        }
        return Ok(format!("[data-ai00-ref=\"{trimmed}\"]"));
    }
    Ok(trimmed.to_string())
}

/// 导航并等待页面就绪。
pub async fn navigate(session: &str, url: &str, wait_until: WaitUntil) -> Result<NavigationResult> {
    let target = validate_url(url)?;
    let page = page_for(session).await?;
    let started = Instant::now();
    emit(
        session,
        "navigating",
        format!("正在打开 {target}"),
        Some(20),
    );
    let result = tokio::time::timeout(NAV_TIMEOUT, async {
        page.goto(target.as_str())
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("goto: {e}")))?;
        emit(session, "connected", "已连接，正在加载页面…", Some(50));
        page.wait_for_navigation()
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("wait_for_navigation: {e}")))?;
        emit(session, "loading", "页面已加载，正在稳定…", Some(80));
        // networkidle 没有事件可等：统一静置一小段时间让 hydration 落定。
        let settle = match wait_until {
            WaitUntil::NetworkIdle => Duration::from_millis(1200),
            _ => Duration::from_millis(400),
        };
        tokio::time::sleep(settle).await;
        let url = page
            .url()
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("url: {e}")))?
            .unwrap_or_else(|| target.clone());
        let title = page
            .get_title()
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("title: {e}")))?
            .unwrap_or_default();
        Ok::<NavigationResult, BrowserCdpError>(NavigationResult {
            url,
            title,
            duration_ms: started.elapsed().as_millis() as u64,
        })
    })
    .await;
    match result {
        Ok(Ok(value)) => {
            // 导航后旧 ref 一律失效；顺带把该 origin 的待注入 localStorage 写进去（P3.4）。
            invalidate_refs(session);
            apply_pending_storage(session, &page).await;
            emit(session, "complete", "页面就绪", Some(100));
            Ok(value)
        }
        Ok(Err(error)) => {
            emit(session, "failed", error.to_string(), None);
            Err(error)
        }
        Err(_) => {
            mark_unhealthy();
            emit(session, "failed", "导航超时", None);
            Err(BrowserCdpError::Timeout(format!("navigate {target}")))
        }
    }
}

/// 读取页面可交互元素与可见正文（打 ref，供后续 click/fill 定位）。
///
/// `since_revision` 传入调用方手上那份快照的版本号：页面完全没变时只回
/// `unchanged=true`（不重发整份元素与正文），省掉一次全量上下文。
pub async fn snapshot(
    session: &str,
    scope: Option<&str>,
    since_revision: Option<u64>,
) -> Result<Snapshot> {
    let page = page_for(session).await?;
    let call = CallFunctionOnParams::builder()
        .function_declaration(SNAPSHOT_FN)
        .argument(
            CallArgument::builder()
                .value(serde_json::json!(scope
                    .map(str::trim)
                    .filter(|s| !s.is_empty())))
                .build(),
        )
        .build()
        .map_err(|e| BrowserCdpError::Operation(format!("snapshot params: {e}")))?;
    let result = tokio::time::timeout(ACTION_TIMEOUT, async {
        let raw = page
            .evaluate_function(call)
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("snapshot: {e}")))?
            .into_value::<serde_json::Value>()
            .map_err(|e| BrowserCdpError::Operation(format!("snapshot value: {e}")))?;
        if let Some(error) = raw.get("error").and_then(|v| v.as_str()) {
            return Err(BrowserCdpError::ElementNotFound(error.to_string()));
        }
        let elements: Vec<SnapshotElement> = serde_json::from_value(
            raw.get("elements")
                .cloned()
                .unwrap_or(serde_json::Value::Null),
        )
        .map_err(|e| BrowserCdpError::Operation(format!("snapshot elements: {e}")))?;
        let text = raw
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let truncated = raw
            .get("truncated")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let url = page.url().await.ok().flatten().unwrap_or_default();
        let title = page.get_title().await.ok().flatten().unwrap_or_default();
        // ref 缓存 + 未变化判定：与上一份快照逐项比对，一致就只回 unchanged。
        let (revision, unchanged) = {
            let mut guard = sessions().lock().unwrap_or_else(|e| e.into_inner());
            let Some(state) = guard.get_mut(session) else {
                return Err(BrowserCdpError::NoSession(session.to_string()));
            };
            let unchanged = matches!(
                (since_revision, state.last_snapshot.as_ref()),
                (Some(since), Some((previous_revision, previous_elements, previous_text)))
                    if since == *previous_revision
                        && previous_elements.len() == elements.len()
                        && previous_text == &text
                        && previous_elements.iter().zip(elements.iter()).all(|(a, b)| {
                            a.reference == b.reference && a.selector == b.selector && a.text == b.text
                        })
            );
            state.refs = elements
                .iter()
                .map(|element| {
                    (
                        element.reference.clone(),
                        RefEntry {
                            selector: element.selector.clone(),
                            role: element.role.clone(),
                            name: element.text.clone(),
                        },
                    )
                })
                .collect();
            state.revision += 1;
            state.last_snapshot = Some((state.revision, elements.clone(), text.clone()));
            (state.revision, unchanged)
        };
        Ok::<Snapshot, BrowserCdpError>(Snapshot {
            url,
            title,
            text: if unchanged { String::new() } else { text },
            elements: if unchanged { Vec::new() } else { elements },
            truncated,
            revision,
            unchanged,
        })
    })
    .await;
    match result {
        Ok(value) => value,
        Err(_) => Err(BrowserCdpError::Timeout("snapshot".to_string())),
    }
}

/// 定位元素：先按快照属性，属性被重渲染抹掉时回退到缓存的稳定 CSS 路径。
async fn element_for(session: &str, page: &Page, target: &str) -> Result<chromiumoxide::Element> {
    let selector = selector_for(target)?;
    if let Ok(element) = page.find_element(selector.as_str()).await {
        return Ok(element);
    }
    if target.trim().starts_with('@') {
        let cached = sessions()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(session)
            .and_then(|state| state.refs.get(target.trim()).cloned());
        if let Some(entry) = cached {
            if !entry.selector.is_empty() {
                if let Ok(element) = page.find_element(entry.selector.as_str()).await {
                    return Ok(element);
                }
            }
            // 陈旧保护：ref 命中缓存但页面已变，提示模型重新快照而不是盲点。
            return Err(BrowserCdpError::ElementNotFound(format!(
                "{target}（{}「{}」）已失效（页面已变化），请先重新 browser_snapshot",
                entry.role.unwrap_or_else(|| "元素".to_string()),
                entry.name
            )));
        }
        return Err(BrowserCdpError::ElementNotFound(format!(
            "{target} 不在最近一次快照里，请先 browser_snapshot"
        )));
    }
    Err(BrowserCdpError::ElementNotFound(target.to_string()))
}

/// 点击一个元素（ref 或 CSS 选择器）。
pub async fn click(session: &str, target: &str) -> Result<ActionResult> {
    let page = page_for(session).await?;
    let started = Instant::now();
    emit(session, "acting", format!("正在点击 {target}"), Some(40));
    let result = tokio::time::timeout(ACTION_TIMEOUT, async {
        let element = element_for(session, &page, target).await?;
        element
            .scroll_into_view()
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("scroll_into_view: {e}")))?;
        element
            .click()
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("click: {e}")))?;
        let text = element.inner_text().await.ok().flatten();
        Ok::<ActionResult, BrowserCdpError>(ActionResult {
            target: target.to_string(),
            text,
            duration_ms: started.elapsed().as_millis() as u64,
        })
    })
    .await;
    match result {
        Ok(value) => value,
        Err(_) => Err(BrowserCdpError::Timeout(format!("click {target}"))),
    }
}

/// 清空并输入文本（ref 或 CSS 选择器）。
pub async fn fill(session: &str, target: &str, text: &str) -> Result<ActionResult> {
    let page = page_for(session).await?;
    let started = Instant::now();
    emit(session, "acting", format!("正在输入到 {target}"), Some(40));
    let result = tokio::time::timeout(ACTION_TIMEOUT, async {
        let element = element_for(session, &page, target).await?;
        element
            .scroll_into_view()
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("scroll_into_view: {e}")))?;
        element
            .focus()
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("focus: {e}")))?;
        element
            .call_js_fn(CLEAR_FN, false)
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("clear: {e}")))?;
        element
            .type_str(text)
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("type: {e}")))?;
        Ok::<ActionResult, BrowserCdpError>(ActionResult {
            target: target.to_string(),
            text: Some(text.to_string()),
            duration_ms: started.elapsed().as_millis() as u64,
        })
    })
    .await;
    match result {
        Ok(value) => value,
        Err(_) => Err(BrowserCdpError::Timeout(format!("fill {target}"))),
    }
}

/// 在页面里求值一段 JS 表达式，返回 JSON 字符串（上限 20 KB）。
pub async fn eval(session: &str, expression: &str) -> Result<EvalResult> {
    let trimmed = expression.trim();
    if trimmed.is_empty() {
        return Err(BrowserCdpError::InvalidArgument(
            "expression is required".into(),
        ));
    }
    let page = page_for(session).await?;
    let started = Instant::now();
    emit(session, "acting", "正在执行脚本…", Some(40));
    let params = EvaluateParams::builder()
        .expression(trimmed.to_string())
        .return_by_value(true)
        .build()
        .map_err(|e| BrowserCdpError::Operation(format!("eval params: {e}")))?;
    let value = tokio::time::timeout(ACTION_TIMEOUT, page.evaluate(params))
        .await
        .map_err(|_| BrowserCdpError::Timeout("eval".to_string()))?
        .map_err(|e| BrowserCdpError::Operation(format!("eval: {e}")))?
        .into_value::<serde_json::Value>()
        .unwrap_or(serde_json::Value::Null);
    let mut text = serde_json::to_string(&value).unwrap_or_else(|_| "null".to_string());
    if text.len() > 20_000 {
        text.truncate(20_000);
        text.push_str("…(truncated)");
    }
    Ok(EvalResult {
        value: text,
        duration_ms: started.elapsed().as_millis() as u64,
    })
}

/// 截图落盘（返回路径，模型与验收都按路径引用，不把 base64 塞进上下文）。
///
/// `annotate=true` 时先在页面里画一层 `@eN` 标签再截，截完立即移除。
pub async fn screenshot(
    session: &str,
    full_page: bool,
    annotate: bool,
    dir: &Path,
) -> Result<ScreenshotResult> {
    let page = page_for(session).await?;
    std::fs::create_dir_all(dir)
        .map_err(|e| BrowserCdpError::Operation(format!("create screenshot dir: {e}")))?;
    let path = dir.join(format!(
        "browser-cdp-{}-{}.png",
        sanitize(session),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|value| value.as_millis())
            .unwrap_or_default()
    ));
    emit(session, "capturing", "正在截图…", Some(60));
    if annotate {
        let call = CallFunctionOnParams::builder()
            .function_declaration(ANNOTATE_FN)
            .build()
            .map_err(|e| BrowserCdpError::Operation(format!("annotate params: {e}")))?;
        let _ = page.evaluate_function(call).await;
    }
    let params = ScreenshotParams::builder()
        .format(CaptureScreenshotFormat::Png)
        .full_page(full_page)
        .build();
    let bytes = tokio::time::timeout(ACTION_TIMEOUT, page.screenshot(params))
        .await
        .map_err(|_| BrowserCdpError::Timeout("screenshot".to_string()))?
        .map_err(|e| BrowserCdpError::Operation(format!("screenshot: {e}")))?;
    if annotate {
        let call = CallFunctionOnParams::builder()
            .function_declaration(UNANNOTATE_FN)
            .build()
            .map_err(|e| BrowserCdpError::Operation(format!("annotate params: {e}")))?;
        let _ = page.evaluate_function(call).await;
    }
    std::fs::write(&path, &bytes)
        .map_err(|e| BrowserCdpError::Operation(format!("write screenshot: {e}")))?;
    Ok(ScreenshotResult {
        path: path.to_string_lossy().to_string(),
        bytes: bytes.len(),
        annotated: annotate,
    })
}

/// 导出当前会话状态（cookie + localStorage），供宿主按话题加密落盘。
pub async fn export_state(session: &str) -> Result<BrowserState> {
    let page = page_for(session).await?;
    let cookies = page
        .get_cookies()
        .await
        .map_err(|e| BrowserCdpError::Operation(format!("get cookies: {e}")))?
        .into_iter()
        .filter_map(|cookie| serde_json::to_value(cookie).ok())
        .collect::<Vec<_>>();
    let call = CallFunctionOnParams::builder()
        .function_declaration(READ_STORAGE_FN)
        .build()
        .map_err(|e| BrowserCdpError::Operation(format!("storage params: {e}")))?;
    let raw = page
        .evaluate_function(call)
        .await
        .map_err(|e| BrowserCdpError::Operation(format!("read storage: {e}")))?
        .into_value::<serde_json::Value>()
        .unwrap_or(serde_json::Value::Null);
    let origin = raw
        .get("origin")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    let entries = raw
        .get("entries")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let pair = item.as_array()?;
                    Some((
                        pair.first()?.as_str()?.to_string(),
                        pair.get(1)?.as_str().unwrap_or_default().to_string(),
                    ))
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let mut local_storage = HashMap::new();
    if !origin.is_empty() && !entries.is_empty() {
        local_storage.insert(origin, entries);
    }
    Ok(BrowserState {
        cookies,
        local_storage,
    })
}

/// 注入状态：cookie 立即生效，localStorage 在导航到对应 origin 后写入。
pub async fn import_state(session: &str, state: &BrowserState) -> Result<()> {
    let page = page_for(session).await?;
    apply_state(session, &page, state).await
}

/// 把状态写进已打开的页面（cookie 立即生效，localStorage 记为待注入）。
async fn apply_state(session: &str, page: &Page, state: &BrowserState) -> Result<()> {
    let mut params = Vec::new();
    for cookie in &state.cookies {
        let Some(name) = cookie.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(value) = cookie.get("value").and_then(|v| v.as_str()) else {
            continue;
        };
        let mut param = CookieParam::new(name, value);
        if let Some(domain) = cookie.get("domain").and_then(|v| v.as_str()) {
            param.domain = Some(domain.to_string());
        }
        if let Some(path) = cookie.get("path").and_then(|v| v.as_str()) {
            param.path = Some(path.to_string());
        }
        if let Some(secure) = cookie.get("secure").and_then(|v| v.as_bool()) {
            param.secure = Some(secure);
        }
        if let Some(http_only) = cookie.get("httpOnly").and_then(|v| v.as_bool()) {
            param.http_only = Some(http_only);
        }
        params.push(param);
    }
    if !params.is_empty() {
        page.set_cookies(params)
            .await
            .map_err(|e| BrowserCdpError::Operation(format!("set cookies: {e}")))?;
    }
    if let Ok(mut guard) = sessions().lock() {
        if let Some(state_ref) = guard.get_mut(session) {
            state_ref.pending_storage = state.local_storage.clone();
        }
    }
    apply_pending_storage(session, page).await;
    Ok(())
}

/// 把当前 origin 的待注入 localStorage 写进页面（没有待注入项时直接返回）。
async fn apply_pending_storage(session: &str, page: &Page) {
    let pending = {
        let Ok(mut guard) = sessions().lock() else {
            return;
        };
        let Some(state) = guard.get_mut(session) else {
            return;
        };
        if state.pending_storage.is_empty() {
            return;
        }
        state.pending_storage.clone()
    };
    for (origin, entries) in pending {
        let call = CallFunctionOnParams::builder()
            .function_declaration(WRITE_STORAGE_FN)
            .argument(
                CallArgument::builder()
                    .value(serde_json::json!({ "origin": origin, "entries": entries }))
                    .build(),
            )
            .build();
        let Ok(call) = call else { continue };
        if page.evaluate_function(call).await.is_ok() {
            if let Ok(mut guard) = sessions().lock() {
                if let Some(state) = guard.get_mut(session) {
                    state.pending_storage.remove(&origin);
                }
            }
        }
    }
}

fn sanitize(value: &str) -> String {
    value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ref_targets_become_attribute_selectors() {
        assert_eq!(
            selector_for("@e12").expect("ref"),
            "[data-ai00-ref=\"@e12\"]"
        );
        assert_eq!(selector_for("#submit").expect("css"), "#submit");
        assert!(selector_for("@e1\"]").is_err());
        assert!(selector_for("  ").is_err());
    }

    #[test]
    fn only_http_urls_are_accepted() {
        assert!(validate_url("https://example.com").is_ok());
        assert!(validate_url("http://example.com").is_ok());
        assert!(validate_url("file:///C:/Windows").is_err());
        assert!(validate_url("javascript:alert(1)").is_err());
        assert!(validate_url("   ").is_err());
    }

    #[test]
    fn session_ids_are_sanitized_for_file_names() {
        assert_eq!(sanitize("sess/../1"), "sess____1");
    }
}
