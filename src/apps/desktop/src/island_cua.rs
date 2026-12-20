//! 岛内 Computer Use 上下文采集：前台窗口、进程与截图。
//!
//! 只做「把用户所指的窗口固化下来」这一件事：窗口句柄、标题、进程、屏幕矩形
//! 和一张 PNG。真正的观察/定位/操作由岛内 CUA 会话里的 Cua Driver MCP 完成。
//! 前台窗口属于 Ai00-X 自身（例如用户刚点了岛）时，沿 Z 序找下一个可见窗口，
//! 避免把岛自己的界面当成操作目标。

use std::path::PathBuf;

use serde::Serialize;

/// 采集到的前台窗口上下文。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowContext {
    /// 十六进制 HWND，供 CUA 工具或排障核对。
    pub window_id: String,
    pub title: String,
    pub class_name: String,
    pub process_name: String,
    pub process_id: u32,
    pub rect: WindowRect,
    /// 截图绝对路径；采集失败时缺省，执行器可自行调用 Screenshot。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screenshot_path: Option<String>,
}

/// 供岛上窗口选择器使用的窗口摘要。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowBrief {
    pub window_id: String,
    pub title: String,
    pub process_name: String,
    pub class_name: String,
    pub rect: WindowRect,
}

/// 窗口屏幕矩形（物理像素）。
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WindowRect {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

impl WindowRect {
    fn from_raw(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            width: (right - left).max(0),
            height: (bottom - top).max(0),
        }
    }
}

/// 上下文采集失败的结构化错误；前端按 `kind` 分支处理。
///
/// `screenshotUnavailable` = 窗口在但截不到图（会话不该盲跑）；
/// `windowUnavailable` = 目标窗口本身不可用（已关闭 / 最小化 / 不可作为目标）；
/// `other` = 其余失败（参数、平台不支持等）。
#[derive(Debug, Clone, Serialize, thiserror::Error)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum CaptureError {
    #[error("screenshot unavailable: {reason}")]
    ScreenshotUnavailable { reason: String },
    #[error("window unavailable: {reason}")]
    WindowUnavailable { reason: String },
    #[error("capture failed: {reason}")]
    Other { reason: String },
}

impl From<String> for CaptureError {
    fn from(reason: String) -> Self {
        CaptureError::Other { reason }
    }
}

impl From<&str> for CaptureError {
    fn from(reason: &str) -> Self {
        CaptureError::Other {
            reason: reason.to_string(),
        }
    }
}

/// 采集当前前台窗口；窗口属于本应用时优先用「最后一次非本应用前台窗口」。
pub fn capture_foreground() -> Result<WindowContext, CaptureError> {
    #[cfg(windows)]
    {
        windows_impl::capture()
    }
    #[cfg(not(windows))]
    {
        Err(CaptureError::Other {
            reason: "Computer Use 上下文采集仅支持 Windows。".to_string(),
        })
    }
}

/// 启动前台窗口跟踪（应用启动时调用一次）。
///
/// 用户点开岛输入时前台会变成 Ai00-X 自己；只靠 GetForegroundWindow 会丢目标。
/// 后台低频记录最后一个非本应用的前台窗口，采集时优先回退到它。
pub fn start_foreground_tracker() {
    #[cfg(windows)]
    windows_impl::start_tracker();
}

/// 列出可操作窗口（Z 序，最多 30 个），供岛上「换窗口」选择。
pub fn list_windows() -> Vec<WindowBrief> {
    #[cfg(windows)]
    {
        windows_impl::list_windows()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// 按十六进制窗口 ID 重新采集上下文（用户在岛上明确指定窗口时）。
pub fn capture_window(window_id: &str) -> Result<WindowContext, CaptureError> {
    #[cfg(windows)]
    {
        windows_impl::capture_window(window_id)
    }
    #[cfg(not(windows))]
    {
        let _ = window_id;
        Err(CaptureError::Other {
            reason: "Computer Use 上下文采集仅支持 Windows。".to_string(),
        })
    }
}

/// 采集鼠标指针下的窗口（岛上「瞄准模式」：用户把鼠标移到目标窗口后确认）。
pub fn capture_at_cursor() -> Result<WindowContext, CaptureError> {
    #[cfg(windows)]
    {
        windows_impl::capture_at_cursor()
    }
    #[cfg(not(windows))]
    {
        Err(CaptureError::Other {
            reason: "Computer Use 上下文采集仅支持 Windows。".to_string(),
        })
    }
}

/// Chrome 控制类确定性技能直连结果（原生 UIA 读标签页 + 前台快捷键 + 状态变化独立核验）。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DirectControlResult {
    /// 是否已实际发送控制动作（false = 前置检查失败、界面未改变，可安全回退普通会话链路）。
    pub acted: bool,
    /// 动作执行后独立 UIA 状态变化核验是否通过。
    pub ok: bool,
    /// 与 `window_cli` 兼容的紧凑回执（含切换前后或标签页数量变化），供技能验证器再次核验。
    pub receipt: String,
    /// 未通过/失败原因（成功为空字符串）。
    pub reason: String,
}

#[cfg(windows)]
fn parse_window_handle(window_id: &str) -> Result<windows::Win32::Foundation::HWND, String> {
    use windows::Win32::Foundation::HWND;

    let trimmed = window_id
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    let raw = usize::from_str_radix(trimmed, 16).map_err(|_| "窗口 ID 格式不正确".to_string())?;
    if raw == 0 {
        return Err("窗口 ID 为空".to_string());
    }
    Ok(HWND(raw as *mut std::ffi::c_void))
}

/// 读取目标 Chrome 窗口的 TabItem 列表（顺序即标签栏顺序，第二项为选中态）。
#[cfg(windows)]
fn read_chrome_tabs(
    root: &uiautomation::UIElement,
    automation: &uiautomation::UIAutomation,
) -> Result<Vec<(String, bool)>, String> {
    use uiautomation::patterns::UISelectionItemPattern;
    use uiautomation::types::{ControlType, TreeScope, UIProperty};
    use uiautomation::variants::Variant;

    let condition = automation
        .create_property_condition(
            UIProperty::ControlType,
            Variant::from(ControlType::TabItem as i32),
            None,
        )
        .map_err(|error| format!("创建标签页 UIA 条件失败：{error}"))?;
    let elements = root
        .find_all(TreeScope::Descendants, &condition)
        .map_err(|error| format!("遍历 Chrome 标签页控件失败：{error}"))?;
    let mut tabs = Vec::new();
    for element in elements {
        let selected = element
            .get_pattern::<UISelectionItemPattern>()
            .ok()
            .and_then(|pattern| pattern.is_selected().ok())
            .unwrap_or(false);
        let title = element
            .get_name()
            .unwrap_or_default()
            .trim()
            .replace(['\r', '\n'], " ");
        tabs.push((title, selected));
    }
    Ok(tabs)
}

/// 确定性只读技能直连（Chrome 标签页列表）：原生 UIA 读取全部标签标题，
/// 返回与 `window_cli inspect` 兼容的「Chrome 标签页数量：N + 标题行」回执。
#[cfg(windows)]
pub fn direct_chrome_inspect(window_id: &str) -> Result<String, String> {
    use std::time::Duration;

    use uiautomation::types::Handle;
    use uiautomation::UIAutomation;

    let hwnd = parse_window_handle(window_id)?;
    let automation =
        UIAutomation::new().map_err(|error| format!("UI Automation 初始化失败：{error}"))?;
    let root = automation
        .element_from_handle(Handle::from(hwnd))
        .map_err(|error| format!("读取目标窗口 UIA 失败：{error}"))?;
    let mut tabs: Vec<(String, bool)> = Vec::new();
    for attempt in 0..4 {
        tabs = read_chrome_tabs(&root, &automation)?;
        if !tabs.is_empty() {
            break;
        }
        if attempt < 3 {
            std::thread::sleep(Duration::from_millis(150));
        }
    }
    if tabs.is_empty() {
        return Err("未读到 Chrome 标签页（UIA 尚未就绪）".to_string());
    }
    let lines: Vec<String> = tabs
        .iter()
        .map(|(name, _)| {
            if name.is_empty() {
                "（无标题）".to_string()
            } else {
                let chars: Vec<char> = name.chars().collect();
                if chars.len() > 80 {
                    format!("{}…", chars.into_iter().take(80).collect::<String>())
                } else {
                    name.clone()
                }
            }
        })
        .collect();
    Ok(format!(
        "Chrome 标签页数量：{}\n{}",
        lines.len(),
        lines.join("\n")
    ))
}

#[cfg(not(windows))]
pub fn direct_chrome_inspect(_window_id: &str) -> Result<String, String> {
    Err("当前平台不支持原生 UIA Chrome 标签页读取".to_string())
}

/// 查找记事本窗口中支持 ValuePattern 的 Document 控件。
#[cfg(windows)]
fn notepad_document_patterns(
    root: &uiautomation::UIElement,
    automation: &uiautomation::UIAutomation,
) -> Result<Vec<uiautomation::patterns::UIValuePattern>, String> {
    use uiautomation::patterns::UIValuePattern;
    use uiautomation::types::{ControlType, TreeScope, UIProperty};
    use uiautomation::variants::Variant;

    let condition = automation
        .create_property_condition(
            UIProperty::ControlType,
            Variant::from(ControlType::Document as i32),
            None,
        )
        .map_err(|error| format!("创建文档控件 UIA 条件失败：{error}"))?;
    let elements = root
        .find_all(TreeScope::Descendants, &condition)
        .map_err(|error| format!("遍历记事本控件失败：{error}"))?;
    let mut patterns = Vec::new();
    for element in elements {
        let Ok(pattern) = element.get_pattern::<UIValuePattern>() else {
            continue;
        };
        if pattern.get_value().is_ok() {
            patterns.push(pattern);
        }
    }
    Ok(patterns)
}

/// 确定性只读技能直连（记事本当前文档）：原生 UIA 读取名称匹配的 Document 控件文本，
/// 返回与 `window_cli inspect` 兼容的「记事本只读检查｜文档数量：1｜窗口标题」回执。
#[cfg(windows)]
pub fn direct_notepad_read(window_id: &str, window_title: &str) -> Result<String, String> {
    use uiautomation::types::Handle;
    use uiautomation::UIAutomation;

    let hwnd = parse_window_handle(window_id)?;
    let automation =
        UIAutomation::new().map_err(|error| format!("UI Automation 初始化失败：{error}"))?;
    let root = automation
        .element_from_handle(Handle::from(hwnd))
        .map_err(|error| format!("读取目标窗口 UIA 失败：{error}"))?;
    let mut values: Vec<String> = Vec::new();
    for pattern in notepad_document_patterns(&root, &automation)? {
        let Ok(value) = pattern.get_value() else {
            continue;
        };
        if !values.iter().any(|existing| existing == &value) {
            values.push(value);
        }
    }
    if values.is_empty() {
        return Err("未找到可读的记事本文档".to_string());
    }
    if values.len() > 1 {
        return Err(format!(
            "记事本存在 {} 个不同内容的文档控件，无法唯一确认",
            values.len()
        ));
    }
    let content = values.remove(0);
    // 与前端验证器（JS 字符串 length = UTF-16 码元数）保持一致。
    let length = content.encode_utf16().count();
    if length > 5000 {
        return Err(format!("记事本文档内容过长（{length} 字符），跳过直接核验"));
    }
    let root_title = root.get_name().unwrap_or_default();
    let title = if !root_title.trim().is_empty() {
        root_title.trim().to_string()
    } else if !window_title.trim().is_empty() {
        window_title.trim().to_string()
    } else {
        "记事本".to_string()
    };
    Ok(format!(
        "记事本只读检查｜文档数量：1｜窗口标题：{title}\n文档内容（{length} 字符）：\n{content}"
    ))
}

#[cfg(not(windows))]
pub fn direct_notepad_read(_window_id: &str, _window_title: &str) -> Result<String, String> {
    Err("当前平台不支持原生 UIA 记事本读取".to_string())
}

/// 确定性写技能直连（记事本清空文档）：前置确认唯一可写 Document 控件后，
/// 通过 UIA ValuePattern.set_value("") 清空编辑区并在限时内轮询回读为空，返回可核验回执。
/// 前置失败（acted=false）表示尚未修改文档，可安全回退普通会话链路。
#[cfg(windows)]
pub fn direct_notepad_clear(
    window_id: &str,
    window_title: &str,
) -> Result<DirectControlResult, String> {
    use std::time::{Duration, Instant};

    use uiautomation::types::Handle;
    use uiautomation::UIAutomation;

    let hwnd = parse_window_handle(window_id)?;
    let automation =
        UIAutomation::new().map_err(|error| format!("UI Automation 初始化失败：{error}"))?;
    let root = automation
        .element_from_handle(Handle::from(hwnd))
        .map_err(|error| format!("读取目标窗口 UIA 失败：{error}"))?;
    let precheck = |reason: &str| DirectControlResult {
        acted: false,
        ok: false,
        receipt: String::new(),
        reason: reason.to_string(),
    };
    let mut patterns = notepad_document_patterns(&root, &automation)?;
    if patterns.is_empty() {
        return Ok(precheck("未找到可读的记事本文档，未清空"));
    }
    if patterns.len() > 1 {
        return Ok(precheck("记事本存在多个文档控件，状态无法唯一确认，未清空"));
    }
    let pattern = patterns.remove(0);
    if pattern.get_value().is_err() {
        return Ok(precheck("读取记事本文档内容失败，未清空"));
    }
    if pattern.is_readonly().unwrap_or(false) {
        return Ok(precheck("记事本当前文档为只读，未清空"));
    }
    if let Err(error) = pattern.set_value("") {
        return Ok(precheck(&format!("清空记事本编辑区失败：{error}")));
    }
    let deadline = Instant::now() + Duration::from_millis(2000);
    let mut reason: String;
    loop {
        std::thread::sleep(Duration::from_millis(100));
        match pattern.get_value() {
            Ok(value) if value.is_empty() => {
                let root_title = root.get_name().unwrap_or_default();
                let title = if !root_title.trim().is_empty() {
                    root_title.trim().to_string()
                } else if !window_title.trim().is_empty() {
                    window_title.trim().to_string()
                } else {
                    "记事本".to_string()
                };
                return Ok(DirectControlResult {
                    acted: true,
                    ok: true,
                    receipt: format!("窗口：{title}\nDocument 内容：（空）"),
                    reason: String::new(),
                });
            }
            Ok(value) => {
                reason = format!("清空后文档仍含 {} 字符", value.encode_utf16().count());
            }
            Err(error) => reason = format!("清空后读取文档失败：{error}"),
        }
        if Instant::now() >= deadline {
            break;
        }
    }
    Ok(DirectControlResult {
        acted: true,
        ok: false,
        receipt: String::new(),
        reason,
    })
}

#[cfg(not(windows))]
pub fn direct_notepad_clear(
    _window_id: &str,
    _window_title: &str,
) -> Result<DirectControlResult, String> {
    Err("当前平台不支持原生 UIA 记事本清空".to_string())
}

/// 确定性写技能直连（记事本替换写入）：前置确认唯一可写 Document 控件与显式文本非空/不超长，
/// 通过 UIA ValuePattern.set_value(text) 写入并从限时轮询回读与期望文本一致，返回只读检查格式回执。
/// 前置失败（acted=false）表示尚未修改文档，可安全回退普通会话链路。
#[cfg(windows)]
pub fn direct_notepad_write(
    window_id: &str,
    window_title: &str,
    text: &str,
) -> Result<DirectControlResult, String> {
    use std::time::{Duration, Instant};

    use uiautomation::types::Handle;
    use uiautomation::UIAutomation;

    let precheck = |reason: &str| DirectControlResult {
        acted: false,
        ok: false,
        receipt: String::new(),
        reason: reason.to_string(),
    };
    let expected_len = text.encode_utf16().count();
    if text.trim().is_empty() {
        return Ok(precheck("缺少要写入的记事本文本，未写入"));
    }
    if expected_len > 5000 {
        return Ok(precheck(&format!(
            "要写入的记事本文本过长（{expected_len} 字符），未写入"
        )));
    }
    let hwnd = parse_window_handle(window_id)?;
    let automation =
        UIAutomation::new().map_err(|error| format!("UI Automation 初始化失败：{error}"))?;
    let root = automation
        .element_from_handle(Handle::from(hwnd))
        .map_err(|error| format!("读取目标窗口 UIA 失败：{error}"))?;
    let mut patterns = notepad_document_patterns(&root, &automation)?;
    if patterns.is_empty() {
        return Ok(precheck("未找到可写的记事本文档，未写入"));
    }
    if patterns.len() > 1 {
        return Ok(precheck("记事本存在多个文档控件，状态无法唯一确认，未写入"));
    }
    let pattern = patterns.remove(0);
    if pattern.get_value().is_err() {
        return Ok(precheck("读取记事本文档内容失败，未写入"));
    }
    if pattern.is_readonly().unwrap_or(false) {
        return Ok(precheck("记事本当前文档为只读，未写入"));
    }
    if let Err(error) = pattern.set_value(text) {
        return Ok(precheck(&format!("写入记事本编辑区失败：{error}")));
    }
    let root_title = root.get_name().unwrap_or_default();
    let title = if !root_title.trim().is_empty() {
        root_title.trim().to_string()
    } else if !window_title.trim().is_empty() {
        window_title.trim().to_string()
    } else {
        "记事本".to_string()
    };
    let expected_normalized = text.replace("\r\n", "\n");
    let deadline = Instant::now() + Duration::from_millis(2000);
    let mut reason: String;
    loop {
        std::thread::sleep(Duration::from_millis(100));
        match pattern.get_value() {
            Ok(value) if value.replace("\r\n", "\n") == expected_normalized => {
                let length = value.encode_utf16().count();
                return Ok(DirectControlResult {
                    acted: true,
                    ok: true,
                    receipt: format!(
                        "记事本只读检查｜文档数量：1｜窗口标题：{title}\n文档内容（{length} 字符）：\n{value}"
                    ),
                    reason: String::new(),
                });
            }
            Ok(value) => {
                reason = format!(
                    "写入后文档内容不符（期望 {expected_len} 字符，实际 {} 字符）",
                    value.encode_utf16().count()
                );
            }
            Err(error) => reason = format!("写入后读取文档失败：{error}"),
        }
        if Instant::now() >= deadline {
            break;
        }
    }
    Ok(DirectControlResult {
        acted: true,
        ok: false,
        receipt: String::new(),
        reason,
    })
}

#[cfg(not(windows))]
pub fn direct_notepad_write(
    _window_id: &str,
    _window_title: &str,
    _text: &str,
) -> Result<DirectControlResult, String> {
    Err("当前平台不支持原生 UIA 记事本写入".to_string())
}

/// 确定性写技能直连（记事本末尾追加）：前置确认唯一可写 Document 与追加后长度不超 5000，
/// 先读取原文，再 ValuePattern.set_value(原文 + text)，限时回读确认等于期望全文，返回带前后正文的回执。
/// 前置失败（acted=false）表示尚未修改文档，可安全回退普通会话链路。
#[cfg(windows)]
pub fn direct_notepad_append(
    window_id: &str,
    window_title: &str,
    text: &str,
) -> Result<DirectControlResult, String> {
    use std::time::{Duration, Instant};

    use uiautomation::types::Handle;
    use uiautomation::UIAutomation;

    let precheck = |reason: &str| DirectControlResult {
        acted: false,
        ok: false,
        receipt: String::new(),
        reason: reason.to_string(),
    };
    if text.is_empty() {
        return Ok(precheck("缺少要追加的记事本文本，未写入"));
    }
    let append_len = text.encode_utf16().count();
    let hwnd = parse_window_handle(window_id)?;
    let automation =
        UIAutomation::new().map_err(|error| format!("UI Automation 初始化失败：{error}"))?;
    let root = automation
        .element_from_handle(Handle::from(hwnd))
        .map_err(|error| format!("读取目标窗口 UIA 失败：{error}"))?;
    let mut patterns = notepad_document_patterns(&root, &automation)?;
    if patterns.is_empty() {
        return Ok(precheck("未找到可写的记事本文档，未追加"));
    }
    if patterns.len() > 1 {
        return Ok(precheck("记事本存在多个文档控件，状态无法唯一确认，未追加"));
    }
    let pattern = patterns.remove(0);
    let before = match pattern.get_value() {
        Ok(value) => value,
        Err(_) => return Ok(precheck("读取记事本文档内容失败，未追加")),
    };
    if pattern.is_readonly().unwrap_or(false) {
        return Ok(precheck("记事本当前文档为只读，未追加"));
    }
    let before_len = before.encode_utf16().count();
    if before_len + append_len > 5000 {
        return Ok(precheck(&format!(
            "追加后记事本文档过长（{} 字符），未追加",
            before_len + append_len
        )));
    }
    let expected = format!("{before}{text}");
    if let Err(error) = pattern.set_value(&expected) {
        return Ok(precheck(&format!("追加写入记事本编辑区失败：{error}")));
    }
    let root_title = root.get_name().unwrap_or_default();
    let title = if !root_title.trim().is_empty() {
        root_title.trim().to_string()
    } else if !window_title.trim().is_empty() {
        window_title.trim().to_string()
    } else {
        "记事本".to_string()
    };
    let expected_normalized = expected.replace("\r\n", "\n");
    let deadline = Instant::now() + Duration::from_millis(2000);
    let mut reason: String;
    loop {
        std::thread::sleep(Duration::from_millis(100));
        match pattern.get_value() {
            Ok(value) if value.replace("\r\n", "\n") == expected_normalized => {
                let after_len = value.encode_utf16().count();
                return Ok(DirectControlResult {
                    acted: true,
                    ok: true,
                    receipt: format!(
                        "记事本追加检查｜文档数量：1｜窗口标题：{title}\n追加前（{before_len} 字符）：\n{before}\n追加后（{after_len} 字符）：\n{value}"
                    ),
                    reason: String::new(),
                });
            }
            Ok(value) => {
                reason = format!(
                    "追加后文档内容不符（期望 {} 字符，实际 {} 字符）",
                    before_len + append_len,
                    value.encode_utf16().count()
                );
            }
            Err(error) => reason = format!("追加后读取文档失败：{error}"),
        }
        if Instant::now() >= deadline {
            break;
        }
    }
    Ok(DirectControlResult {
        acted: true,
        ok: false,
        receipt: String::new(),
        reason,
    })
}

#[cfg(not(windows))]
pub fn direct_notepad_append(
    _window_id: &str,
    _window_title: &str,
    _text: &str,
) -> Result<DirectControlResult, String> {
    Err("当前平台不支持原生 UIA 记事本追加".to_string())
}

/// 读取计算器窗口全部「显示为 X」结果控件的去重值（用于只读核验与清除后归零复核）。
#[cfg(windows)]
fn calculator_display_values(
    root: &uiautomation::UIElement,
    automation: &uiautomation::UIAutomation,
) -> Result<Vec<String>, String> {
    use uiautomation::types::TreeScope;

    let condition = automation
        .create_true_condition()
        .map_err(|error| format!("创建 UIA 条件失败：{error}"))?;
    let elements = root
        .find_all(TreeScope::Descendants, &condition)
        .map_err(|error| format!("遍历窗口控件失败：{error}"))?;
    let mut values: Vec<String> = Vec::new();
    for element in elements {
        let Ok(name) = element.get_name() else {
            continue;
        };
        let text = name.trim();
        let Some(rest) = text.strip_prefix("显示为") else {
            continue;
        };
        let value = rest
            .trim()
            .trim_start_matches([' ', '：', ':'])
            .trim()
            .to_string();
        if !value.is_empty() && !values.iter().any(|existing| existing == &value) {
            values.push(value);
        }
    }
    Ok(values)
}

/// 确定性只读技能直连：用原生 UIA 读取计算器结果控件，不创建生成会话、不调用模型，
/// 返回与 `window_cli inspect` 兼容的紧凑回执供确定性技能验证器独立核验。
#[cfg(windows)]
pub fn direct_calculator_read(window_id: &str, window_title: &str) -> Result<String, String> {
    use uiautomation::types::Handle;
    use uiautomation::UIAutomation;

    let hwnd = parse_window_handle(window_id)?;
    let automation =
        UIAutomation::new().map_err(|error| format!("UI Automation 初始化失败：{error}"))?;
    let root = automation
        .element_from_handle(Handle::from(hwnd))
        .map_err(|error| format!("读取目标窗口 UIA 失败：{error}"))?;
    let values = calculator_display_values(&root, &automation)?;
    if values.is_empty() {
        return Err("未找到计算器显示值控件".to_string());
    }
    if values.len() > 1 {
        return Err(format!("计算器存在多个候选显示值：{}", values.join("；")));
    }
    let title = if window_title.trim().is_empty() {
        "计算器"
    } else {
        window_title.trim()
    };
    Ok(format!(
        "【只读核验】窗口「{title}」· 数量：1 个结果控件 — 显示为 {}",
        values[0]
    ))
}

#[cfg(not(windows))]
pub fn direct_calculator_read(_window_id: &str, _window_title: &str) -> Result<String, String> {
    Err("当前平台不支持原生 UIA 直接读取".to_string())
}

/// 确定性控制技能直连（计算器清除）：前置确认唯一显示值与唯一「清除」按钮后，
/// 通过 UIA Invoke 点击清除并在限时内轮询显示值归零，返回可被验证器核验的回执。
/// 前置失败（acted=false）表示尚未点击，可安全回退普通会话链路。
#[cfg(windows)]
pub fn direct_calculator_clear(window_id: &str) -> Result<DirectControlResult, String> {
    use std::time::{Duration, Instant};

    use uiautomation::patterns::UIInvokePattern;
    use uiautomation::types::{ControlType, Handle, TreeScope, UIProperty};
    use uiautomation::variants::Variant;
    use uiautomation::UIAutomation;

    let hwnd = parse_window_handle(window_id)?;
    let automation =
        UIAutomation::new().map_err(|error| format!("UI Automation 初始化失败：{error}"))?;
    let root = automation
        .element_from_handle(Handle::from(hwnd))
        .map_err(|error| format!("读取目标窗口 UIA 失败：{error}"))?;
    let precheck = |reason: &str| DirectControlResult {
        acted: false,
        ok: false,
        receipt: String::new(),
        reason: reason.to_string(),
    };
    let before = calculator_display_values(&root, &automation)?;
    if before.is_empty() {
        return Ok(precheck("未找到计算器显示值控件，未点击清除"));
    }
    if before.len() > 1 {
        return Ok(precheck(
            "计算器存在多个候选显示值，状态无法唯一确认，未点击清除",
        ));
    }
    let type_condition = automation
        .create_property_condition(
            UIProperty::ControlType,
            Variant::from(ControlType::Button as i32),
            None,
        )
        .map_err(|error| format!("创建按钮 UIA 条件失败：{error}"))?;
    let name_condition = automation
        .create_property_condition(UIProperty::Name, Variant::from("清除"), None)
        .map_err(|error| format!("创建按钮名称条件失败：{error}"))?;
    let button_condition = automation
        .create_and_condition(type_condition, name_condition)
        .map_err(|error| format!("组合清除按钮条件失败：{error}"))?;
    let elements = root
        .find_all(TreeScope::Descendants, &button_condition)
        .map_err(|error| format!("查找清除按钮失败：{error}"))?;
    let mut buttons = Vec::new();
    for element in elements {
        buttons.push(element);
    }
    let button = match buttons.as_slice() {
        [] => return Ok(precheck("未找到名称恰为「清除」的按钮，未点击清除")),
        [only] => only,
        _ => {
            return Ok(precheck(
                "找到多个「清除」按钮，状态无法唯一确认，未点击清除",
            ))
        }
    };
    let pattern = match button.get_pattern::<UIInvokePattern>() {
        Ok(pattern) => pattern,
        Err(error) => return Ok(precheck(&format!("清除按钮不支持 UIA 调用：{error}"))),
    };
    if let Err(error) = pattern.invoke() {
        return Ok(precheck(&format!("点击清除按钮失败：{error}")));
    }
    let deadline = Instant::now() + Duration::from_millis(2000);
    let mut reason: String;
    loop {
        std::thread::sleep(Duration::from_millis(100));
        match calculator_display_values(&root, &automation) {
            Ok(values) if values.len() == 1 => {
                let value = &values[0];
                let absolute = value.trim().trim_start_matches('-');
                let zero = match absolute.split_once('.') {
                    None => absolute == "0",
                    Some((integer, fraction)) => {
                        integer == "0"
                            && !fraction.is_empty()
                            && fraction.chars().all(|ch| ch == '0')
                    }
                };
                if zero {
                    return Ok(DirectControlResult {
                        acted: true,
                        ok: true,
                        receipt: format!("已点击「清除」；显示为 {value}"),
                        reason: String::new(),
                    });
                }
                reason = format!("清除后显示值未归零（当前显示为 {value}）");
            }
            Ok(values) if values.is_empty() => {
                reason = "清除后未读到计算器显示值控件".to_string();
            }
            Ok(_) => {
                reason = "清除后出现多个候选显示值，状态无法唯一确认".to_string();
            }
            Err(error) => reason = error,
        }
        if Instant::now() >= deadline {
            break;
        }
    }
    Ok(DirectControlResult {
        acted: true,
        ok: false,
        receipt: String::new(),
        reason: if reason.is_empty() {
            "清除动作已发送，但未在限时内确认显示值归零".to_string()
        } else {
            reason
        },
    })
}

#[cfg(not(windows))]
pub fn direct_calculator_clear(_window_id: &str) -> Result<DirectControlResult, String> {
    Err("当前平台不支持原生 UIA 计算器清除".to_string())
}

/// 确定性控制技能直连（Chrome next-tab / new-tab）：
/// 前置只读 UIA 读取标签页；把目标窗口切到前台并核对前台句柄后才发送快捷键；
/// 发送后用 UIA 轮询复核标签页状态变化（选中位次 +1 / 标签数量 +1），返回紧凑回执。
/// 前置检查失败时 `acted=false`（未发送按键，可安全回退普通会话链路）。
#[cfg(windows)]
pub fn direct_chrome_control(action: &str, window_id: &str) -> Result<DirectControlResult, String> {
    use std::time::{Duration, Instant};

    use uiautomation::inputs::Keyboard;
    use uiautomation::types::Handle;
    use uiautomation::UIAutomation;
    use windows::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, GetForegroundWindow, IsIconic, IsWindow, SetForegroundWindow, ShowWindow,
        SwitchToThisWindow, SW_RESTORE,
    };

    let command = action.trim().to_ascii_lowercase();
    if command != "next-tab" && command != "new-tab" {
        return Err(format!("不支持直接执行的 Chrome 控制动作：{action}"));
    }
    let hwnd = parse_window_handle(window_id)?;
    let automation =
        UIAutomation::new().map_err(|error| format!("UI Automation 初始化失败：{error}"))?;
    let root = automation
        .element_from_handle(Handle::from(hwnd))
        .map_err(|error| format!("读取目标窗口 UIA 失败：{error}"))?;
    let selected_index = |tabs: &[(String, bool)]| -> Result<usize, String> {
        let selected: Vec<usize> = tabs
            .iter()
            .enumerate()
            .filter(|(_, (_, is_selected))| *is_selected)
            .map(|(index, _)| index)
            .collect();
        match selected.as_slice() {
            [only] => Ok(*only),
            [] => Err("未识别到当前选中的 Chrome 标签页".to_string()),
            _ => Err(format!(
                "Chrome 同时出现多个选中标签页（第 {} 个），状态无法唯一确认",
                selected
                    .iter()
                    .map(|index| (index + 1).to_string())
                    .collect::<Vec<_>>()
                    .join("、")
            )),
        }
    };
    let title_of = |tabs: &[(String, bool)], index: usize| -> String {
        let name = tabs.get(index).map(|(name, _)| name.trim()).unwrap_or("");
        if name.is_empty() {
            return "（无标题）".to_string();
        }
        let chars: Vec<char> = name.chars().collect();
        if chars.len() > 80 {
            format!("{}…", chars.into_iter().take(80).collect::<String>())
        } else {
            name.to_string()
        }
    };
    let precheck = |reason: &str| DirectControlResult {
        acted: false,
        ok: false,
        receipt: String::new(),
        reason: reason.to_string(),
    };

    // 先切前台再读 UIA：Chrome 窗口不在前台时 UIA 选中态可能不稳定；切前台只是聚焦，不发按键。
    // SAFETY: hwnd 是刚由调用方采集的顶层窗口句柄；只在确认窗口有效时恢复/切前台，不发送输入。
    let focused = unsafe {
        if !IsWindow(Some(hwnd)).as_bool() {
            return Ok(precheck("目标 Chrome 窗口已关闭"));
        }
        if IsIconic(hwnd).as_bool() {
            let _ = ShowWindow(hwnd, SW_RESTORE);
        }
        let _ = SetForegroundWindow(hwnd);
        if GetForegroundWindow() != hwnd {
            let _ = BringWindowToTop(hwnd);
            SwitchToThisWindow(hwnd, true);
            std::thread::sleep(Duration::from_millis(150));
        }
        GetForegroundWindow() == hwnd
    };
    if !focused {
        return Ok(precheck("未能将 Chrome 窗口切到前台，未发送控制按键"));
    }
    std::thread::sleep(Duration::from_millis(100));

    // Chrome 的 UIA 树是懒启用/异步刷新：首次读取偶发为空或选中态重复，短暂重试几次再下结论。
    let mut before: Vec<(String, bool)> = Vec::new();
    for attempt in 0..4 {
        before = read_chrome_tabs(&root, &automation)?;
        let ready = if command == "next-tab" {
            !before.is_empty() && (before.len() < 2 || selected_index(&before).is_ok())
        } else {
            !before.is_empty()
        };
        if ready {
            break;
        }
        if attempt < 3 {
            std::thread::sleep(Duration::from_millis(150));
        }
    }
    if before.is_empty() {
        return Ok(precheck("未读到 Chrome 标签页（UIA 尚未就绪）"));
    }
    let before_index = if command == "next-tab" {
        if before.len() < 2 {
            return Ok(precheck(&format!(
                "Chrome 标签页不足 2 个（当前 {} 个），无法切换到下一个",
                before.len()
            )));
        }
        match selected_index(&before) {
            Ok(index) => index,
            Err(reason) => return Ok(precheck(&reason)),
        }
    } else {
        selected_index(&before).unwrap_or(0)
    };
    // SAFETY: GetForegroundWindow 只读；若焦点在等待期间被抢走则中止发送，避免把按键发到别的窗口。
    if unsafe { GetForegroundWindow() } != hwnd {
        return Ok(precheck("发送前前台窗口已变化，未发送控制按键"));
    }

    let key = if command == "next-tab" {
        "{Tab}"
    } else {
        "{T}"
    };
    let mut keyboard = Keyboard::new().interval(25);
    if let Err(error) = keyboard.begin_hold_keys("{Ctrl}") {
        return Ok(precheck(&format!("按下 Ctrl 失败：{error}")));
    }
    let send_result = keyboard.send_keys(key);
    let release_result = keyboard.end_hold_keys();
    if let Err(error) = send_result {
        return Ok(DirectControlResult {
            acted: true,
            ok: false,
            receipt: String::new(),
            reason: format!("发送 Chrome 控制快捷键失败：{error}"),
        });
    }
    if let Err(error) = release_result {
        return Ok(DirectControlResult {
            acted: true,
            ok: false,
            receipt: String::new(),
            reason: format!("释放 Ctrl 失败：{error}"),
        });
    }

    let deadline = Instant::now() + Duration::from_millis(2500);
    let mut reason: String;
    loop {
        std::thread::sleep(Duration::from_millis(100));
        let current = match read_chrome_tabs(&root, &automation) {
            Ok(tabs) => tabs,
            Err(error) => {
                reason = error;
                if Instant::now() >= deadline {
                    break;
                }
                continue;
            }
        };
        if command == "next-tab" {
            let expected = (before_index + 1) % before.len();
            match selected_index(&current) {
                Ok(after_index) if current.len() == before.len() && after_index == expected => {
                    return Ok(DirectControlResult {
                        acted: true,
                        ok: true,
                        receipt: format!(
                            "【只读核验】Chrome 标签页数量：{}；切换前：{}/{} {}；切换后：{}/{} {}",
                            before.len(),
                            before_index + 1,
                            before.len(),
                            title_of(&before, before_index),
                            after_index + 1,
                            current.len(),
                            title_of(&current, after_index),
                        ),
                        reason: String::new(),
                    });
                }
                Ok(after_index) => {
                    reason = format!(
                        "选中标签页未切到下一个（切换前第 {} 个，当前第 {} 个）",
                        before_index + 1,
                        after_index + 1
                    );
                }
                Err(error) => reason = error,
            }
        } else if current.len() == before.len() + 1 {
            let after_index = selected_index(&current).unwrap_or(0);
            return Ok(DirectControlResult {
                acted: true,
                ok: true,
                receipt: format!(
                    "【只读核验】Chrome 标签页数量：{}→{}；新选中：{}/{} {}",
                    before.len(),
                    current.len(),
                    after_index + 1,
                    current.len(),
                    title_of(&current, after_index),
                ),
                reason: String::new(),
            });
        } else {
            reason = format!("标签页数量未增加（{}→{}）", before.len(), current.len());
        }
        if Instant::now() >= deadline {
            break;
        }
    }
    Ok(DirectControlResult {
        acted: true,
        ok: false,
        receipt: String::new(),
        reason: if reason.is_empty() {
            "控制动作已发送，但未在限时内观察到 Chrome 标签页状态变化".to_string()
        } else {
            reason
        },
    })
}

#[cfg(not(windows))]
pub fn direct_chrome_control(
    _action: &str,
    _window_id: &str,
) -> Result<DirectControlResult, String> {
    Err("当前平台不支持原生 UIA Chrome 控制".to_string())
}

fn screenshot_dir() -> PathBuf {
    if let Some(path) = std::env::var_os("AI00_X_ISLAND_CUA_DIR") {
        return PathBuf::from(path);
    }
    ai00_x_core::infrastructure::get_path_manager_arc()
        .user_data_dir()
        .join("island_cua")
}

#[cfg(windows)]
pub(crate) fn reference_at(x: i32, y: i32) -> Option<WindowContext> {
    windows_impl::reference_at(x, y)
}

#[cfg(windows)]
pub(crate) fn region_image(rect: WindowRect) -> Result<String, String> {
    windows_impl::region_image(rect)
}

#[cfg(windows)]
mod windows_impl {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    use windows::core::PWSTR;
    use windows::Win32::Foundation::{CloseHandle, HWND, POINT, RECT};
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
        GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
        HDC, SRCCOPY,
    };
    use windows::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS};
    use windows::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetAncestor, GetClassNameW, GetCursorPos, GetForegroundWindow, GetSystemMetrics,
        GetTopWindow, GetWindow, GetWindowRect, GetWindowTextLengthW, GetWindowTextW,
        GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible, ShowWindow, WindowFromPoint,
        GA_ROOT, GW_HWNDNEXT, PW_RENDERFULLCONTENT, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN,
        SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SW_RESTORE,
    };

    use super::{screenshot_dir, CaptureError, WindowBrief, WindowContext, WindowRect};

    /// 截图重试次数与间隔：窗口可能正在移动/重绘，单次失败不代表不可采集。
    const SCREENSHOT_ATTEMPTS: u32 = 3;
    const SCREENSHOT_RETRY_DELAY: Duration = Duration::from_millis(150);

    static LAST_ACTIVE: OnceLock<Mutex<Option<isize>>> = OnceLock::new();
    static TRACKER_STARTED: AtomicBool = AtomicBool::new(false);

    fn last_active_slot() -> &'static Mutex<Option<isize>> {
        LAST_ACTIVE.get_or_init(|| Mutex::new(None))
    }

    pub(super) fn start_tracker() {
        if TRACKER_STARTED.swap(true, Ordering::AcqRel) {
            return;
        }
        std::thread::spawn(|| loop {
            std::thread::sleep(Duration::from_millis(350));
            // SAFETY: 只读取前台窗口句柄并做只读校验，不改动目标窗口。
            unsafe {
                let hwnd = GetForegroundWindow();
                if is_candidate(hwnd) {
                    if let Ok(mut last) = last_active_slot().lock() {
                        *last = Some(hwnd.0 as isize);
                    }
                }
            }
        });
    }

    pub(super) fn capture() -> Result<WindowContext, CaptureError> {
        start_tracker();
        let hwnd = foreground_candidate()
            .or_else(last_active_candidate)
            .or_else(z_order_candidate)
            .ok_or_else(|| CaptureError::WindowUnavailable {
                reason: "没有找到可操作的前台窗口。".to_string(),
            })?;
        capture_hwnd(hwnd)
    }

    pub(super) fn list_windows() -> Vec<WindowBrief> {
        let mut windows = Vec::new();
        // SAFETY: 只枚举顶层窗口并读取标题/类名/矩形，不改动窗口状态。
        unsafe {
            let Ok(mut current) = GetTopWindow(None) else {
                return windows;
            };
            while !current.is_invalid() && windows.len() < 30 {
                if is_listable(current) {
                    let mut raw = RECT::default();
                    let _ = GetWindowRect(current, &mut raw);
                    let rect = WindowRect::from_raw(raw.left, raw.top, raw.right, raw.bottom);
                    let (_, process_name) = process_info(current).unwrap_or((0, String::new()));
                    windows.push(WindowBrief {
                        window_id: format!("0x{:X}", current.0 as usize),
                        title: window_text(current),
                        process_name,
                        class_name: window_class(current),
                        rect,
                    });
                }
                current = match GetWindow(current, GW_HWNDNEXT) {
                    Ok(next) if !next.is_invalid() => next,
                    _ => break,
                };
            }
        }
        windows
    }

    pub(super) fn capture_window(window_id: &str) -> Result<WindowContext, CaptureError> {
        let trimmed = window_id
            .trim()
            .trim_start_matches("0x")
            .trim_start_matches("0X");
        let value = usize::from_str_radix(trimmed, 16).map_err(|_| CaptureError::Other {
            reason: "窗口 ID 格式不正确。".to_string(),
        })?;
        if value == 0 {
            return Err(CaptureError::Other {
                reason: "窗口 ID 为空。".to_string(),
            });
        }
        let hwnd = HWND(value as *mut std::ffi::c_void);
        // SAFETY: 只校验句柄是否仍是窗口，再走与前台窗口相同的只读采集。
        unsafe {
            if !IsWindow(Some(hwnd)).as_bool() {
                return Err(CaptureError::WindowUnavailable {
                    reason: "指定的窗口已关闭。".to_string(),
                });
            }
        }
        capture_hwnd(hwnd)
    }

    pub(super) fn capture_at_cursor() -> Result<WindowContext, CaptureError> {
        // SAFETY: 只读取鼠标位置与指针下的窗口句柄，不改动目标窗口状态。
        unsafe {
            let mut point = POINT::default();
            GetCursorPos(&mut point).map_err(|error| CaptureError::Other {
                reason: format!("读取鼠标位置失败：{error}"),
            })?;
            let under = WindowFromPoint(point);
            if under.is_invalid() {
                return Err(CaptureError::WindowUnavailable {
                    reason: "鼠标下没有可操作的窗口。".to_string(),
                });
            }
            let root = GetAncestor(under, GA_ROOT);
            let target = if root.is_invalid() { under } else { root };
            if !is_candidate(target) {
                return Err(CaptureError::WindowUnavailable {
                    reason: "鼠标下的窗口不可作为操作目标；请移到目标应用窗口上再确认。"
                        .to_string(),
                });
            }
            capture_hwnd(target)
        }
    }

    pub(super) fn reference_at(x: i32, y: i32) -> Option<WindowContext> {
        unsafe {
            let child = WindowFromPoint(POINT { x, y });
            if child.is_invalid() {
                return None;
            }
            let root = GetAncestor(child, GA_ROOT);
            let hwnd = if root.is_invalid() { child } else { root };
            if !is_candidate(hwnd) {
                return None;
            }
            describe_hwnd(hwnd).ok()
        }
    }

    fn capture_hwnd(hwnd: HWND) -> Result<WindowContext, CaptureError> {
        let mut context = describe_hwnd(hwnd)?;
        let mut last_error = CaptureError::ScreenshotUnavailable {
            reason: "截图未执行。".to_string(),
        };
        for attempt in 1..=SCREENSHOT_ATTEMPTS {
            match attempt_screenshot(hwnd) {
                Ok((rect, path)) => {
                    context.rect = rect;
                    context.screenshot_path = Some(path.to_string_lossy().to_string());
                    return Ok(context);
                }
                Err(error) => {
                    last_error = error;
                    if attempt < SCREENSHOT_ATTEMPTS {
                        // P2.4：最小化窗口无法截图，重试前先把它还原（用户已经点名要操作这个窗口）。
                        // 只还原，不抢焦点、不置顶；仍最小化则下一轮照旧判失败。
                        if matches!(last_error, CaptureError::WindowUnavailable { .. }) {
                            restore_if_iconic(hwnd);
                        }
                        std::thread::sleep(SCREENSHOT_RETRY_DELAY);
                    }
                }
            }
        }
        log::warn!(
            "island_cua: screenshot capture failed after {} attempts for hwnd=0x{:X}: {}",
            SCREENSHOT_ATTEMPTS,
            hwnd.0 as usize,
            last_error
        );
        Err(last_error)
    }

    /// 窗口若处于最小化状态则还原一次，供截图重试使用。
    ///
    /// `SW_RESTORE` 只把窗口恢复到最小化前的位置与大小，不改焦点、不置顶。
    /// 窗口已关闭或句柄失效时 `IsIconic` 为假，什么都不做。
    fn restore_if_iconic(hwnd: HWND) {
        // SAFETY: IsIconic 只读；ShowWindow 仅在确认为最小化时调用一次。
        unsafe {
            if IsWindow(Some(hwnd)).as_bool() && IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
                log::info!(
                    "island_cua: restored minimized window hwnd=0x{:X} before retry",
                    hwnd.0 as usize
                );
            }
        }
    }

    /// 单次截图尝试：重新只读探测窗口状态与矩形（窗口可能已移动/缩放），再截图。
    ///
    /// 本函数只做只读探测；窗口最小化时判 `WindowUnavailable`，由调用方在重试前
    /// 调 `restore_if_iconic` 还原一次。
    fn attempt_screenshot(hwnd: HWND) -> Result<(WindowRect, PathBuf), CaptureError> {
        // SAFETY: IsWindow/IsIconic/GetWindowRect 均为只读探测，不改动目标窗口状态。
        let rect = unsafe {
            if !IsWindow(Some(hwnd)).as_bool() {
                return Err(CaptureError::WindowUnavailable {
                    reason: "窗口已关闭。".to_string(),
                });
            }
            if IsIconic(hwnd).as_bool() {
                return Err(CaptureError::WindowUnavailable {
                    reason: "窗口处于最小化状态，无法截图。".to_string(),
                });
            }
            let mut raw = RECT::default();
            GetWindowRect(hwnd, &mut raw).map_err(|error| CaptureError::WindowUnavailable {
                reason: format!("读取窗口矩形失败：{error}"),
            })?;
            WindowRect::from_raw(raw.left, raw.top, raw.right, raw.bottom)
        };
        if rect.width <= 0 || rect.height <= 0 {
            return Err(CaptureError::ScreenshotUnavailable {
                reason: "窗口矩形为空（宽高为 0）。".to_string(),
            });
        }
        let path = screenshot(hwnd, rect)
            .map_err(|reason| CaptureError::ScreenshotUnavailable { reason })?;
        Ok((rect, path))
    }

    fn describe_hwnd(hwnd: HWND) -> Result<WindowContext, CaptureError> {
        let title = window_text(hwnd);
        if title.trim().is_empty() {
            return Err(CaptureError::WindowUnavailable {
                reason: "前台窗口没有标题，无法确认操作对象。".to_string(),
            });
        }
        let class_name = window_class(hwnd);
        // 提权窗口可能拒绝 OpenProcess；进程名缺失不影响截图与 UIA 操作。
        let (process_id, process_name) = process_info(hwnd).unwrap_or((0, String::new()));
        let mut raw = RECT::default();
        // SAFETY: hwnd 来自前台窗口枚举，调用期间仍有效；RECT 是栈上输出参数。
        unsafe {
            let _ = GetWindowRect(hwnd, &mut raw);
        }
        let rect = WindowRect::from_raw(raw.left, raw.top, raw.right, raw.bottom);
        if rect.width == 0 || rect.height == 0 {
            return Err(CaptureError::WindowUnavailable {
                reason: "前台窗口尺寸为 0，可能已最小化。".to_string(),
            });
        }
        Ok(WindowContext {
            window_id: format!("0x{:X}", hwnd.0 as usize),
            title,
            class_name,
            process_name,
            process_id,
            rect,
            screenshot_path: None,
        })
    }

    fn foreground_candidate() -> Option<HWND> {
        // SAFETY: 只读取窗口句柄与可见性/标题/矩形，不改动目标窗口状态。
        unsafe {
            let foreground = GetForegroundWindow();
            is_candidate(foreground).then_some(foreground)
        }
    }

    fn last_active_candidate() -> Option<HWND> {
        let value = last_active_slot().lock().ok().and_then(|slot| *slot)?;
        let hwnd = HWND(value as *mut std::ffi::c_void);
        // SAFETY: 句柄可能已被销毁；IsWindow 与 is_candidate 均为只读校验。
        unsafe {
            if IsWindow(Some(hwnd)).as_bool() && is_candidate(hwnd) {
                Some(hwnd)
            } else {
                None
            }
        }
    }

    fn z_order_candidate() -> Option<HWND> {
        // SAFETY: 只读取窗口句柄与可见性/标题/矩形，不改动目标窗口状态。
        unsafe {
            let mut current = GetTopWindow(None).ok()?;
            while !current.is_invalid() {
                if is_candidate(current) {
                    return Some(current);
                }
                current = match GetWindow(current, GW_HWNDNEXT) {
                    Ok(next) if !next.is_invalid() => next,
                    _ => return None,
                };
            }
            None
        }
    }

    unsafe fn is_candidate(hwnd: HWND) -> bool {
        is_window_target(hwnd, false)
    }

    /// 供 `list_windows` 使用：最小化窗口也列出（用户点名应用时可命中，采集时自动还原），
    /// 避免「找微信窗口」因为微信最小化而在列表里找不到、反被追问要操作哪个窗口。
    unsafe fn is_listable(hwnd: HWND) -> bool {
        is_window_target(hwnd, true)
    }

    unsafe fn is_window_target(hwnd: HWND, allow_iconic: bool) -> bool {
        if hwnd.is_invalid() || !IsWindowVisible(hwnd).as_bool() {
            return false;
        }
        let iconic = IsIconic(hwnd).as_bool();
        if iconic && !allow_iconic {
            return false;
        }
        let mut process_id = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut process_id));
        if process_id == 0 || process_id == std::process::id() {
            return false;
        }
        let title = window_text(hwnd);
        if title.trim().is_empty() {
            return false;
        }
        // 界面代理自己的光标覆盖层不是可操作目标：不列进候选，避免混入追问候选。
        if title.starts_with("Cua.") {
            return false;
        }
        let (_, process_name) = process_info(hwnd).unwrap_or((0, String::new()));
        if process_name.eq_ignore_ascii_case("cua-driver.exe") {
            return false;
        }
        let class_name = window_class(hwnd);
        // 最小化的 Chromium 辅助窗口（Chrome_WidgetWin_0，如微信常驻最小化的内置窗口）
        // 不是可操作主窗口，即使允许列出最小化窗口也跳过。
        if iconic && class_name.starts_with("Chrome_WidgetWin_0") {
            return false;
        }
        if matches!(
            class_name.as_str(),
            "Shell_TrayWnd"
                | "Progman"
                | "WorkerW"
                | "Windows.UI.Core.CoreWindow"
                | "ApplicationManager_DesktopShellWindow"
        ) {
            return false;
        }
        let mut rect = RECT::default();
        if GetWindowRect(hwnd, &mut rect).is_err() {
            return false;
        }
        // 最小化窗口的矩形是 -21333,-21333 的 158×26 占位，不做最小尺寸过滤。
        iconic || (rect.right - rect.left >= 80 && rect.bottom - rect.top >= 60)
    }

    fn window_text(hwnd: HWND) -> String {
        // SAFETY: 只读取窗口标题到本函数分配的缓冲区。
        unsafe {
            let length = GetWindowTextLengthW(hwnd);
            if length <= 0 {
                return String::new();
            }
            let mut buffer = vec![0u16; length as usize + 1];
            let copied = GetWindowTextW(hwnd, &mut buffer);
            if copied <= 0 {
                return String::new();
            }
            String::from_utf16_lossy(&buffer[..copied as usize])
        }
    }

    fn window_class(hwnd: HWND) -> String {
        // SAFETY: 只读取窗口类名到本函数分配的缓冲区。
        unsafe {
            let mut buffer = [0u16; 256];
            let copied = GetClassNameW(hwnd, &mut buffer);
            if copied <= 0 {
                return String::new();
            }
            String::from_utf16_lossy(&buffer[..copied as usize])
        }
    }

    fn process_info(hwnd: HWND) -> Result<(u32, String), String> {
        // SAFETY: 只查询窗口所属进程，OpenProcess 句柄在读取后立即关闭。
        unsafe {
            let mut process_id = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut process_id));
            if process_id == 0 {
                return Err("无法读取前台窗口的进程 ID。".to_string());
            }
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, process_id)
                .map_err(|error| format!("打开前台进程失败：{error}"))?;
            let mut buffer = [0u16; 1024];
            let mut size = buffer.len() as u32;
            let result = QueryFullProcessImageNameW(
                handle,
                PROCESS_NAME_WIN32,
                PWSTR(buffer.as_mut_ptr()),
                &mut size,
            );
            let _ = CloseHandle(handle);
            result.map_err(|error| format!("读取前台进程路径失败：{error}"))?;
            let path = String::from_utf16_lossy(&buffer[..size as usize]);
            let name = Path::new(&path)
                .file_name()
                .map(OsString::from)
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or(path);
            Ok((process_id, name))
        }
    }

    struct ScreenDc(HDC);

    impl Drop for ScreenDc {
        fn drop(&mut self) {
            // SAFETY: ReleaseDC 与 GetDC(None) 配对。
            unsafe {
                let _ = ReleaseDC(None, self.0);
            }
        }
    }

    struct MemoryDc(HDC);

    impl Drop for MemoryDc {
        fn drop(&mut self) {
            // SAFETY: DeleteDC 与 CreateCompatibleDC 配对。
            unsafe {
                let _ = DeleteDC(self.0);
            }
        }
    }

    struct Bitmap(windows::Win32::Graphics::Gdi::HBITMAP);

    impl Drop for Bitmap {
        fn drop(&mut self) {
            // SAFETY: DeleteObject 与 CreateCompatibleBitmap 配对。
            unsafe {
                let _ = DeleteObject(self.0.into());
            }
        }
    }

    /// 虚拟屏幕范围（物理像素）。副屏在主屏左侧/上方时原点为负。
    struct VirtualScreen {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    fn virtual_screen() -> Result<VirtualScreen, String> {
        // SAFETY: GetSystemMetrics 只读取系统指标，无指针参数、不改动任何状态。
        unsafe {
            let left = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let top = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let width = GetSystemMetrics(SM_CXVIRTUALSCREEN);
            let height = GetSystemMetrics(SM_CYVIRTUALSCREEN);
            if width <= 0 || height <= 0 {
                return Err("读取虚拟屏幕尺寸失败。".to_string());
            }
            Ok(VirtualScreen {
                left,
                top,
                right: left + width,
                bottom: top + height,
            })
        }
    }

    /// 裁剪到虚拟屏幕内的截图区域，以及换算到屏幕 DC 的源坐标。
    struct CaptureRegion {
        rect: WindowRect,
        dc_x: i32,
        dc_y: i32,
    }

    /// 把虚拟屏幕坐标的请求矩形裁剪到虚拟屏幕内，并换算成屏幕 DC 的源坐标。
    ///
    /// 单屏/主屏时虚拟屏幕原点为 (0, 0)，换算与旧行为一致；矩形完全落在屏幕外时
    /// 返回错误而不是一张空白图。
    fn resolve_region(rect: WindowRect) -> Result<CaptureRegion, String> {
        let screen = virtual_screen()?;
        let left = rect.left.max(screen.left);
        let top = rect.top.max(screen.top);
        let right = rect.left.saturating_add(rect.width).min(screen.right);
        let bottom = rect.top.saturating_add(rect.height).min(screen.bottom);
        if right <= left || bottom <= top {
            return Err("窗口矩形与虚拟屏幕没有交集，无法截图。".to_string());
        }
        Ok(CaptureRegion {
            rect: WindowRect {
                left,
                top,
                width: right - left,
                height: bottom - top,
            },
            dc_x: left - screen.left,
            dc_y: top - screen.top,
        })
    }

    fn validate_size(rect: WindowRect) -> Result<(), String> {
        if rect.width <= 0
            || rect.height <= 0
            || i64::from(rect.width) * i64::from(rect.height) > 40_000_000
        {
            return Err("窗口尺寸无效。".to_string());
        }
        Ok(())
    }

    /// 从内存 DC 的位图读回像素；保持原有的 BGR→RGB 交换与 alpha=255 处理。
    fn read_bitmap_pixels(
        memory: &MemoryDc,
        bitmap: &Bitmap,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        // SAFETY: memory/bitmap 句柄由调用方持有且在本次调用期间有效；缓冲区按 width*height*4 分配。
        unsafe {
            let mut info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: width as i32,
                    biHeight: -(height as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..std::mem::zeroed()
                },
                ..std::mem::zeroed()
            };
            let mut pixels = vec![0u8; width as usize * height as usize * 4];
            let lines = GetDIBits(
                memory.0,
                bitmap.0,
                0,
                height,
                Some(pixels.as_mut_ptr() as *mut _),
                &mut info,
                DIB_RGB_COLORS,
            );
            if lines == 0 {
                return Err("读取截图像素失败。".to_string());
            }
            for chunk in pixels.chunks_exact_mut(4) {
                chunk.swap(0, 2);
                chunk[3] = 255;
            }
            Ok(pixels)
        }
    }

    fn blit_screen(region: &CaptureRegion) -> Result<Vec<u8>, String> {
        let width = region.rect.width;
        let height = region.rect.height;
        // SAFETY: 以下 GDI 调用均使用本函数持有的 DC/位图句柄；失败路径由 RAII 释放。
        unsafe {
            let screen = ScreenDc(GetDC(None));
            if screen.0.is_invalid() {
                return Err("获取屏幕 DC 失败。".to_string());
            }
            let memory = MemoryDc(CreateCompatibleDC(Some(screen.0)));
            if memory.0.is_invalid() {
                return Err("创建内存 DC 失败。".to_string());
            }
            let bitmap = Bitmap(CreateCompatibleBitmap(screen.0, width, height));
            if bitmap.0.is_invalid() {
                return Err("创建兼容位图失败。".to_string());
            }
            let previous = SelectObject(memory.0, bitmap.0.into());
            let copied = BitBlt(
                memory.0,
                0,
                0,
                width,
                height,
                Some(screen.0),
                region.dc_x,
                region.dc_y,
                SRCCOPY,
            );
            if let Err(error) = copied {
                let _ = SelectObject(memory.0, previous);
                return Err(format!("截图 BitBlt 失败：{error}"));
            }
            let pixels = read_bitmap_pixels(&memory, &bitmap, width as u32, height as u32);
            let _ = SelectObject(memory.0, previous);
            pixels
        }
    }

    /// BitBlt 取不到内容时改用 PrintWindow（分层/DWM 窗口用 `PW_RENDERFULLCONTENT`）。
    fn print_window_pixels(hwnd: HWND, rect: WindowRect) -> Result<image::RgbaImage, String> {
        let width = rect.width;
        let height = rect.height;
        // SAFETY: 以下 GDI 调用均使用本函数持有的 DC/位图句柄；PrintWindow 只把窗口渲染进内存 DC。
        let pixels = unsafe {
            let screen = ScreenDc(GetDC(None));
            if screen.0.is_invalid() {
                return Err("获取屏幕 DC 失败。".to_string());
            }
            let memory = MemoryDc(CreateCompatibleDC(Some(screen.0)));
            if memory.0.is_invalid() {
                return Err("创建内存 DC 失败。".to_string());
            }
            let bitmap = Bitmap(CreateCompatibleBitmap(screen.0, width, height));
            if bitmap.0.is_invalid() {
                return Err("创建兼容位图失败。".to_string());
            }
            let previous = SelectObject(memory.0, bitmap.0.into());
            let rendered =
                PrintWindow(hwnd, memory.0, PRINT_WINDOW_FLAGS(PW_RENDERFULLCONTENT)).as_bool();
            if !rendered {
                let _ = SelectObject(memory.0, previous);
                return Err("PrintWindow 渲染失败。".to_string());
            }
            let pixels = read_bitmap_pixels(&memory, &bitmap, width as u32, height as u32);
            let _ = SelectObject(memory.0, previous);
            pixels
        }?;
        image::RgbaImage::from_raw(width as u32, height as u32, pixels)
            .ok_or_else(|| "截图缓冲区尺寸不匹配。".to_string())
    }

    /// 抽样判断图像是否退化（全同色，典型为源坐标落在 DC 外得到的全黑图）。
    fn is_degenerate(frame: &image::RgbaImage) -> bool {
        let pixels = frame.as_raw();
        if pixels.len() < 4 {
            return true;
        }
        let total = pixels.len() / 4;
        let stride = (total / 4096).max(1);
        let mut first: Option<[u8; 3]> = None;
        for chunk in pixels.chunks_exact(4).step_by(stride) {
            let rgb = [chunk[0], chunk[1], chunk[2]];
            match first {
                None => first = Some(rgb),
                Some(seen) if seen != rgb => return false,
                Some(_) => {}
            }
        }
        true
    }

    fn capture_pixels(rect: WindowRect) -> Result<image::RgbaImage, String> {
        validate_size(rect)?;
        let region = resolve_region(rect)?;
        let width = region.rect.width as u32;
        let height = region.rect.height as u32;
        let pixels = blit_screen(&region)?;
        image::RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| "截图缓冲区尺寸不匹配。".to_string())
    }

    /// 窗口截图：BitBlt 优先，空白或失败时退回 PrintWindow，仍空白则报错。
    fn capture_window_pixels(hwnd: HWND, rect: WindowRect) -> Result<image::RgbaImage, String> {
        validate_size(rect)?;
        let blit_error = match capture_pixels(rect) {
            Ok(frame) if !is_degenerate(&frame) => return Ok(frame),
            Ok(_) => None,
            Err(error) => Some(error),
        };
        log::debug!(
            "island_cua: screen blit unusable ({}), retrying with PrintWindow",
            blit_error.as_deref().unwrap_or("blank frame")
        );
        let printed = print_window_pixels(hwnd, rect)?;
        if is_degenerate(&printed) {
            return Err(match blit_error {
                Some(error) => format!("截图失败（BitBlt：{error}；PrintWindow 结果仍为空白）。"),
                None => "截图失败（BitBlt 与 PrintWindow 结果均为空白）。".to_string(),
            });
        }
        Ok(printed)
    }

    pub(super) fn region_image(rect: WindowRect) -> Result<String, String> {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let image = image::DynamicImage::ImageRgba8(capture_pixels(rect)?).thumbnail(1440, 1440);
        let mut buffer = std::io::Cursor::new(Vec::new());
        image
            .write_to(&mut buffer, image::ImageFormat::Png)
            .map_err(|e| e.to_string())?;
        Ok(STANDARD.encode(buffer.into_inner()))
    }

    fn screenshot(hwnd: HWND, rect: WindowRect) -> Result<PathBuf, String> {
        let frame = capture_window_pixels(hwnd, rect)?;
        let dir = screenshot_dir();
        std::fs::create_dir_all(&dir).map_err(|error| format!("创建截图目录失败：{error}"))?;
        let path = dir.join(format!("foreground-{}.png", uuid::Uuid::new_v4()));
        frame
            .save_with_format(&path, image::ImageFormat::Png)
            .map_err(|error| format!("保存截图失败：{error}"))?;
        Ok(path)
    }
}
