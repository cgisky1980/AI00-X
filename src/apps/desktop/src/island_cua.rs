//! 岛内 Computer Use 上下文采集：前台窗口、进程与截图。
//!
//! 只做「把用户所指的窗口固化下来」这一件事：窗口句柄、标题、进程、屏幕矩形
//! 和一张 PNG。真正的观察/定位/操作由岛内 CUA 会话里的 Windows-MCP 完成。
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

/// 采集当前前台窗口；窗口属于本应用时优先用「最后一次非本应用前台窗口」。
pub fn capture_foreground() -> Result<WindowContext, String> {
    #[cfg(windows)]
    {
        windows_impl::capture()
    }
    #[cfg(not(windows))]
    {
        Err("Computer Use 上下文采集仅支持 Windows。".to_string())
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
pub fn capture_window(window_id: &str) -> Result<WindowContext, String> {
    #[cfg(windows)]
    {
        windows_impl::capture_window(window_id)
    }
    #[cfg(not(windows))]
    {
        let _ = window_id;
        Err("Computer Use 上下文采集仅支持 Windows。".to_string())
    }
}

/// 采集鼠标指针下的窗口（岛上「瞄准模式」：用户把鼠标移到目标窗口后确认）。
pub fn capture_at_cursor() -> Result<WindowContext, String> {
    #[cfg(windows)]
    {
        windows_impl::capture_at_cursor()
    }
    #[cfg(not(windows))]
    {
        Err("Computer Use 上下文采集仅支持 Windows。".to_string())
    }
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
    use windows::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetAncestor, GetClassNameW, GetCursorPos, GetForegroundWindow, GetTopWindow, GetWindow,
        GetWindowRect, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsIconic,
        IsWindow, IsWindowVisible, WindowFromPoint, GA_ROOT, GW_HWNDNEXT,
    };

    use super::{screenshot_dir, WindowBrief, WindowContext, WindowRect};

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

    pub(super) fn capture() -> Result<WindowContext, String> {
        start_tracker();
        let hwnd = foreground_candidate()
            .or_else(last_active_candidate)
            .or_else(z_order_candidate)
            .ok_or_else(|| "没有找到可操作的前台窗口。".to_string())?;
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
                if is_candidate(current) {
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

    pub(super) fn capture_window(window_id: &str) -> Result<WindowContext, String> {
        let trimmed = window_id
            .trim()
            .trim_start_matches("0x")
            .trim_start_matches("0X");
        let value =
            usize::from_str_radix(trimmed, 16).map_err(|_| "窗口 ID 格式不正确。".to_string())?;
        if value == 0 {
            return Err("窗口 ID 为空。".to_string());
        }
        let hwnd = HWND(value as *mut std::ffi::c_void);
        // SAFETY: 只校验句柄是否仍是窗口，再走与前台窗口相同的只读采集。
        unsafe {
            if !IsWindow(Some(hwnd)).as_bool() {
                return Err("指定的窗口已关闭。".to_string());
            }
        }
        capture_hwnd(hwnd)
    }

    pub(super) fn capture_at_cursor() -> Result<WindowContext, String> {
        // SAFETY: 只读取鼠标位置与指针下的窗口句柄，不改动目标窗口状态。
        unsafe {
            let mut point = POINT::default();
            GetCursorPos(&mut point).map_err(|error| format!("读取鼠标位置失败：{error}"))?;
            let under = WindowFromPoint(point);
            if under.is_invalid() {
                return Err("鼠标下没有可操作的窗口。".to_string());
            }
            let root = GetAncestor(under, GA_ROOT);
            let target = if root.is_invalid() { under } else { root };
            if !is_candidate(target) {
                return Err(
                    "鼠标下的窗口不可作为操作目标；请移到目标应用窗口上再确认。".to_string()
                );
            }
            capture_hwnd(target)
        }
    }

    pub(super) fn reference_at(x: i32, y: i32) -> Option<WindowContext> {
        unsafe {
            let child = WindowFromPoint(POINT { x, y });
            if child.is_invalid() { return None; }
            let root = GetAncestor(child, GA_ROOT);
            let hwnd = if root.is_invalid() { child } else { root };
            if !is_candidate(hwnd) { return None; }
            describe_hwnd(hwnd).ok()
        }
    }

    fn capture_hwnd(hwnd: HWND) -> Result<WindowContext, String> {
        let mut context = describe_hwnd(hwnd)?;
        context.screenshot_path = screenshot(context.rect).ok().map(|path| path.to_string_lossy().to_string());
        Ok(context)
    }

    fn describe_hwnd(hwnd: HWND) -> Result<WindowContext, String> {
        let title = window_text(hwnd);
        if title.trim().is_empty() {
            return Err("前台窗口没有标题，无法确认操作对象。".to_string());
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
            return Err("前台窗口尺寸为 0，可能已最小化。".to_string());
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
        if hwnd.is_invalid() || !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
            return false;
        }
        let mut process_id = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut process_id));
        if process_id == 0 || process_id == std::process::id() {
            return false;
        }
        if window_text(hwnd).trim().is_empty() {
            return false;
        }
        let class_name = window_class(hwnd);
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
        rect.right - rect.left >= 80 && rect.bottom - rect.top >= 60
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

    fn capture_pixels(rect: WindowRect) -> Result<image::RgbaImage, String> {
        if rect.width <= 0 || rect.height <= 0 || i64::from(rect.width) * i64::from(rect.height) > 40_000_000 {
            return Err("窗口尺寸无效。".to_string());
        }
        let width = rect.width as u32;
        let height = rect.height as u32;
        // SAFETY: 以下 GDI 调用均使用本函数持有的 DC/位图句柄；失败路径由 RAII 释放。
        let pixels = unsafe {
            let screen = ScreenDc(GetDC(None));
            if screen.0.is_invalid() {
                return Err("获取屏幕 DC 失败。".to_string());
            }
            let memory = MemoryDc(CreateCompatibleDC(Some(screen.0)));
            if memory.0.is_invalid() {
                return Err("创建内存 DC 失败。".to_string());
            }
            let bitmap = Bitmap(CreateCompatibleBitmap(screen.0, rect.width, rect.height));
            if bitmap.0.is_invalid() {
                return Err("创建兼容位图失败。".to_string());
            }
            let previous = SelectObject(memory.0, bitmap.0.into());
            let copied = BitBlt(
                memory.0,
                0,
                0,
                rect.width,
                rect.height,
                Some(screen.0),
                rect.left,
                rect.top,
                SRCCOPY,
            );
            if let Err(error) = copied {
                let _ = SelectObject(memory.0, previous);
                return Err(format!("截图 BitBlt 失败：{error}"));
            }
            let mut info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: rect.width,
                    biHeight: -rect.height,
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
            let _ = SelectObject(memory.0, previous);
            if lines == 0 {
                return Err("读取截图像素失败。".to_string());
            }
            for chunk in pixels.chunks_exact_mut(4) {
                chunk.swap(0, 2);
                chunk[3] = 255;
            }
            pixels
        };
        image::RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| "截图缓冲区尺寸不匹配。".to_string())
    }

    pub(super) fn region_image(rect: WindowRect) -> Result<String, String> {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let image = image::DynamicImage::ImageRgba8(capture_pixels(rect)?).thumbnail(1440, 1440);
        let mut buffer = std::io::Cursor::new(Vec::new());
        image.write_to(&mut buffer, image::ImageFormat::Png).map_err(|e| e.to_string())?;
        Ok(STANDARD.encode(buffer.into_inner()))
    }

    fn screenshot(rect: WindowRect) -> Result<PathBuf, String> {
        let image = capture_pixels(rect)?;
        let dir = screenshot_dir();
        std::fs::create_dir_all(&dir).map_err(|error| format!("创建截图目录失败：{error}"))?;
        let path = dir.join(format!("foreground-{}.png", uuid::Uuid::new_v4()));
        image
            .save_with_format(&path, image::ImageFormat::Png)
            .map_err(|error| format!("保存截图失败：{error}"))?;
        Ok(path)
    }
}
