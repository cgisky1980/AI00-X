//! 实际启动与回执。
//!
//! Windows 上先按进程名查找已运行实例并聚焦；没有实例才交给 ShellExecute 打开。
//! 走 shell 而不是直接 spawn，可沿用目标程序自己的 UAC/文件关联语义，
//! 也避免从提权进程启动时把提权状态传给目标程序。

use std::path::Path;
use std::time::Instant;

use crate::island_launch::catalog;
use crate::island_launch::{LaunchReceipt, LaunchRequest, LaunchTarget, TargetKind};

pub fn launch(request: &LaunchRequest) -> LaunchReceipt {
    let started = Instant::now();
    let target = request.target.clone();
    match target.kind {
        TargetKind::AppWindow => receipt(
            request,
            &target,
            "appWindow",
            format!("「{}」由界面层打开。", target.label),
            None,
            started,
        ),
        TargetKind::DefaultBrowser => match catalog::default_browser() {
            Some(resolved) => launch_exe(request, &resolved, started),
            None => receipt(
                request,
                &target,
                "unavailable",
                "没有找到系统默认浏览器，请先在 Windows 设置里指定默认浏览器。".to_string(),
                None,
                started,
            ),
        },
        TargetKind::Exe => launch_exe(request, &target, started),
        TargetKind::Shortcut => {
            let Some(path) = target.path.as_deref() else {
                return unavailable(request, &target, started);
            };
            if !Path::new(path).exists() {
                return unavailable(request, &target, started);
            }
            #[cfg(windows)]
            if target.process_name.is_some() {
                if let Some(pid) = focus_running_exe(path, target.process_name.as_deref()) {
                    return receipt(
                        request,
                        &target,
                        "focused",
                        format!("已切换到正在运行的「{}」。", target.label),
                        Some(pid),
                        started,
                    );
                }
            }
            open_path(request, &target, path, started)
        }
        TargetKind::Uri => {
            let Some(uri) = target.path.as_deref() else {
                return unavailable(request, &target, started);
            };
            open_path(request, &target, uri, started)
        }
    }
}

fn launch_exe(request: &LaunchRequest, target: &LaunchTarget, started: Instant) -> LaunchReceipt {
    let Some(path) = target.path.as_deref() else {
        return unavailable(request, target, started);
    };
    if !Path::new(path).exists() {
        return unavailable(request, target, started);
    }
    #[cfg(windows)]
    if let Some(pid) = focus_running_exe(path, target.process_name.as_deref()) {
        return receipt(
            request,
            target,
            "focused",
            format!("已切换到正在运行的「{}」。", target.label),
            Some(pid),
            started,
        );
    }
    open_path(request, target, path, started)
}

fn open_path(
    request: &LaunchRequest,
    target: &LaunchTarget,
    path: &str,
    started: Instant,
) -> LaunchReceipt {
    match shell_open(path) {
        Ok(()) => receipt(
            request,
            target,
            "launched",
            format!("已打开「{}」。", target.label),
            None,
            started,
        ),
        Err(error) => receipt(
            request,
            target,
            "failed",
            format!("「{}」启动失败：{error}", target.label),
            None,
            started,
        ),
    }
}

#[cfg(windows)]
fn shell_open(path: &str) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;

    use windows::core::PCWSTR;
    use windows::Win32::UI::Shell::ShellExecuteW;
    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    let operation: Vec<u16> = "open".encode_utf16().chain(std::iter::once(0)).collect();
    let file: Vec<u16> = std::ffi::OsStr::new(path)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: both strings are valid null-terminated UTF-16 buffers that live
    // for the duration of the call; no window handle is required.
    let result = unsafe {
        ShellExecuteW(
            None,
            PCWSTR(operation.as_ptr()),
            PCWSTR(file.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            SW_SHOWNORMAL,
        )
    };
    let code = result.0 as isize;
    if code > 32 {
        Ok(())
    } else {
        Err(format!("ShellExecute 返回 {code}"))
    }
}

#[cfg(target_os = "macos")]
fn shell_open(path: &str) -> Result<(), String> {
    std::process::Command::new("open")
        .arg(path)
        .spawn()
        .map(|_| ())
        .map_err(|error| error.to_string())
}

#[cfg(all(not(windows), not(target_os = "macos")))]
fn shell_open(path: &str) -> Result<(), String> {
    std::process::Command::new("xdg-open")
        .arg(path)
        .spawn()
        .map(|_| ())
        .map_err(|error| error.to_string())
}

fn unavailable(request: &LaunchRequest, target: &LaunchTarget, started: Instant) -> LaunchReceipt {
    receipt(
        request,
        target,
        "unavailable",
        format!("「{}」不可用：程序可能已卸载或被移动。", target.label),
        None,
        started,
    )
}

fn receipt(
    request: &LaunchRequest,
    target: &LaunchTarget,
    status: &str,
    message: String,
    pid: Option<u32>,
    started: Instant,
) -> LaunchReceipt {
    LaunchReceipt {
        request_id: request.request_id.clone(),
        status: status.to_string(),
        message,
        target: target.clone(),
        pid,
        elapsed_ms: started.elapsed().as_millis() as u64,
    }
}

#[cfg(windows)]
fn focus_running_exe(exe_path: &str, process_name: Option<&str>) -> Option<u32> {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };

    let name = process_name
        .map(|name| name.trim().to_lowercase())
        .filter(|name| !name.is_empty())
        .or_else(|| {
            Path::new(exe_path)
                .file_name()
                .map(|name| name.to_string_lossy().to_lowercase())
        })?;
    // SAFETY: snapshot handle is closed before returning; process entries are
    // read into a caller-owned PROCESSENTRY32W.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0).ok()? };
    let mut entry = PROCESSENTRY32W {
        dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
        ..Default::default()
    };
    let mut pids = Vec::new();
    let mut has_entry = unsafe { Process32FirstW(snapshot, &mut entry).is_ok() };
    while has_entry {
        let len = entry
            .szExeFile
            .iter()
            .position(|ch| *ch == 0)
            .unwrap_or(entry.szExeFile.len());
        let exe = String::from_utf16_lossy(&entry.szExeFile[..len]).to_lowercase();
        if exe == name && entry.th32ProcessID != std::process::id() {
            pids.push(entry.th32ProcessID);
        }
        has_entry = unsafe { Process32NextW(snapshot, &mut entry).is_ok() };
    }
    let _ = unsafe { CloseHandle(snapshot) };
    if pids.is_empty() {
        return None;
    }
    focus_window_for_pids(&pids)
}

#[cfg(windows)]
fn focus_window_for_pids(pids: &[u32]) -> Option<u32> {
    use windows::core::BOOL;
    use windows::Win32::Foundation::{HWND, LPARAM};
    use windows::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, EnumWindows, GetClassNameW, GetWindowTextLengthW,
        GetWindowThreadProcessId, IsWindowVisible, SetForegroundWindow, ShowWindow,
        SwitchToThisWindow, SW_RESTORE,
    };

    struct Search {
        pids: Vec<u32>,
        found: Option<HWND>,
    }

    unsafe extern "system" fn callback(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: lparam carries a valid &mut Search for the duration of EnumWindows.
        let search = unsafe { &mut *(lparam.0 as *mut Search) };
        let mut pid = 0u32;
        unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
        let visible = unsafe { IsWindowVisible(hwnd) }.as_bool();
        let has_title = unsafe { GetWindowTextLengthW(hwnd) } > 0;
        if !(search.pids.contains(&pid) && visible && has_title) {
            return true.into();
        }
        // 跳过 Chromium 辅助窗口（Chrome_WidgetWin_0，如微信常驻最小化的内置窗口），
        // 否则「找微信窗口」会去还原一个隐藏辅助窗而不是真正的微信主窗口。
        let mut class_buf = [0u16; 128];
        let class_len = unsafe { GetClassNameW(hwnd, &mut class_buf) };
        let class_name = String::from_utf16_lossy(&class_buf[..class_len.max(0) as usize]);
        if class_name.starts_with("Chrome_WidgetWin_0") {
            return true.into();
        }
        search.found = Some(hwnd);
        false.into()
    }

    let mut search = Search {
        pids: pids.to_vec(),
        found: None,
    };
    // SAFETY: callback only reads window state and writes into `search`;
    // EnumWindows stops when the callback returns false.
    let _ = unsafe {
        EnumWindows(
            Some(callback),
            LPARAM((&mut search as *mut Search) as isize),
        )
    };
    let hwnd = search.found?;
    // SAFETY: hwnd came from EnumWindows and is still a top-level window handle.
    unsafe {
        let _ = ShowWindow(hwnd, SW_RESTORE);
        if !SetForegroundWindow(hwnd).as_bool() {
            // 前台锁可能拒绝 SetForegroundWindow；再走一次 shell 级切换。
            let _ = BringWindowToTop(hwnd);
            SwitchToThisWindow(hwnd, true);
        }
    }
    let mut pid = 0u32;
    // SAFETY: read-only PID lookup for a valid window handle.
    unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
    Some(pid)
}
