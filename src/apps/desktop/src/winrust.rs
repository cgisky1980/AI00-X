//! WinRust topbar integration.
//!
//! WinRust (https://github.com/Lemxy/WinRust, MIT/Apache-2.0) ships a file-driven
//! taskbar replacement (`topbar`). This module detects its installation state and
//! (in later phases) hosts lifecycle management and skin colour sync into
//! `%ProgramData%\WinRust\colors.txt`.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Installation state of the WinRust `topbar` component as seen from Ai00-X.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct WinrustStatus {
    /// Whether this platform supports the WinRust integration (Windows only).
    pub supported: bool,
    /// `%ProgramFiles%\topbar\topbar.exe` exists.
    pub installed: bool,
    /// A `topbar.exe` process is running.
    pub running: bool,
    /// Version from `%ProgramFiles%\WinRust\version.txt`, when present.
    pub version: Option<String>,
    /// Active bar style from `%ProgramData%\WinRust\style.txt`, when present.
    pub style: Option<String>,
    /// WinRust's Explorer-replacement components are installed, which conflicts
    /// with the Ai00-X underlay desktop.
    pub explorer_replaced: bool,
    /// Ai00-X can create/overwrite `%ProgramData%\WinRust\colors.txt`.
    pub config_writable: bool,
    /// `%ProgramData%\WinRust\windows-looks.txt` has both light and dark looks,
    /// so WinRust's "follow Windows" overrides `colors.txt`.
    pub follows_windows: bool,
}

impl WinrustStatus {
    fn unsupported() -> Self {
        Self {
            supported: false,
            installed: false,
            running: false,
            version: None,
            style: None,
            explorer_replaced: false,
            config_writable: false,
            follows_windows: false,
        }
    }
}

/// `true` when `windows-looks.txt` names both a light and a dark look.
fn windows_looks_active(text: &str) -> bool {
    let mut light = false;
    let mut dark = false;
    for (key, value) in text.lines().filter_map(|line| line.split_once('=')) {
        let value = value.trim();
        match key.trim() {
            "light" if !value.is_empty() => light = true,
            "dark" if !value.is_empty() => dark = true,
            _ => {}
        }
    }
    light && dark
}

fn read_trimmed(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn winrust_data_dir() -> Option<PathBuf> {
    std::env::var_os("ProgramData").map(|p| PathBuf::from(p).join("WinRust"))
}

fn program_files_dir() -> Option<PathBuf> {
    std::env::var_os("ProgramFiles").map(PathBuf::from)
}

/// Checks whether `colors.txt` can be written: overwrite it when it exists,
/// otherwise create and delete a probe file (Users have Write on the data dir).
fn colors_writable(dir: &Path) -> bool {
    let colors = dir.join("colors.txt");
    if colors.is_file() {
        return std::fs::OpenOptions::new()
            .write(true)
            .open(&colors)
            .is_ok();
    }
    let probe = dir.join(format!(".ai00-write-probe-{}.tmp", std::process::id()));
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn explorer_replaced(program_files: &Path) -> bool {
    let rx = program_files.join("rust-explorer");
    rx.join("rust-explorer.exe").is_file() || rx.join("rs-shell.exe").is_file()
}

#[cfg(target_os = "windows")]
fn process_running(exe_name: &str) -> bool {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };

    let wanted = exe_name.to_lowercase();
    // SAFETY: the snapshot handle is closed before returning; process entries are
    // read into a caller-owned PROCESSENTRY32W.
    let Ok(snapshot) = (unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }) else {
        return false;
    };
    let mut entry = PROCESSENTRY32W {
        dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
        ..Default::default()
    };
    let mut found = false;
    let mut has_entry = unsafe { Process32FirstW(snapshot, &mut entry).is_ok() };
    while has_entry {
        let len = entry
            .szExeFile
            .iter()
            .position(|ch| *ch == 0)
            .unwrap_or(entry.szExeFile.len());
        if String::from_utf16_lossy(&entry.szExeFile[..len]).eq_ignore_ascii_case(&wanted) {
            found = true;
            break;
        }
        has_entry = unsafe { Process32NextW(snapshot, &mut entry).is_ok() };
    }
    let _ = unsafe { CloseHandle(snapshot) };
    found
}

#[cfg(not(target_os = "windows"))]
fn process_running(_exe_name: &str) -> bool {
    false
}

fn detect() -> WinrustStatus {
    if !cfg!(target_os = "windows") {
        return WinrustStatus::unsupported();
    }
    let Some(program_files) = program_files_dir() else {
        return WinrustStatus::unsupported();
    };
    let installed = program_files.join("topbar").join("topbar.exe").is_file();
    let data_dir = winrust_data_dir();
    let style = data_dir
        .as_deref()
        .and_then(|d| read_trimmed(&d.join("style.txt")));
    let follows_windows = data_dir
        .as_deref()
        .and_then(|d| std::fs::read_to_string(d.join("windows-looks.txt")).ok())
        .is_some_and(|text| windows_looks_active(&text));
    let config_writable = data_dir.as_deref().is_some_and(colors_writable);
    WinrustStatus {
        supported: true,
        installed,
        running: installed && process_running("topbar.exe"),
        version: read_trimmed(&program_files.join("WinRust").join("version.txt")),
        style,
        explorer_replaced: explorer_replaced(&program_files),
        config_writable,
        follows_windows,
    }
}

/// Returns the WinRust topbar integration status.
#[tauri::command]
pub fn winrust_status() -> WinrustStatus {
    detect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_looks_requires_both_entries() {
        assert!(windows_looks_active("light=Day\ndark=Night\n"));
        assert!(windows_looks_active("light=Day\r\ndark=Night"));
        assert!(!windows_looks_active("light=Day\n"));
        assert!(!windows_looks_active("dark=\nlight=Day\n"));
        assert!(!windows_looks_active(""));
    }

    #[test]
    fn read_trimmed_drops_empty_files() {
        let dir = std::env::temp_dir().join(format!("ai00-winrust-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("version.txt");
        assert_eq!(read_trimmed(&path), None);
        let _ = std::fs::write(&path, " v0.8.6 \n");
        assert_eq!(read_trimmed(&path), Some("v0.8.6".to_string()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
