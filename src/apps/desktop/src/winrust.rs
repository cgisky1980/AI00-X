//! WinRust topbar integration.
//!
//! WinRust (https://github.com/Lemxy/WinRust, MIT/Apache-2.0) ships a file-driven
//! taskbar replacement (`topbar`). This module detects its installation state,
//! hosts lifecycle management (download / install / uninstall / trial) and
//! (in a later phase) syncs Ai00-X skin colours into
//! `%ProgramData%\WinRust\colors.txt`.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Latest Windows installer published by the WinRust project.
const RELEASES_LATEST_EXE: &str =
    "https://github.com/Lemxy/WinRust/releases/latest/download/WinRust.exe";
const INSTALL_ARGS: &str = "install topbar --yes";
const UNINSTALL_ARGS: &str = "uninstall topbar";
const TRIAL_ARGS: &str = "try 15";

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

/// A downloaded (or cached) official WinRust installer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct WinrustInstaller {
    pub path: String,
    pub version: Option<String>,
    pub sha256: String,
    pub cached: bool,
}

/// Request for install / trial actions.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct WinrustInstallRequest {
    pub exe_path: Option<String>,
}

/// Ai00-X skin seeds needed to colour the WinRust topbar.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WinrustSkinSeeds {
    pub surface: String,
    pub ink: String,
    pub muted: String,
    pub accent: String,
}

/// Request to sync the current Ai00-X skin into `colors.txt`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WinrustSkinRequest {
    #[serde(default)]
    pub name: String,
    pub seeds: WinrustSkinSeeds,
}

/// Outcome of a skin colour sync; `applied == false` is not an error.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct WinrustApplyResult {
    pub applied: bool,
    pub reason: Option<String>,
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

/// `true` when the WinRust `topbar` component is installed.
fn topbar_installed(program_files: &Path) -> bool {
    program_files.join("topbar").join("topbar.exe").is_file()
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
    let installed = topbar_installed(&program_files);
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

/// Local cache for downloaded WinRust installers.
fn installer_cache_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(|p| PathBuf::from(p).join("com.ai00-x.desktop").join("winrust"))
        .unwrap_or_else(|| std::env::temp_dir().join("ai00-x-winrust"))
}

/// Extracts the release tag from the redirected asset URL
/// (`.../releases/download/v0.8.6/WinRust.exe` -> `v0.8.6`).
fn version_from_release_url(url: &str) -> Option<String> {
    let rest = url.split("/releases/download/").nth(1)?;
    let tag = rest.split('/').next()?.trim();
    if tag.is_empty() || tag == "latest" {
        None
    } else {
        Some(tag.to_string())
    }
}

fn sanitize_tag(tag: &str) -> String {
    tag.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        .collect()
}

fn validate_installer(path: &Path) -> Result<(), String> {
    if path.is_file() {
        Ok(())
    } else {
        Err(format!("WinRust installer not found: {}", path.display()))
    }
}

/// Newest `WinRust-*.exe` in the local cache, if any.
fn cached_installer() -> Option<PathBuf> {
    let dir = installer_cache_dir();
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    let entries = std::fs::read_dir(&dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        let is_candidate = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("WinRust") && n.ends_with(".exe"));
        if !is_candidate || !path.is_file() {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        if best.as_ref().is_none_or(|(at, _)| modified > *at) {
            best = Some((modified, path));
        }
    }
    best.map(|(_, path)| path)
}

/// Installed installer copy kept up to date by WinRust's own updater.
fn installed_installer() -> Option<PathBuf> {
    let path = program_files_dir()?.join("WinRust").join("WinRust.exe");
    path.is_file().then_some(path)
}

/// Runs `exe` with `args` elevated (UAC). When `wait` is set, blocks until the
/// process exits and returns its exit code.
#[cfg(target_os = "windows")]
fn shell_execute_ex(exe: &Path, args: &str, wait: bool) -> Result<Option<u32>, String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject, INFINITE};
    use windows::Win32::UI::Shell::{ShellExecuteExW, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW};
    use windows::Win32::UI::WindowsAndMessaging::SW_HIDE;

    let wide = |s: &str| -> Vec<u16> {
        OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    };
    let verb = wide("runas");
    let file: Vec<u16> = exe
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let params = wide(args);
    let mut info = SHELLEXECUTEINFOW {
        cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOCLOSEPROCESS,
        lpVerb: PCWSTR(verb.as_ptr()),
        lpFile: PCWSTR(file.as_ptr()),
        lpParameters: PCWSTR(params.as_ptr()),
        nShow: SW_HIDE.0,
        ..Default::default()
    };
    // SAFETY: all pointed-to UTF-16 buffers are alive for the duration of the call.
    if let Err(error) = unsafe { ShellExecuteExW(&mut info) } {
        // HRESULT_FROM_WIN32(ERROR_CANCELLED): the user dismissed the UAC prompt.
        if error.code().0 as u32 == 0x8007_04C7 {
            return Err("UAC elevation was cancelled".to_string());
        }
        return Err(format!("ShellExecuteEx failed: {error}"));
    }
    if !wait || info.hProcess.0.is_null() {
        if !info.hProcess.0.is_null() {
            let _ = unsafe { CloseHandle(info.hProcess) };
        }
        return Ok(None);
    }
    // SAFETY: hProcess is a valid process handle returned by ShellExecuteExW.
    let waited = unsafe { WaitForSingleObject(info.hProcess, INFINITE) };
    let mut exit_code: u32 = 0;
    let exit_result = unsafe { GetExitCodeProcess(info.hProcess, &mut exit_code) };
    let _ = unsafe { CloseHandle(info.hProcess) };
    if waited != WAIT_OBJECT_0 {
        return Err(format!("waiting for WinRust installer failed: {waited:?}"));
    }
    exit_result.map_err(|error| format!("reading WinRust exit code failed: {error}"))?;
    Ok(Some(exit_code))
}

#[cfg(not(target_os = "windows"))]
fn shell_execute_ex(_exe: &Path, _args: &str, _wait: bool) -> Result<Option<u32>, String> {
    Err("WinRust integration is only supported on Windows".to_string())
}

async fn fetch_installer() -> Result<WinrustInstaller, String> {
    if !cfg!(target_os = "windows") {
        return Err("WinRust integration is only supported on Windows".to_string());
    }
    use sha2::{Digest, Sha256};

    let client = reqwest::Client::builder()
        .user_agent("Ai00-X-Desktop")
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let response = client
        .get(RELEASES_LATEST_EXE)
        .send()
        .await
        .map_err(|e| format!("Failed to download WinRust installer: {e}"))?;
    if !response.status().is_success() {
        return Err(format!(
            "Failed to download WinRust installer: HTTP {}",
            response.status()
        ));
    }
    let version = version_from_release_url(response.url().as_str());
    let cache_dir = installer_cache_dir();
    std::fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("Failed to create installer cache: {e}"))?;
    let file_name = match version.as_deref().map(sanitize_tag) {
        Some(tag) if !tag.is_empty() => format!("WinRust-{tag}.exe"),
        _ => "WinRust-latest.exe".to_string(),
    };
    let path = cache_dir.join(file_name);
    let cached = path.is_file();
    if !cached {
        let bytes = response
            .bytes()
            .await
            .map_err(|e| format!("Failed to read WinRust installer: {e}"))?;
        let tmp = path.with_extension("exe.part");
        std::fs::write(&tmp, &bytes)
            .map_err(|e| format!("Failed to save WinRust installer: {e}"))?;
        std::fs::rename(&tmp, &path)
            .map_err(|e| format!("Failed to store WinRust installer: {e}"))?;
    }
    let data =
        std::fs::read(&path).map_err(|e| format!("Failed to read WinRust installer: {e}"))?;
    let sha256 = format!("{:x}", Sha256::digest(&data));
    Ok(WinrustInstaller {
        path: path.to_string_lossy().to_string(),
        version,
        sha256,
        cached,
    })
}

fn install_blocking(request: WinrustInstallRequest) -> Result<WinrustStatus, String> {
    if !cfg!(target_os = "windows") {
        return Err("WinRust integration is only supported on Windows".to_string());
    }
    let Some(program_files) = program_files_dir() else {
        return Err("ProgramFiles directory is not available".to_string());
    };
    if explorer_replaced(&program_files) {
        return Err(
            "WinRust rust-explorer / rs-shell is installed and conflicts with the Ai00-X desktop replacement; remove it first"
                .to_string(),
        );
    }
    let exe = match request.exe_path.as_deref().map(str::trim) {
        Some(path) if !path.is_empty() => PathBuf::from(path),
        _ => return Err("WinRust installer path is required".to_string()),
    };
    validate_installer(&exe)?;
    let code = shell_execute_ex(&exe, INSTALL_ARGS, true)?;
    match code {
        Some(0) => {
            let status = detect();
            if status.installed {
                Ok(status)
            } else {
                Err("WinRust installer finished but topbar.exe was not found".to_string())
            }
        }
        Some(other) => Err(format!("WinRust installer exited with code {other}")),
        None => Err("WinRust installer did not report an exit code".to_string()),
    }
}

fn uninstall_blocking() -> Result<WinrustStatus, String> {
    if !cfg!(target_os = "windows") {
        return Err("WinRust integration is only supported on Windows".to_string());
    }
    let Some(program_files) = program_files_dir() else {
        return Err("ProgramFiles directory is not available".to_string());
    };
    if !topbar_installed(&program_files) {
        return Ok(detect());
    }
    let exe = installed_installer()
        .or_else(cached_installer)
        .ok_or_else(|| "WinRust installer not found; cannot uninstall topbar".to_string())?;
    validate_installer(&exe)?;
    let code = shell_execute_ex(&exe, UNINSTALL_ARGS, true)?;
    match code {
        Some(0) => Ok(detect()),
        Some(other) => Err(format!("WinRust uninstaller exited with code {other}")),
        None => Err("WinRust uninstaller did not report an exit code".to_string()),
    }
}

fn try_blocking(request: WinrustInstallRequest) -> Result<(), String> {
    if !cfg!(target_os = "windows") {
        return Err("WinRust integration is only supported on Windows".to_string());
    }
    let Some(program_files) = program_files_dir() else {
        return Err("ProgramFiles directory is not available".to_string());
    };
    if topbar_installed(&program_files) {
        return Err("WinRust topbar is already installed; the trial is not needed".to_string());
    }
    let exe = match request.exe_path.as_deref().map(str::trim) {
        Some(path) if !path.is_empty() => PathBuf::from(path),
        _ => installed_installer()
            .or_else(cached_installer)
            .ok_or_else(|| "WinRust installer not found; download it first".to_string())?,
    };
    validate_installer(&exe)?;
    let _ = shell_execute_ex(&exe, TRIAL_ARGS, false)?;
    Ok(())
}

fn parse_hex_color(input: &str) -> Option<[u8; 3]> {
    let hex = input.trim().trim_start_matches('#');
    if hex.len() != 6 || !hex.is_ascii() {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([r, g, b])
}

/// Moves `a` toward `b` by `t` (0..1) per channel, rounded like WinRust's own `mix`.
fn mix_color(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let mix = |x: u8, y: u8| -> u8 {
        (f32::from(x) + (f32::from(y) - f32::from(x)) * t.clamp(0.0, 1.0)).round() as u8
    };
    [mix(a[0], b[0]), mix(a[1], b[1]), mix(a[2], b[2])]
}

fn hex_string(color: [u8; 3]) -> String {
    format!("{:02X}{:02X}{:02X}", color[0], color[1], color[2])
}

/// Maps Ai00-X skin seeds to the content of `%ProgramData%\WinRust\colors.txt`.
///
/// `bg` uses the skin surface; `line` / `hover` mix `bg` toward the ink, `active`
/// mixes `bg` toward the accent, matching the WinRust bar palette roles.
fn colors_from_seeds(seeds: &WinrustSkinSeeds) -> Result<String, String> {
    let parse = |label: &str, value: &str| -> Result<[u8; 3], String> {
        parse_hex_color(value).ok_or_else(|| format!("invalid {label} colour: {value}"))
    };
    let surface = parse("surface", &seeds.surface)?;
    let ink = parse("ink", &seeds.ink)?;
    let muted = parse("muted", &seeds.muted)?;
    let accent = parse("accent", &seeds.accent)?;
    let line = mix_color(surface, ink, 0.12);
    let hover = mix_color(surface, ink, 0.07);
    let active = mix_color(surface, accent, 0.16);
    Ok(format!(
        "bg={}\nline={}\nhover={}\nactive={}\naccent={}\ntext={}\ndim={}\n",
        hex_string(surface),
        hex_string(line),
        hex_string(hover),
        hex_string(active),
        hex_string(accent),
        hex_string(ink),
        hex_string(muted),
    ))
}

/// Tells every WinRust window to re-read its look files right away.
#[cfg(target_os = "windows")]
fn broadcast_style_changed() {
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::UI::WindowsAndMessaging::{
        PostMessageW, RegisterWindowMessageW, HWND_BROADCAST,
    };

    let name: Vec<u16> = "WinRustStyleChanged\0".encode_utf16().collect();
    // SAFETY: `name` is a valid null-terminated UTF-16 string.
    let message = unsafe { RegisterWindowMessageW(PCWSTR(name.as_ptr())) };
    if message != 0 {
        let _ = unsafe { PostMessageW(Some(HWND_BROADCAST), message, WPARAM(0), LPARAM(0)) };
    }
}

#[cfg(not(target_os = "windows"))]
fn broadcast_style_changed() {}

fn apply_skin_blocking(request: WinrustSkinRequest) -> WinrustApplyResult {
    if !cfg!(target_os = "windows") {
        return WinrustApplyResult {
            applied: false,
            reason: Some("unsupported".to_string()),
        };
    }
    let Some(dir) = winrust_data_dir() else {
        return WinrustApplyResult {
            applied: false,
            reason: Some("not_installed".to_string()),
        };
    };
    if !dir.is_dir() {
        return WinrustApplyResult {
            applied: false,
            reason: Some("not_installed".to_string()),
        };
    }
    let content = match colors_from_seeds(&request.seeds) {
        Ok(content) => content,
        Err(error) => {
            log::warn!("WinRust skin sync rejected: {error}");
            return WinrustApplyResult {
                applied: false,
                reason: Some(error),
            };
        }
    };
    if let Err(error) = std::fs::write(dir.join("colors.txt"), content) {
        log::warn!("WinRust colors.txt is not writable: {error}");
        return WinrustApplyResult {
            applied: false,
            reason: Some("not_writable".to_string()),
        };
    }
    broadcast_style_changed();
    log::info!("WinRust topbar colours synced from skin '{}'", request.name);
    WinrustApplyResult {
        applied: true,
        reason: None,
    }
}

/// Returns the WinRust topbar integration status.
#[tauri::command]
pub fn winrust_status() -> WinrustStatus {
    detect()
}

/// Downloads (or reuses the cached) latest official WinRust installer.
#[tauri::command]
pub async fn winrust_fetch_installer() -> Result<WinrustInstaller, String> {
    fetch_installer().await
}

/// Installs the WinRust `topbar` component (elevated, waits for the installer).
#[tauri::command]
pub async fn winrust_install(request: WinrustInstallRequest) -> Result<WinrustStatus, String> {
    tauri::async_runtime::spawn_blocking(move || install_blocking(request))
        .await
        .map_err(|e| format!("WinRust install task failed: {e}"))?
}

/// Uninstalls the WinRust `topbar` component and restores the Windows taskbar.
#[tauri::command]
pub async fn winrust_uninstall() -> Result<WinrustStatus, String> {
    tauri::async_runtime::spawn_blocking(uninstall_blocking)
        .await
        .map_err(|e| format!("WinRust uninstall task failed: {e}"))?
}

/// Starts the 15-minute WinRust topbar trial (elevated, returns immediately).
#[tauri::command]
pub async fn winrust_try(request: WinrustInstallRequest) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || try_blocking(request))
        .await
        .map_err(|e| format!("WinRust trial task failed: {e}"))?
}

/// Writes the current Ai00-X skin colours into `%ProgramData%\WinRust\colors.txt`.
#[tauri::command]
pub async fn winrust_apply_skin(request: WinrustSkinRequest) -> Result<WinrustApplyResult, String> {
    tauri::async_runtime::spawn_blocking(move || apply_skin_blocking(request))
        .await
        .map_err(|e| format!("WinRust skin sync task failed: {e}"))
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

    #[test]
    fn release_tag_is_parsed_from_asset_url() {
        assert_eq!(
            version_from_release_url(
                "https://github.com/Lemxy/WinRust/releases/download/v0.8.6/WinRust.exe"
            ),
            Some("v0.8.6".to_string())
        );
        assert_eq!(
            version_from_release_url(
                "https://github.com/Lemxy/WinRust/releases/download/latest/WinRust.exe"
            ),
            None
        );
        assert_eq!(
            version_from_release_url("https://github.com/Lemxy/WinRust/releases/latest"),
            None
        );
    }

    #[test]
    fn tag_sanitizer_blocks_path_characters() {
        assert_eq!(sanitize_tag("v0.8.6"), "v0.8.6");
        assert_eq!(sanitize_tag("../../evil"), "....evil");
    }

    #[test]
    fn colors_from_seeds_maps_obsidian_atelier() {
        let seeds = WinrustSkinSeeds {
            surface: "#17181d".to_string(),
            ink: "#f3f1ec".to_string(),
            muted: "#92949e".to_string(),
            accent: "#e2b76b".to_string(),
        };
        assert_eq!(
            colors_from_seeds(&seeds),
            Ok("bg=17181D\nline=313236\nhover=26272B\nactive=373129\naccent=E2B76B\ntext=F3F1EC\ndim=92949E\n".to_string())
        );
    }

    #[test]
    fn colors_from_seeds_rejects_bad_hex() {
        let seeds = WinrustSkinSeeds {
            surface: "#17".to_string(),
            ink: "#f3f1ec".to_string(),
            muted: "#92949e".to_string(),
            accent: "#e2b76b".to_string(),
        };
        assert!(colors_from_seeds(&seeds).is_err());
    }
}
