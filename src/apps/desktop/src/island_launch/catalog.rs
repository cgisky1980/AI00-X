//! 本机可启动目标目录与候选解析。
//!
//! 解析顺序（与二期计划一致）：
//! 1. 个人叫法（在 API 层先查 `aliases`）；
//! 2. 内置语义：系统默认浏览器、品牌浏览器、系统工具、Ai00-X 内置窗口；
//! 3. 当天使用前 8 + 近 7 天补足的使用记录；
//! 4. 开始菜单 / 桌面快捷方式完整目录。
//!
//! 品牌名与系统默认入口优先于使用时长；只有「我常用的浏览器」才按用量排序。

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::island_launch::rules::normalize_phrase;
use crate::island_launch::{LaunchTarget, TargetKind};

/// 解析结果。
#[derive(Debug, Clone)]
pub enum Resolution {
    One(LaunchTarget),
    Many(Vec<LaunchTarget>),
    None,
}

/// 快捷方式目录缓存时长。应用目录变化时最多滞后一分钟。
const CATALOG_TTL: Duration = Duration::from_secs(60);
/// 磁盘索引的新鲜度；过期时先返回旧索引，再后台刷新。
const DISK_CACHE_TTL: Duration = Duration::from_secs(600);

type CatalogCache = Mutex<Option<(Instant, Vec<LaunchTarget>)>>;

static CATALOG_CACHE: OnceLock<CatalogCache> = OnceLock::new();
static UWP_CACHE: OnceLock<CatalogCache> = OnceLock::new();
static MENU_REFRESHING: AtomicBool = AtomicBool::new(false);
static APPS_FOLDER_REFRESHING: AtomicBool = AtomicBool::new(false);

fn catalog_cache() -> &'static CatalogCache {
    CATALOG_CACHE.get_or_init(|| Mutex::new(None))
}

fn uwp_cache() -> &'static CatalogCache {
    UWP_CACHE.get_or_init(|| Mutex::new(None))
}

#[derive(Serialize, Deserialize)]
struct DiskIndex {
    version: u32,
    scanned_at: u64,
    apps: Vec<LaunchTarget>,
}

fn index_dir() -> PathBuf {
    if let Some(path) = std::env::var_os("AI00_X_ISLAND_INDEX_DIR") {
        return PathBuf::from(path);
    }
    ai00_x_core::infrastructure::get_path_manager_arc().user_data_dir()
}

fn load_disk_index(name: &str) -> Option<(bool, Vec<LaunchTarget>)> {
    let path = index_dir().join(name);
    let raw = std::fs::read_to_string(&path).ok()?;
    let index: DiskIndex = match serde_json::from_str(&raw) {
        Ok(index) => index,
        Err(error) => {
            log::warn!(
                "island_launch: app index is corrupt at {}: {}",
                path.display(),
                error
            );
            return None;
        }
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let age = now.saturating_sub(index.scanned_at);
    let fresh = age < DISK_CACHE_TTL.as_secs();
    log::debug!(
        "island_launch: loaded app index {} ({} apps, age={}s, fresh={})",
        path.display(),
        index.apps.len(),
        age,
        fresh
    );
    Some((fresh, index.apps))
}

fn save_disk_index(name: &str, apps: &[LaunchTarget]) {
    let path = index_dir().join(name);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let scanned_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let index = DiskIndex {
        version: 1,
        scanned_at,
        apps: apps.to_vec(),
    };
    let Ok(payload) = serde_json::to_string_pretty(&index) else {
        return;
    };
    let temp = path.with_extension("json.tmp");
    if std::fs::write(&temp, payload).is_err() {
        return;
    }
    if std::fs::rename(&temp, &path).is_err() {
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::rename(&temp, &path);
    }
}

const MENU_INDEX: &str = "island_start_menu_apps.json";
const APPS_FOLDER_INDEX: &str = "island_apps_folder.json";

fn store_catalog_cache(cache: &CatalogCache, apps: Vec<LaunchTarget>) {
    match cache.lock() {
        Ok(mut slot) => *slot = Some((Instant::now(), apps)),
        Err(poisoned) => *poisoned.into_inner() = Some((Instant::now(), apps)),
    }
}

#[cfg(windows)]
fn refresh_menu_async() {
    if MENU_REFRESHING.swap(true, Ordering::AcqRel) {
        return;
    }
    std::thread::spawn(|| {
        let apps = scan_shortcuts();
        save_disk_index(MENU_INDEX, &apps);
        store_catalog_cache(catalog_cache(), apps);
        MENU_REFRESHING.store(false, Ordering::Release);
    });
}

#[cfg(windows)]
fn refresh_apps_folder_async() {
    if APPS_FOLDER_REFRESHING.swap(true, Ordering::AcqRel) {
        return;
    }
    std::thread::spawn(|| {
        let apps = scan_uwp_apps();
        save_disk_index(APPS_FOLDER_INDEX, &apps);
        store_catalog_cache(uwp_cache(), apps);
        APPS_FOLDER_REFRESHING.store(false, Ordering::Release);
    });
}

/// 解析一个目标描述。
pub fn resolve(
    query: &str,
    usage: Option<&crate::usage_stats::storage::UsageStatsStore>,
) -> Resolution {
    let normalized = normalize_phrase(query);
    if normalized.is_empty() {
        return Resolution::None;
    }

    if let Some(resolution) = builtin(&normalized, usage) {
        return resolution;
    }

    let usage_apps = usage_candidates(usage);
    let menu_apps = start_menu_apps();
    let usage_hits = match_targets(&normalized, &usage_apps);
    let menu_hits = match_targets(&normalized, &menu_apps);

    let mut merged = usage_hits;
    let mut seen: HashSet<String> = merged.iter().map(|target| target.id.clone()).collect();
    for target in menu_hits {
        if seen.insert(target.id.clone()) {
            merged.push(target);
        }
    }
    // Store 应用通常没有开始菜单 .lnk；前几层都没命中时才启动 PowerShell
    // 读取 `Get-StartApps`（缓存 5 分钟），避免每次启动都付进程启动成本。
    if merged.is_empty() {
        for target in match_targets(&normalized, &uwp_apps()) {
            if seen.insert(target.id.clone()) {
                merged.push(target);
            }
        }
    }
    // 最后再做一次轻量模糊匹配，容忍 ASR 少一个字/错一个字；
    // 只在明显优于第二名时采用，否则仍展示候选。
    if merged.is_empty() && normalized.chars().count() >= 3 {
        let mut pool = usage_apps;
        pool.extend(menu_apps);
        for target in fuzzy_targets(&normalized, &pool) {
            if seen.insert(target.id.clone()) {
                merged.push(target);
            }
        }
    }
    let mut resolution = choose_by_usage(&normalized, merged);
    match &mut resolution {
        Resolution::One(target) => enrich_shortcut(target),
        Resolution::Many(candidates) => candidates.iter_mut().for_each(enrich_shortcut),
        Resolution::None => {}
    }
    resolution
}

/// 本机程序目录中的可识别应用名（开始菜单快捷方式 + UWP 应用，含显示名与进程名）。
/// 供路由规则作为权重/提示信号，避免在规则里维护预设应用名单。
pub fn installed_app_names() -> Vec<String> {
    let mut seen = HashSet::new();
    let mut names = Vec::new();
    let mut add = |raw: &str| {
        let cleaned = raw.trim().to_lowercase();
        if cleaned.chars().count() >= 2 && seen.insert(cleaned.clone()) {
            names.push(cleaned);
        }
    };
    for target in start_menu_apps().into_iter().chain(uwp_apps()) {
        add(&target.label);
        if let Some(process) = target.process_name.as_deref() {
            let stem = Path::new(process)
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or(process);
            add(stem);
        }
    }
    names
}

/// 快捷方式补全目标进程名，供“已运行窗口”聚焦使用；启动仍走 .lnk 本身。
pub fn enrich_shortcut(target: &mut LaunchTarget) {
    if target.kind != TargetKind::Shortcut {
        return;
    }
    let Some(path) = target.path.as_deref() else {
        return;
    };
    if !path.to_lowercase().ends_with(".lnk") {
        return;
    }
    if let Some(exe) = resolve_shortcut_target(path) {
        if let Some(name) = Path::new(&exe).file_name() {
            target.process_name = Some(name.to_string_lossy().to_string());
        }
    }
}

/// 解析 `.lnk` 目标 exe；`.url` 或其他失败返回 `None`。
#[cfg(windows)]
pub fn resolve_shortcut_target(path: &str) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStrExt;

    use windows::core::{Interface, PCWSTR, PWSTR};
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, IPersistFile, CLSCTX_INPROC_SERVER,
        COINIT_APARTMENTTHREADED, STGM_READ,
    };
    use windows::Win32::UI::Shell::{IShellLinkW, ShellLink};

    if !path.to_lowercase().ends_with(".lnk") {
        return None;
    }
    let wide: Vec<u16> = std::ffi::OsStr::new(path)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: COM is initialized for this call and balanced by CoUninitialize;
    // the wide path is null-terminated; GetPath writes into a fixed buffer
    // whose length is passed to the shell link vtable.
    unsafe {
        let initialized = CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok().is_ok();
        let result = (|| -> Option<PathBuf> {
            let link: IShellLinkW =
                CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER).ok()?;
            let persist: IPersistFile = link.cast().ok()?;
            persist.Load(PCWSTR(wide.as_ptr()), STGM_READ).ok()?;
            let mut buffer = [0u16; 1024];
            let vtbl = Interface::vtable(&link);
            let hr = (vtbl.GetPath)(
                Interface::as_raw(&link),
                PWSTR(buffer.as_mut_ptr()),
                buffer.len() as i32,
                std::ptr::null_mut(),
                0,
            );
            hr.ok().ok()?;
            let len = buffer
                .iter()
                .position(|ch| *ch == 0)
                .unwrap_or(buffer.len());
            if len == 0 {
                return None;
            }
            Some(PathBuf::from(String::from_utf16_lossy(&buffer[..len])))
        })();
        if initialized {
            CoUninitialize();
        }
        result
    }
}

#[cfg(not(windows))]
pub fn resolve_shortcut_target(_path: &str) -> Option<PathBuf> {
    None
}

/// Damerau-Levenshtein 相似度（0..1）：允许一次错字或相邻换位。
fn string_similarity(left: &str, right: &str) -> f64 {
    let left: Vec<char> = left.chars().filter(|ch| !ch.is_whitespace()).collect();
    let right: Vec<char> = right.chars().filter(|ch| !ch.is_whitespace()).collect();
    if left.is_empty() || right.is_empty() {
        return if left == right { 1.0 } else { 0.0 };
    }
    let mut dp = vec![vec![0usize; right.len() + 1]; left.len() + 1];
    for (i, row) in dp.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=left.len() {
        for j in 1..=right.len() {
            let cost = usize::from(left[i - 1] != right[j - 1]);
            let mut value = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && left[i - 1] == right[j - 2] && left[i - 2] == right[j - 1] {
                value = value.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = value;
        }
    }
    let distance = dp[left.len()][right.len()];
    1.0 - distance as f64 / left.len().max(right.len()) as f64
}

fn fuzzy_targets(query: &str, targets: &[LaunchTarget]) -> Vec<LaunchTarget> {
    let mut scored: Vec<(f64, LaunchTarget)> = targets
        .iter()
        .filter_map(|target| {
            let score = string_similarity(query, &normalize_phrase(&target.label));
            (score >= 0.75).then(|| (score, target.clone()))
        })
        .collect();
    if scored.is_empty() {
        return Vec::new();
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.label.chars().count().cmp(&b.1.label.chars().count()))
    });
    if scored.len() == 1 || scored[0].0 - scored[1].0 >= 0.08 {
        return vec![scored.remove(0).1];
    }
    scored.truncate(3);
    scored.into_iter().map(|(_, target)| target).collect()
}

/// 个人叫法保存后，用同一目标解析器回放。
pub fn resolve_alias_target(
    target_query: &str,
    usage: Option<&crate::usage_stats::storage::UsageStatsStore>,
) -> Resolution {
    resolve(target_query, usage)
}

fn enrich_duplicate_labels(candidates: &mut [LaunchTarget]) {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for target in candidates.iter() {
        *counts.entry(normalize_phrase(&target.label)).or_default() += 1;
    }
    for target in candidates.iter_mut() {
        if counts
            .get(&normalize_phrase(&target.label))
            .copied()
            .unwrap_or(0)
            > 1
        {
            enrich_shortcut(target);
        }
    }
}

fn target_identity(target: &LaunchTarget) -> (String, String) {
    let process = target
        .process_name
        .as_deref()
        .map(|name| name.to_lowercase())
        .filter(|name| !name.is_empty())
        .or_else(|| target.path.as_deref().map(|path| path.to_lowercase()))
        .unwrap_or_default();
    (normalize_phrase(&target.label), process)
}

fn choose_by_usage(query: &str, mut candidates: Vec<LaunchTarget>) -> Resolution {
    if candidates.is_empty() {
        return Resolution::None;
    }
    // 同名候选先补全快捷方式目标进程名，再按「名称 + 进程/路径」去重：
    // 同一应用的 exe 与 .lnk 合并；同名不同程序保留候选。
    enrich_duplicate_labels(&mut candidates);
    let exact: Vec<LaunchTarget> = candidates
        .iter()
        .filter(|target| normalize_phrase(&target.label) == query)
        .cloned()
        .collect();
    if exact.len() == 1 {
        return Resolution::One(exact[0].clone());
    }
    if !exact.is_empty() {
        candidates = exact;
    }
    candidates.sort_by(|a, b| {
        let rank_a = normalize_phrase(&a.label) == query;
        let rank_b = normalize_phrase(&b.label) == query;
        rank_b
            .cmp(&rank_a)
            .then_with(|| a.label.chars().count().cmp(&b.label.chars().count()))
            .then_with(|| b.usage_secs.unwrap_or(0).cmp(&a.usage_secs.unwrap_or(0)))
    });
    let mut identities = HashSet::new();
    candidates.retain(|target| identities.insert(target_identity(target)));
    if candidates.len() == 1 {
        return Resolution::One(candidates.remove(0));
    }
    // 通用「常用」问法允许按用量直接选第一；具体应用名仍展示候选。
    let usage_query = query.contains("常用") || query.contains("经常") || query.contains("天天");
    if usage_query {
        let top = &candidates[0];
        let second_secs = candidates
            .get(1)
            .and_then(|target| target.usage_secs)
            .unwrap_or(0);
        if top.usage_secs.unwrap_or(0) >= (second_secs as f64 * 1.3) as i64 {
            return Resolution::One(top.clone());
        }
    }
    Resolution::Many(candidates)
}

fn match_targets(query: &str, targets: &[LaunchTarget]) -> Vec<LaunchTarget> {
    let mut exact = Vec::new();
    let mut contains = Vec::new();
    let mut reverse = Vec::new();
    for target in targets {
        let label = normalize_phrase(&target.label);
        let process = normalize_phrase(target.process_name.as_deref().unwrap_or(""));
        if label == query || process == query {
            exact.push(target.clone());
        } else if label.contains(query) || process.contains(query) {
            contains.push(target.clone());
        } else if label.chars().count() >= 2 && query.contains(&label) {
            reverse.push(target.clone());
        }
    }
    exact.extend(contains);
    exact.extend(reverse);
    exact
}

fn browser_candidates(
    usage: Option<&crate::usage_stats::storage::UsageStatsStore>,
) -> Vec<LaunchTarget> {
    let usage_apps = usage_candidates(usage);
    let mut browsers: Vec<LaunchTarget> =
        usage_apps.into_iter().filter(is_browser_target).collect();
    for target in [
        brand_target("Chrome"),
        brand_target("Edge"),
        brand_target("Firefox"),
    ]
    .into_iter()
    .flatten()
    {
        if !browsers.iter().any(|existing| existing.id == target.id) {
            browsers.push(target);
        }
    }
    browsers.sort_by(|a, b| {
        b.usage_secs
            .unwrap_or(0)
            .cmp(&a.usage_secs.unwrap_or(0))
            .then_with(|| a.label.cmp(&b.label))
    });
    browsers.dedup_by(|a, b| a.id == b.id);
    browsers
}

fn is_browser_target(target: &LaunchTarget) -> bool {
    let label = target.label.to_lowercase();
    let process = target.process_name.as_deref().unwrap_or("").to_lowercase();
    let path = target.path.as_deref().unwrap_or("").to_lowercase();
    [
        "chrome",
        "msedge",
        "edge",
        "firefox",
        "opera",
        "brave",
        "vivaldi",
        "browser",
        "浏览器",
    ]
    .iter()
    .any(|name| label.contains(name) || process.contains(name) || path.contains(name))
}

/// 内置语义解析。返回 `Some(Resolution::None)` 表示明确匹配但目标不可用。
fn builtin(
    query: &str,
    usage: Option<&crate::usage_stats::storage::UsageStatsStore>,
) -> Option<Resolution> {
    // 个人叫法没有命中时的「工作浏览器」：先列候选，不直接假定默认浏览器。
    if matches!(query, "工作浏览器" | "办公浏览器" | "我的浏览器") {
        return Some(installed_browser_resolution(usage, true));
    }
    // 「常用浏览器」按使用记录排序；前两名接近时仍展示候选。
    if matches!(query, "常用浏览器" | "我常用的浏览器" | "我经常用的浏览器") {
        return Some(installed_browser_resolution(usage, false));
    }
    if query == "浏览器" || query == "browser" || query == "默认浏览器" || query == "网页浏览器"
    {
        return Some(Resolution::One(LaunchTarget::default_browser()));
    }
    if query.contains("火狐") || query.contains("firefox") {
        return Some(match brand_target("Firefox") {
            Some(target) => Resolution::One(target),
            None => Resolution::None,
        });
    }
    if query.contains("chrome") || query.contains("谷歌浏览器") {
        return Some(match brand_target("Chrome") {
            Some(target) => Resolution::One(target),
            None => Resolution::None,
        });
    }
    if query.contains("edge") || query.contains("微软浏览器") {
        return Some(match brand_target("Edge") {
            Some(target) => Resolution::One(target),
            None => Resolution::None,
        });
    }

    // Ai00-X 内置窗口。
    let app_window = match query {
        "工作台" | "工作区" | "工作台窗口" => Some(("工作台", "workbench")),
        "设置" | "偏好设置" => Some(("设置", "settings")),
        "音乐" | "音乐窗口" => Some(("音乐", "music")),
        "社区" | "社区窗口" => Some(("社区", "community")),
        _ => None,
    };
    if let Some((label, window_id)) = app_window {
        return Some(Resolution::One(LaunchTarget::app_window(label, window_id)));
    }
    if query.contains("windows设置") || query.contains("系统设置") {
        return Some(Resolution::One(LaunchTarget::uri(
            "Windows 设置",
            "ms-settings:",
        )));
    }

    // 系统工具。
    let system = match query {
        "记事本" | "notepad" => Some(("记事本", "notepad.exe")),
        "计算器" | "calculator" | "calc" => Some(("计算器", "calc.exe")),
        "资源管理器" | "文件管理器" | "explorer" => Some(("资源管理器", "explorer.exe")),
        "终端" | "命令提示符" | "cmd" | "terminal" => Some(("终端", "cmd.exe")),
        "powershell" => Some(("PowerShell", "powershell.exe")),
        "任务管理器" | "task manager" | "taskmgr" => Some(("任务管理器", "taskmgr.exe")),
        "画图" | "paint" | "mspaint" => Some(("画图", "mspaint.exe")),
        "控制面板" | "control panel" => Some(("控制面板", "control.exe")),
        _ => None,
    };
    if let Some((label, exe)) = system {
        return Some(match system_exe(label, exe) {
            Some(target) => Resolution::One(target),
            None => Resolution::None,
        });
    }
    None
}

fn installed_browser_resolution(
    usage: Option<&crate::usage_stats::storage::UsageStatsStore>,
    ask_when_multiple: bool,
) -> Resolution {
    let all = browser_candidates(usage);
    if all.is_empty() {
        return Resolution::One(default_browser().unwrap_or_else(LaunchTarget::default_browser));
    }
    if all.len() == 1 {
        return Resolution::One(all[0].clone());
    }
    if ask_when_multiple {
        return Resolution::Many(all);
    }
    let mut used: Vec<LaunchTarget> = all
        .into_iter()
        .filter(|target| target.usage_secs.unwrap_or(0) > 0)
        .collect();
    if used.is_empty() {
        // 统计关闭或还没有记录：不猜，交给用户点选。
        return installed_browser_resolution_fallback();
    }
    if used.len() == 1 {
        return Resolution::One(used.remove(0));
    }
    used.sort_by_key(|target| std::cmp::Reverse(target.usage_secs.unwrap_or(0)));
    let top = used[0].usage_secs.unwrap_or(0);
    let second = used
        .get(1)
        .and_then(|target| target.usage_secs)
        .unwrap_or(0);
    if top >= (second as f64 * 1.3) as i64 {
        Resolution::One(used.remove(0))
    } else {
        used.truncate(3);
        Resolution::Many(used)
    }
}

fn installed_browser_resolution_fallback() -> Resolution {
    let installed = ["Chrome", "Edge", "Firefox"]
        .into_iter()
        .filter_map(brand_target)
        .collect::<Vec<_>>();
    if installed.is_empty() {
        Resolution::One(LaunchTarget::default_browser())
    } else if installed.len() == 1 {
        Resolution::One(installed[0].clone())
    } else {
        Resolution::Many(installed)
    }
}

fn brand_target(brand: &str) -> Option<LaunchTarget> {
    for path in brand_paths(brand) {
        if path.exists() {
            return Some(LaunchTarget::exe(
                brand,
                path.to_string_lossy().to_string(),
                "builtin",
            ));
        }
    }
    // 品牌未装在常见目录时退回开始菜单（Office 风格安装最常见）。
    let query = normalize_phrase(brand);
    start_menu_apps().into_iter().find(|target| {
        let label = normalize_phrase(&target.label);
        label.contains(&query) && is_browser_target(target)
    })
}

fn brand_paths(brand: &str) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let program_files =
        std::env::var("ProgramFiles").unwrap_or_else(|_| "C:\\Program Files".into());
    let program_files_x86 =
        std::env::var("ProgramFiles(x86)").unwrap_or_else(|_| "C:\\Program Files (x86)".into());
    let local_app_data = std::env::var("LOCALAPPDATA").unwrap_or_default();
    let candidates: &[(&str, &[&str])] = match brand {
        "Chrome" => &[
            ("pf", &["Google", "Chrome", "Application", "chrome.exe"]),
            ("pf86", &["Google", "Chrome", "Application", "chrome.exe"]),
            ("local", &["Google", "Chrome", "Application", "chrome.exe"]),
        ],
        "Edge" => &[
            ("pf86", &["Microsoft", "Edge", "Application", "msedge.exe"]),
            ("pf", &["Microsoft", "Edge", "Application", "msedge.exe"]),
        ],
        "Firefox" => &[
            ("pf", &["Mozilla Firefox", "firefox.exe"]),
            ("pf86", &["Mozilla Firefox", "firefox.exe"]),
        ],
        _ => &[],
    };
    for (root, parts) in candidates {
        let base = match *root {
            "pf" => &program_files,
            "pf86" => &program_files_x86,
            "local" => &local_app_data,
            _ => continue,
        };
        if base.is_empty() {
            continue;
        }
        let mut path = PathBuf::from(base);
        for part in *parts {
            path = path.join(part);
        }
        paths.push(path);
    }
    paths
}

fn system_exe(label: &str, exe: &str) -> Option<LaunchTarget> {
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into());
    let roots = [
        PathBuf::from(&windir).join("System32"),
        PathBuf::from(&windir),
    ];
    for root in roots {
        let path = root.join(exe);
        if path.exists() {
            return Some(LaunchTarget::exe(
                label,
                path.to_string_lossy().to_string(),
                "builtin",
            ));
        }
    }
    None
}

/// 读取系统默认浏览器（Windows 注册表 `UrlAssociations\http\UserChoice`）。
pub fn default_browser() -> Option<LaunchTarget> {
    #[cfg(windows)]
    {
        let prog_id = read_registry_string(
            RegistryRoot::CurrentUser,
            "Software\\Microsoft\\Windows\\Shell\\Associations\\UrlAssociations\\http\\UserChoice",
            Some("ProgId"),
        )?;
        let command_key = format!("{prog_id}\\shell\\open\\command");
        let command = read_registry_string(RegistryRoot::ClassesRoot, &command_key, None)?;
        let path = parse_command_path(&command)?;
        if Path::new(&path).exists() {
            return Some(LaunchTarget::exe("默认浏览器", path, "default-browser"));
        }
        None
    }
    #[cfg(not(windows))]
    {
        None
    }
}

fn parse_command_path(command: &str) -> Option<String> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = if let Some(rest) = trimmed.strip_prefix('"') {
        rest.split('"').next()?.to_string()
    } else if let Some(index) = trimmed.to_lowercase().find(".exe") {
        trimmed[..index + 4].to_string()
    } else {
        trimmed.split_whitespace().next()?.to_string()
    };
    let expanded = expand_env_vars(&path);
    if expanded.is_empty() {
        None
    } else {
        Some(expanded)
    }
}

fn expand_env_vars(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(start) = rest.find('%') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let Some(end) = after.find('%') else {
            out.push('%');
            out.push_str(after);
            return out;
        };
        let name = &after[..end];
        if name.is_empty() {
            out.push('%');
        } else if let Ok(replacement) = std::env::var(name) {
            out.push_str(&replacement);
        } else {
            out.push('%');
            out.push_str(name);
            out.push('%');
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

#[cfg(windows)]
enum RegistryRoot {
    CurrentUser,
    ClassesRoot,
}

#[cfg(windows)]
fn read_registry_string(root: RegistryRoot, subkey: &str, value: Option<&str>) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;

    use windows::core::PCWSTR;
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{
        RegGetValueW, HKEY, HKEY_CLASSES_ROOT, HKEY_CURRENT_USER, RRF_RT_REG_SZ,
    };

    let key: Vec<u16> = std::ffi::OsStr::new(subkey)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let name: Vec<u16> = value
        .map(|value| {
            std::ffi::OsStr::new(value)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect()
        })
        .unwrap_or_default();
    let name_ptr = if value.is_some() {
        PCWSTR(name.as_ptr())
    } else {
        PCWSTR::null()
    };
    let hive: HKEY = match root {
        RegistryRoot::CurrentUser => HKEY_CURRENT_USER,
        RegistryRoot::ClassesRoot => HKEY_CLASSES_ROOT,
    };

    let mut size = 0u32;
    // SAFETY: read-only registry query; pointers are valid for the call.
    let status = unsafe {
        RegGetValueW(
            hive,
            PCWSTR(key.as_ptr()),
            name_ptr,
            RRF_RT_REG_SZ,
            None,
            None,
            Some(&mut size),
        )
    };
    if status != ERROR_SUCCESS || size == 0 {
        return None;
    }
    let mut buffer = vec![0u16; (size as usize).div_ceil(2)];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: buffer capacity matches `bytes`; registry writes at most that size.
    let status = unsafe {
        RegGetValueW(
            hive,
            PCWSTR(key.as_ptr()),
            name_ptr,
            RRF_RT_REG_SZ,
            None,
            Some(buffer.as_mut_ptr().cast()),
            Some(&mut bytes),
        )
    };
    if status != ERROR_SUCCESS {
        return None;
    }
    let len = buffer
        .iter()
        .position(|ch| *ch == 0)
        .unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// 开始菜单 + 桌面快捷方式（按显示名去重）。
///
/// 三级缓存：内存 60 秒 → 磁盘索引（10 分钟内直接信任）→ 同步扫描。
/// 磁盘索引过期时先返回旧目录并后台重扫，避免每次冷启动都阻塞扫描。
pub fn start_menu_apps() -> Vec<LaunchTarget> {
    #[cfg(windows)]
    {
        {
            let cache = match catalog_cache().lock() {
                Ok(cache) => cache,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some((scanned_at, apps)) = cache.as_ref() {
                if scanned_at.elapsed() < CATALOG_TTL {
                    return apps.clone();
                }
            }
        }
        if let Some((fresh, apps)) = load_disk_index(MENU_INDEX) {
            store_catalog_cache(catalog_cache(), apps.clone());
            if !fresh {
                refresh_menu_async();
            }
            return apps;
        }
        let apps = scan_shortcuts();
        store_catalog_cache(catalog_cache(), apps.clone());
        save_disk_index(MENU_INDEX, &apps);
        apps
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

#[cfg(windows)]
fn shortcut_roots() -> Vec<(PathBuf, &'static str)> {
    let mut roots = Vec::new();
    let join = |base: &str, parts: &[&str]| {
        let mut path = PathBuf::from(base);
        for part in parts {
            path = path.join(part);
        }
        path
    };
    if let Ok(appdata) = std::env::var("APPDATA") {
        roots.push((
            join(
                &appdata,
                &["Microsoft", "Windows", "Start Menu", "Programs"],
            ),
            "start-menu",
        ));
    }
    if let Ok(program_data) = std::env::var("PROGRAMDATA") {
        roots.push((
            join(
                &program_data,
                &["Microsoft", "Windows", "Start Menu", "Programs"],
            ),
            "start-menu",
        ));
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        roots.push((join(&profile, &["Desktop"]), "desktop"));
    }
    if let Ok(public) = std::env::var("PUBLIC") {
        roots.push((join(&public, &["Desktop"]), "desktop"));
    }
    roots
}

#[cfg(windows)]
fn scan_shortcuts() -> Vec<LaunchTarget> {
    let mut apps = Vec::new();
    let mut seen = HashSet::new();
    for (root, source) in shortcut_roots() {
        if !root.exists() {
            continue;
        }
        walk_shortcuts(&root, source, 0, &mut apps, &mut seen);
    }
    apps.sort_by_key(|target| target.label.to_lowercase());
    apps
}

#[cfg(windows)]
fn walk_shortcuts(
    dir: &Path,
    source: &str,
    depth: usize,
    apps: &mut Vec<LaunchTarget>,
    seen: &mut HashSet<String>,
) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            walk_shortcuts(&path, source, depth + 1, apps, seen);
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        let extension = path
            .extension()
            .map(|extension| extension.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if !matches!(extension.as_str(), "lnk" | "url" | "exe") {
            continue;
        }
        let Some(stem) = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
        else {
            continue;
        };
        let label = stem.trim();
        if label.is_empty() {
            continue;
        }
        let normalized = normalize_phrase(label);
        if normalized.is_empty() || !seen.insert(normalized) {
            continue;
        }
        let path = path.to_string_lossy().to_string();
        let mut target = if extension == "exe" {
            LaunchTarget::exe(label, path, source)
        } else {
            LaunchTarget::shortcut(label, path)
        };
        target.source = source.to_string();
        apps.push(target);
    }
}

/// Shell 的 `shell:AppsFolder` 应用（含 Store/UWP 与部分 Win32 入口）。
///
/// 与开始菜单相同的三级缓存；首次枚举需要启动 PowerShell，之后走磁盘索引。
pub fn uwp_apps() -> Vec<LaunchTarget> {
    #[cfg(windows)]
    {
        {
            let cache = match uwp_cache().lock() {
                Ok(cache) => cache,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some((scanned_at, apps)) = cache.as_ref() {
                if scanned_at.elapsed() < CATALOG_TTL {
                    return apps.clone();
                }
            }
        }
        if let Some((fresh, apps)) = load_disk_index(APPS_FOLDER_INDEX) {
            store_catalog_cache(uwp_cache(), apps.clone());
            if !fresh {
                refresh_apps_folder_async();
            }
            return apps;
        }
        let apps = scan_uwp_apps();
        store_catalog_cache(uwp_cache(), apps.clone());
        save_disk_index(APPS_FOLDER_INDEX, &apps);
        apps
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

#[cfg(windows)]
fn scan_uwp_apps() -> Vec<LaunchTarget> {
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let output = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $shell = New-Object -ComObject Shell.Application; $folder = $shell.NameSpace('shell:AppsFolder'); $folder.Items() | ForEach-Object { [pscustomobject]@{ Name = $_.Name; AppID = $_.Path } } | ConvertTo-Json -Compress",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        log::warn!(
            "island_launch: AppsFolder Powershell failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        return Vec::new();
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    let value = match serde_json::from_str::<serde_json::Value>(raw.trim()) {
        Ok(value) => value,
        Err(error) => {
            log::warn!(
                "island_launch: AppsFolder JSON parse failed ({} bytes): {}",
                raw.len(),
                error
            );
            return Vec::new();
        }
    };
    let items = match value {
        serde_json::Value::Array(items) => items,
        serde_json::Value::Object(_) => vec![value],
        _ => Vec::new(),
    };
    let mut apps = Vec::new();
    for item in items {
        let Some(name) = item.get("Name").and_then(|value| value.as_str()) else {
            continue;
        };
        let Some(app_id) = item.get("AppID").and_then(|value| value.as_str()) else {
            continue;
        };
        let name = name.trim();
        let app_id = app_id.trim();
        if name.is_empty() || app_id.is_empty() {
            continue;
        }
        // 卸载器不是启动目标；混进来容易在模糊匹配时误开。
        let lower = name.to_lowercase();
        if name.starts_with("卸载") || lower.starts_with("uninstall") {
            continue;
        }
        let mut target = if Path::new(app_id).is_absolute() && Path::new(app_id).exists() {
            // AppsFolder 里也会收录经典 Win32 程序，Path 即 exe 路径。
            LaunchTarget::exe(name, app_id, "apps-folder")
        } else {
            LaunchTarget::uri(name, format!("shell:AppsFolder\\{app_id}"))
        };
        target.source = "apps-folder".to_string();
        apps.push(target);
    }
    log::debug!(
        "island_launch: discovered {} AppsFolder entries",
        apps.len()
    );
    apps
}

/// 当天前 8 + 近 7 天补足的使用记录。
pub fn usage_candidates(
    usage: Option<&crate::usage_stats::storage::UsageStatsStore>,
) -> Vec<LaunchTarget> {
    let Some(store) = usage else {
        return Vec::new();
    };
    let today = chrono::Local::now().date_naive();
    let week_start = today - chrono::Duration::days(6);
    let mut items = store
        .top_apps_for_range(today, today, 8)
        .unwrap_or_default();
    if items.len() < 8 {
        if let Ok(week) = store.top_apps_for_range(week_start, today, 8) {
            let mut seen: HashSet<String> = items
                .iter()
                .map(|item| item.exe_path.to_lowercase())
                .collect();
            for item in week {
                if seen.insert(item.exe_path.to_lowercase()) {
                    items.push(item);
                }
            }
        }
    }
    items
        .into_iter()
        .filter_map(|item| {
            let path = item.exe_path.trim();
            if path.is_empty() || !Path::new(path).exists() {
                return None;
            }
            let label = item
                .display_name
                .filter(|name| !name.trim().is_empty())
                .unwrap_or_else(|| item.process_name.trim_end_matches(".exe").to_string());
            let mut target = LaunchTarget::exe(label, path, "usage");
            target.process_name = Some(item.process_name);
            target.usage_secs = Some(item.total_secs);
            Some(target)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_quoted_command_path() {
        let path = parse_command_path(r#""C:\Program Files\Edge\msedge.exe" --single-argument %1"#);
        assert_eq!(path.as_deref(), Some(r"C:\Program Files\Edge\msedge.exe"));
    }

    #[test]
    fn parses_unquoted_command_path() {
        let path = parse_command_path(r"C:\Windows\system32\notepad.exe %1");
        assert_eq!(path.as_deref(), Some(r"C:\Windows\system32\notepad.exe"));
    }

    #[test]
    fn expands_environment_variables() {
        let expanded = expand_env_vars("%WINDIR%\\system32\\notepad.exe");
        assert!(expanded.to_lowercase().ends_with("system32\\notepad.exe"));
        assert!(!expanded.contains('%'));
    }

    #[test]
    fn browser_detection_ignores_non_browsers() {
        let target = LaunchTarget::exe("记事本", "C:\\Windows\\notepad.exe", "builtin");
        assert!(!is_browser_target(&target));
        let browser = LaunchTarget::exe("Microsoft Edge", "C:\\Edge\\msedge.exe", "usage");
        assert!(is_browser_target(&browser));
    }

    #[test]
    fn same_label_different_processes_are_ambiguous() {
        let mut first = LaunchTarget::exe("微信", "C:\\a\\Weixin.exe", "test");
        first.process_name = Some("Weixin.exe".to_string());
        let mut second = LaunchTarget::exe("微信", "C:\\b\\WeChat.exe", "test");
        second.process_name = Some("WeChat.exe".to_string());
        match choose_by_usage("微信", vec![first, second]) {
            Resolution::Many(candidates) => assert_eq!(candidates.len(), 2),
            _ => panic!("same label with different processes must stay ambiguous"),
        }
    }

    #[test]
    fn same_label_same_process_dedupes() {
        let mut exe = LaunchTarget::exe("微信", "C:\\a\\Weixin.exe", "test");
        exe.process_name = Some("Weixin.exe".to_string());
        let mut shortcut = LaunchTarget::shortcut("微信", "C:\\a\\微信.lnk");
        shortcut.process_name = Some("Weixin.exe".to_string());
        assert!(matches!(
            choose_by_usage("微信", vec![exe, shortcut]),
            Resolution::One(_)
        ));
    }

    #[test]
    fn fuzzy_matching_tolerates_one_wrong_character() {
        let targets = vec![LaunchTarget::exe(
            "网易云音乐",
            "C:\\CloudMusic\\cloudmusic.exe",
            "test",
        )];
        let hits = fuzzy_targets("网议云音乐", &targets);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].label, "网易云音乐");
        assert!(fuzzy_targets("完全无关的名字", &targets).is_empty());
    }
}
