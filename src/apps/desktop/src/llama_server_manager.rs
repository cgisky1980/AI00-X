//! 自研 `ai00-engine serve` 子进程管理器 + GGUF 模型目录扫描。
//!
//! 职责：
//! 1. **GGUF 模型枚举**（`list_gguf_models`）：只扫 models/llm/（自有下载）
//!    与用户手动注册目录。unsloth / HF 缓存遍历已移除（模型列表卡顿根源）；
//!    内置目录就绪判定为对 models/llm 指定文件直接 stat（`gguf_builtin_catalog`）。
//! 2. **ai00-engine serve 子进程**：懒启动（首次 GGUF 请求时 spawn），OpenAI 兼容
//!    HTTP 服务（/v1），ai-adapters 的 openai provider 直接对接。只支持 `ENGINE_ARCHS`。
//!
//! 进程纪律：
//! - win32 Job kill-on-close：主进程被强杀时内核回收引擎子进程
//! - 空闲自动退出：缓解与 ASR/TTS 的显存竞争
//! - 模型切换 = kill 旧进程 → 换 `--model` 重启

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tokio::process::Child;

use ai00_x_core::util::process_manager;

/// GGUF 模型目录扫描最大深度。
const SCAN_MAX_DEPTH: usize = 6;
/// ensure 调用后视为"可能活跃"的窗口（协调器 busy 近似，防止刚拉起即被驱逐）。
const BUSY_WINDOW_MS: u64 = 30_000;

// ---------------------------------------------------------------------------
// win32 Job kill-on-close（孤儿子进程兜底回收）
//
// kill_on_drop 只覆盖 tokio Child 正常 Drop 路径；客户端被强杀/崩溃时
// runtime 直接死亡，引擎子进程残留成孤儿（实测：Qwen-VL 调试实例孤儿
// 挂 11 小时白吃 6.6GB 显存）。Job Object 把子进程绑到客户端生命周期上：
// 主进程退出 → job 句柄被系统关闭 → 内核回收所有绑定进程，无遗漏。
// ---------------------------------------------------------------------------

/// 全局 job 句柄（懒创建；**故意不 CloseHandle**——句柄存活期 = 客户端存活期）。
static KILL_ON_CLOSE_JOB: std::sync::OnceLock<isize> = std::sync::OnceLock::new();

fn kill_on_close_job() -> isize {
    *KILL_ON_CLOSE_JOB.get_or_init(|| {
        use windows::core::PCWSTR;

        use windows::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };
        unsafe {
            let job = match CreateJobObjectW(None, PCWSTR::null()) {
                Ok(h) => h,
                Err(e) => {
                    log::warn!("[ai00-engine] CreateJobObjectW failed: {e}");
                    return 0;
                }
            };
            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if let Err(e) = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const core::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            ) {
                log::warn!("[ai00-engine] SetInformationJobObject failed: {e}");
            }
            job.0 as isize
        }
    })
}

/// 把引擎子进程绑定到 kill-on-close job（幂等；失败仅告警不阻断）。
pub(crate) fn bind_to_kill_on_close_job(child: &Child) {
    if let Some(h) = child.raw_handle() {
        bind_raw_handle_to_job(h);
    }
}

/// 阻塞式 `std::process::Child`（TTS/ASR 引擎）的同类绑定。
/// 这些子进程不走 tokio，客户端被强杀时 `Drop` 不会执行，必须由 Job 兜底回收；
/// 实测漏绑会导致 TTS/ASR 孤儿进程常驻并占满显存，下次启动本地模型加载失败。
pub(crate) fn bind_std_child_to_kill_on_close_job(child: &std::process::Child) {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        bind_raw_handle_to_job(child.as_raw_handle());
    }
    #[cfg(not(windows))]
    let _ = child;
}

#[cfg(windows)]
fn bind_raw_handle_to_job(h: std::os::windows::io::RawHandle) {
    let job = kill_on_close_job();
    if job == 0 {
        return;
    }
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::AssignProcessToJobObject;
    unsafe {
        match AssignProcessToJobObject(HANDLE(job as *mut _), HANDLE(h)) {
            Ok(()) => log::info!("[ai00-engine] child bound to kill-on-close job"),
            Err(e) => log::warn!("[ai00-engine] AssignProcessToJobObject failed: {e}"),
        }
    }
}
// ---------------------------------------------------------------------------
// GGUF 模型扫描
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct GgufModelInfo {
    /// 展示 id（文件名去扩展名；HF 缓存为 `org/repo:量化名`）。
    pub id: String,
    pub gguf_path: String,
    /// 多分片模型的全部分片合计大小。
    pub size_bytes: u64,
    /// GGUF general.architecture（如 qwen3.8）。
    pub architecture: String,
    /// 模型声明上下文长度（metadata 为空时 0）。
    pub context_length: u64,
    /// 来源：bundled / unsloth / hf-cache / custom。
    pub source: String,
}

/// 用户手动注册的外部模型目录持久化文件。
fn custom_dirs_file() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Ai00-X")
        .join("gguf-model-dirs.json")
}

fn load_custom_dirs() -> Vec<PathBuf> {
    std::fs::read_to_string(custom_dirs_file())
        .ok()
        .and_then(|t| serde_json::from_str::<Vec<String>>(&t).ok())
        .map(|v| v.into_iter().map(PathBuf::from).collect())
        .unwrap_or_default()
}

fn save_custom_dirs(dirs: &[PathBuf]) -> Result<(), String> {
    let texts: Vec<String> = dirs
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    if let Some(parent) = custom_dirs_file().parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(
        custom_dirs_file(),
        serde_json::to_string_pretty(&texts).unwrap_or_default(),
    )
    .map_err(|e| e.to_string())
}

/// 待扫描目录清单（dir, source 标签），按优先级排列。
///
/// 只扫自有模型目录 + 用户手动注册目录。unsloth / HF 缓存遍历已移除：
/// 那是模型列表打开卡顿的根源（大量目录 walk + 大文件头解析），
/// 内置目录的就绪判定改为对 models/llm 指定文件直接 stat。
fn scan_targets() -> Vec<(PathBuf, &'static str)> {
    let mut out = Vec::new();
    // 1. 自有下载目录
    out.push((crate::runtime::get_models_dir().join("llm"), "bundled"));
    // 2. 用户手动注册目录
    for d in load_custom_dirs() {
        out.push((d, "custom"));
    }
    out
}

/// 目录是否应跳过（工具链/二进制目录，非模型）。
fn skip_dir_name(name: &str) -> bool {
    matches!(
        name,
        "llama.cpp" | "bin" | "build" | "venv" | "share" | "include" | "lib" | "locks"
    )
}

/// 文件名是否为多分片首片：`*-00001-of-0000N.gguf`。返回 (前缀, 分片数)。
fn shard_first_of(file_stem: &str) -> Option<(String, u32)> {
    // 形如 "<prefix>-00001-of-00004"
    let dash = file_stem.rfind("-00001-of-")?;
    let prefix = &file_stem[..dash];
    let total = file_stem[dash + "-00001-of-".len()..].parse::<u32>().ok()?;
    Some((prefix.to_string(), total))
}

struct ScannedFile {
    path: PathBuf,
    size: u64,
    /// 多分片前缀（非分片为 None）。
    shard_prefix: Option<String>,
}

fn walk_gguf_files(dir: &Path, depth: usize, out: &mut Vec<ScannedFile>) {
    if depth > SCAN_MAX_DEPTH {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_dir() {
            // HF 缓存目录内嵌 blobs/ 与快照的符号链接，直接扫快照层即可
            if skip_dir_name(name) || name == "blobs" {
                continue;
            }
            walk_gguf_files(&path, depth + 1, out);
        } else if name.to_lowercase().ends_with(".gguf") {
            // mmproj 系多模态投影权重（视觉/音频编码器），不是独立可加载的对话模型
            if name.to_ascii_lowercase().starts_with("mmproj") {
                continue;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            let stem = name.trim_end_matches(".gguf").trim_end_matches(".GGUF");
            let shard_prefix = shard_first_of(stem).map(|(p, _)| p);
            out.push(ScannedFile {
                path,
                size,
                shard_prefix,
            });
        }
    }
}

/// 从 HF 缓存目录名还原仓库 id：models--unsloth--Qwen3.8-27B-GGUF → unsloth/Qwen3.8-27B-GGUF。
fn hf_repo_id_from_dir(dir: &Path) -> Option<String> {
    dir.ancestors()
        .find(|a| {
            a.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("models--"))
                .unwrap_or(false)
        })
        .and_then(|a| a.file_name().and_then(|n| n.to_str()))
        .map(|n| n.trim_start_matches("models--").replace("--", "/"))
}

/// 读取 GGUF 元数据（只读文件头，不加载权重）。
fn read_gguf_meta(path: &Path) -> (String, u64) {
    match crate::asr::gguf::GgufReader::open(path) {
        Ok(r) => {
            let arch = r.architecture().unwrap_or("unknown").to_string();
            let ctx = r.meta_u32(&format!("{arch}.context_length")).unwrap_or(0) as u64;
            (arch, ctx)
        }
        Err(_) => ("unknown".to_string(), 0),
    }
}

/// 同目录下的多模态投影权重（`mmproj*.gguf`）。
///
/// 多个候选取 F16/BF16（视觉编码精度损耗小），否则按文件名取第一个；
/// 排除主模型自身。找不到表示纯文本 GGUF。
pub(crate) fn find_mmproj(gguf_path: &Path) -> Option<PathBuf> {
    let dir = gguf_path.parent()?;
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && path.as_path() != gguf_path)
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    let lower = name.to_ascii_lowercase();
                    lower.starts_with("mmproj") && lower.ends_with(".gguf")
                })
        })
        .collect();
    candidates.sort();
    candidates
        .iter()
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    let lower = name.to_ascii_lowercase();
                    lower.contains("f16") || lower.contains("bf16")
                })
        })
        .or_else(|| candidates.first())
        .cloned()
}

/// 是否为多模态视觉模型（同目录带 mmproj 投影权重）。
pub(crate) fn is_vision_model(gguf_path: &Path) -> bool {
    find_mmproj(gguf_path).is_some()
}

fn build_gguf_model_info(
    first_shard: &ScannedFile,
    total_size: u64,
    source: &str,
) -> GgufModelInfo {
    let stem = first_shard
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    let (arch, ctx) = read_gguf_meta(&first_shard.path);
    // HF 缓存：id 带仓库 id 便于辨认
    let id = if source == "hf-cache" {
        match hf_repo_id_from_dir(&first_shard.path) {
            Some(repo) => format!("{repo}:{stem}"),
            None => stem.clone(),
        }
    } else {
        stem.clone()
    };
    GgufModelInfo {
        id,
        gguf_path: first_shard.path.to_string_lossy().into_owned(),
        size_bytes: total_size,
        architecture: arch,
        context_length: ctx,
        source: source.to_string(),
    }
}

/// 枚举全部可用 GGUF 模型（去重：同一路径只出现一次，bundled 优先）。
#[tauri::command]
pub fn list_gguf_models() -> Vec<GgufModelInfo> {
    let mut out: Vec<GgufModelInfo> = Vec::new();
    let mut seen: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    for (dir, source) in scan_targets() {
        if !dir.is_dir() {
            continue;
        }
        let mut files = Vec::new();
        walk_gguf_files(&dir, 0, &mut files);
        // 分片聚合：prefix → (首片, 合计大小)；非分片文件独立成项
        let mut shards: HashMap<String, (usize, u64)> = HashMap::new();
        for (idx, f) in files.iter().enumerate() {
            if let Some(prefix) = &f.shard_prefix {
                let e = shards.entry(prefix.clone()).or_insert((idx, 0));
                e.1 += f.size;
                // 首片 = 编号最小的文件（00001 命名保证首个遇到的即首片；保险起见按路径名排序取最小）
                if f.path < files[e.0].path {
                    e.0 = idx;
                }
            }
        }
        let mut consumed: Vec<usize> = Vec::new();
        for (prefix, (first_idx, total)) in &shards {
            consumed.push(*first_idx);
            // 同前缀全部分片路径标记已消费
            for (idx, f) in files.iter().enumerate() {
                if f.shard_prefix.as_deref() == Some(prefix.as_str()) {
                    consumed.push(idx);
                }
            }
            let info = build_gguf_model_info(&files[*first_idx], *total, source);
            if seen.insert(PathBuf::from(&info.gguf_path)) {
                out.push(info);
            }
        }
        for (idx, f) in files.iter().enumerate() {
            if consumed.contains(&idx) {
                continue;
            }
            let info = build_gguf_model_info(f, f.size, source);
            if seen.insert(PathBuf::from(&info.gguf_path)) {
                out.push(info);
            }
        }
    }
    out.sort_by_key(|m| m.size_bytes);
    out
}

#[tauri::command]
pub fn gguf_add_custom_dir(dir: String) -> Result<(), String> {
    let p = PathBuf::from(&dir);
    if !p.is_dir() {
        return Err(format!("directory not found: {dir}"));
    }
    let mut dirs = load_custom_dirs();
    if !dirs.contains(&p) {
        dirs.push(p);
        save_custom_dirs(&dirs)?;
    }
    Ok(())
}

#[tauri::command]
pub fn gguf_remove_custom_dir(dir: String) -> Result<(), String> {
    let p = PathBuf::from(&dir);
    let mut dirs = load_custom_dirs();
    dirs.retain(|d| d != &p);
    save_custom_dirs(&dirs)
}

#[tauri::command]
pub fn gguf_list_custom_dirs() -> Vec<String> {
    load_custom_dirs()
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect()
}

// ---------------------------------------------------------------------------
// ai00-engine serve 子进程
// ---------------------------------------------------------------------------

struct LlamaServerManager {
    /// VRAM manager engine id（对话 / 视觉两个独立槽位分别治理）。
    engine_id: &'static str,
    display_name: &'static str,
    child: tokio::sync::Mutex<Option<Child>>,
    /// 当前加载的 GGUF 路径（模型切换判定）。
    model_path: std::sync::Mutex<Option<String>>,
    port: AtomicU16,
    /// 最近一次使用时间（ms since epoch；空闲退出判定）。
    last_used_ms: AtomicU64,
    /// 并发启动互斥（ensure 只跑一份）。
    ensure_lock: tokio::sync::Mutex<()>,
    #[cfg(windows)]
    server_job: std::sync::Mutex<Option<win32job::Job>>,
}

/// 对话 GGUF 槽位（纯文本模型）。
static LLAMA_SERVER: std::sync::OnceLock<&'static LlamaServerManager> = std::sync::OnceLock::new();
/// 视觉 GGUF 槽位（带 mmproj 的多模态模型）：独立常驻，不被对话模型切换/驱逐。
static LLAMA_VISION_SERVER: std::sync::OnceLock<&'static LlamaServerManager> =
    std::sync::OnceLock::new();

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn init_manager(
    cell: &'static std::sync::OnceLock<&'static LlamaServerManager>,
    engine_id: &'static str,
    display_name: &'static str,
) -> &'static LlamaServerManager {
    let m = *cell.get_or_init(|| {
        let m = Box::leak(Box::new(LlamaServerManager {
            engine_id,
            display_name,
            child: tokio::sync::Mutex::new(None),
            model_path: std::sync::Mutex::new(None),
            port: AtomicU16::new(0),
            last_used_ms: AtomicU64::new(0),
            ensure_lock: tokio::sync::Mutex::new(()),
            #[cfg(windows)]
            server_job: std::sync::Mutex::new(None),
        }));
        spawn_idle_monitor(m);
        m
    });
    m
}

fn manager() -> &'static LlamaServerManager {
    init_manager(&LLAMA_SERVER, "llama-gguf", "GGUF 对话")
}

fn vision_manager() -> &'static LlamaServerManager {
    init_manager(&LLAMA_VISION_SERVER, "llama-gguf-vision", "GGUF 视觉")
}

/// 按模型类型选槽位：同目录带 mmproj 的视觉模型走独立视觉槽位。
fn manager_for_path(gguf_path: &str) -> &'static LlamaServerManager {
    if is_vision_model(Path::new(gguf_path)) {
        vision_manager()
    } else {
        manager()
    }
}

/// 空闲监视：每 30s 检查一次。
/// 空闲超 keep_alive（`resolve_policy(engine_id)`，默认 300s；-1 常驻）→ kill 释放显存。
fn spawn_idle_monitor(m: &'static LlamaServerManager) {
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(30)).await;
            let running = m.child.lock().await.is_some();
            if !running {
                continue;
            }
            let last = m.last_used_ms.load(Ordering::SeqCst);
            let idle_secs = now_ms().saturating_sub(last) / 1000;
            let keep_alive = crate::vram_manager::resolve_policy(m.engine_id, 0).keep_alive_secs;
            let expired = match keep_alive {
                -1 => false,                       // 常驻
                0 => last != 0 && idle_secs >= 30, // 用后尽快卸（下一轮询）
                ka => last != 0 && idle_secs >= ka as u64,
            };
            if expired {
                log::info!(
                    "[ai00-engine] idle {idle_secs}s (keep_alive {keep_alive}s), stopping to free VRAM"
                );
                stop_internal(m).await;
            }
        }
    });
}

async fn stop_internal(m: &LlamaServerManager) {
    let was_running = m.child.lock().await.is_some();
    if let Some(mut child) = m.child.lock().await.take() {
        let _ = child.kill().await;
    }
    let old_path = m.model_path.lock().ok().and_then(|mut guard| guard.take());
    m.port.store(0, Ordering::SeqCst);
    #[cfg(windows)]
    if let Ok(mut job) = m.server_job.lock() {
        *job = None; // drop Job 句柄触发 kill-on-close
    }
    if let Some(path) = old_path {
        // 清空该模型的 base URL 槽，防止后续请求打到已死端口；
        // 下次 gguf-local 请求会重新 ensure 懒启动。
        ai00_x_core::infrastructure::ai::client_factory::set_gguf_local_base_url(&path, None);
    }
    if was_running {
        crate::vram_manager::notify_state(m.engine_id, m.display_name, false, "stopped");
    }
}

/// 自研 Rust 引擎（`ai00-engine`）原生加载的 GGUF 架构（`general.architecture`）。
/// 其余架构不再提供回退引擎，直接拒绝。
const ENGINE_ARCHS: &[&str] = &["qwen35", "qwen35moe", "qwen4exp", "rwkv7"];

/// 定位自研引擎可执行文件：`AI00_ENGINE_EXE` 覆盖 > exe 同目录 / `runtime/engine/` >
/// 开发目录（工作区独立仓库 `<workspace>/engines/ai00-engine/target/release`，兼容旧 `<client>/src/engines/...`）。
pub(crate) fn find_engine_exe() -> Option<PathBuf> {
    let exe_name = if cfg!(target_os = "windows") {
        "ai00-engine.exe"
    } else {
        "ai00-engine"
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(explicit) = std::env::var("AI00_ENGINE_EXE") {
        let explicit = explicit.trim();
        if !explicit.is_empty() {
            candidates.push(PathBuf::from(explicit));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(exe_name));
            candidates.push(dir.join("runtime").join("engine").join(exe_name));
            if let Some(client_dir) = dir.parent().and_then(|p| p.parent()) {
                if let Some(workspace) = client_dir.parent() {
                    candidates.push(
                        workspace
                            .join("engines")
                            .join("ai00-engine")
                            .join("target")
                            .join("release")
                            .join(exe_name),
                    );
                }
                candidates.push(
                    client_dir
                        .join("src")
                        .join("engines")
                        .join("ai00-engine")
                        .join("target")
                        .join("release")
                        .join(exe_name),
                );
            }
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// 自研引擎启动参数（是否 MoE 决定是否启用 `--arena` 等）。
struct EngineLaunch {
    exe: PathBuf,
    moe: bool,
}

/// 该 GGUF 是否交给自研引擎：引擎可执行文件存在且架构受支持。
pub(crate) fn engine_arch_supported(gguf_path: &Path) -> bool {
    let Ok(meta) = crate::gguf_meta::read_llm_meta(gguf_path) else {
        return false;
    };
    ENGINE_ARCHS.contains(&meta.architecture.to_ascii_lowercase().as_str())
}

fn engine_for(gguf_path: &Path) -> Option<EngineLaunch> {
    let exe = find_engine_exe()?;
    let meta = crate::gguf_meta::read_llm_meta(gguf_path).ok()?;
    let arch = meta.architecture.to_ascii_lowercase();
    if !ENGINE_ARCHS.contains(&arch.as_str()) {
        return None;
    }
    let moe = arch == "qwen4exp" || arch.ends_with("moe");
    Some(EngineLaunch { exe, moe })
}

/// Windows WDDM 下为 MoE 引擎计算专家池显存预算（MB）。
///
/// WDDM 的 `cuMemGetInfo` 不计其他进程占用（桌面/浏览器/其他推理槽位），引擎自带的
/// `--vram-margin` 预算会按虚高空闲把 10240 个专家全塞进 GPU，物理显存打满后
/// WDDM 分页（实测 decode 从 80 tok/s 掉到 1~6 tok/s）。这里改用客户端 VRAM 监控
/// 的真实空闲值显式给 `STRATA_EXPERT_MB`：真实空闲 − 桌面/其他应用余量 − 引擎固定开销。
fn windows_moe_expert_budget_mb(
    file_bytes: u64,
    mmproj_bytes: u64,
    kv_estimate: u64,
) -> Option<u64> {
    let mem = crate::vram_monitor::query_vram(None)?;
    let total_mb = mem.total_bytes / (1024 * 1024);
    let free_mb = mem.free_bytes / (1024 * 1024);
    let headroom_mb = (total_mb / 16).clamp(1024, 2048);
    let fixed_mb = (file_bytes / (1024 * 1024)) / 8
        + mmproj_bytes / (1024 * 1024)
        + kv_estimate / (1024 * 1024)
        + 2200;
    let expert_mb = free_mb.saturating_sub(headroom_mb.saturating_add(fixed_mb));
    log::info!(
        "[ai00-engine] MoE expert budget: free={}MB total={}MB headroom={}MB fixed≈{}MB -> experts={}MB",
        free_mb,
        total_mb,
        headroom_mb,
        fixed_mb,
        expert_mb
    );
    Some(expert_mb)
}

/// 在独立 OS 线程执行阻塞逻辑（该线程无 tokio 运行时上下文），避免在 tokio
/// 线程内 `Runtime::block_on` 触发 "Cannot start a runtime from within a runtime"。
fn run_in_plain_thread<T: Send>(f: impl FnOnce() -> T + Send) -> Option<T> {
    std::thread::scope(|scope| scope.spawn(f).join().ok())
}

/// 探测空闲端口。
fn pick_free_port() -> Result<u16, String> {
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .map(|l| l.local_addr().map(|a| a.port()).unwrap_or(0))
        .map_err(|e| format!("failed to pick free port: {e}"))
}

/// /health 就绪轮询。`timeout_secs` 覆盖引擎冷启动（首次 NVRTC 编译 + 慢盘读大模型）。
/// 同时监听子进程退出：模型加载失败（显存不足等）时引擎会立刻退出，
/// 不能盲等满 600s（实测会让灵动岛请求静默挂起 10 分钟）。
async fn wait_ready(port: u16, timeout_secs: u64, child: &mut Child) -> Result<(), String> {
    let url = format!("http://127.0.0.1:{port}/health");
    let client = ai00_x_core::util::local_http_client();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!(
                "ai00-engine exited before ready ({status}); model load likely failed (see app log)"
            ));
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(format!(
                "model server not ready after {}s (model load may have failed)",
                timeout_secs
            ));
        }
        if let Ok(resp) = client.get(&url).send().await {
            if resp.status().is_success() {
                return Ok(());
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

/// 确保自研引擎已加载指定 GGUF 并就绪，返回 base url（含 /v1）。
/// 先做 VRAM 预算检查（不足时协调器驱逐低优先级引擎腾空间）；
/// 加载失败（OOM / 就绪超时）且无其他活跃推理时，驱逐 LRU 引擎后重试一次。
pub async fn ensure_llama_server(gguf_path: &str) -> Result<String, String> {
    register_with_vram_manager();
    let result = match ensure_once(gguf_path).await {
        Ok(url) => Ok(url),
        Err(first_err) => {
            // 加载失败驱逐重试（llama.cpp server PR #25326 模式）：至多重试一次。
            let cfg_enabled = crate::vram_manager::config_enabled();
            let engine_id = manager_for_path(gguf_path).engine_id;
            // evict 内部要建独立 runtime 跑阻塞停止逻辑，必须在无 tokio 上下文的
            // 独立 OS 线程里执行（在 runtime 线程/spawn_blocking 里 block_on 会 panic）。
            let evicted = if cfg_enabled {
                run_in_plain_thread(|| crate::vram_manager::evict_lru(Some(engine_id))).flatten()
            } else {
                None
            };
            if evicted.is_some() {
                log::info!(
                    "[ai00-engine] load failed ({first_err}); evicted LRU engine, retrying once"
                );
                ensure_once(gguf_path).await.map_err(|second| {
                    format!("{first_err}; retry after eviction also failed: {second}")
                })
            } else {
                Err(first_err)
            }
        }
    };
    if let Ok(url) = &result {
        ai00_x_core::infrastructure::ai::client_factory::set_gguf_local_base_url(
            gguf_path,
            Some(url.clone()),
        );
    }
    result
}

async fn ensure_once(gguf_path: &str) -> Result<String, String> {
    let m = manager_for_path(gguf_path);
    let _guard = m.ensure_lock.lock().await;

    // 相同模型且在跑 → 刷新空闲计时，直接返回
    if let (Some(cur), Some(child)) = (
        m.model_path.lock().ok().and_then(|g| g.clone()),
        m.child.lock().await.as_ref(),
    ) {
        if cur == gguf_path && child.id().is_some() {
            m.last_used_ms.store(now_ms(), Ordering::SeqCst);
            let port = m.port.load(Ordering::SeqCst);
            return Ok(format!("http://127.0.0.1:{port}/v1"));
        }
    }

    // 模型不同或未运行 →（重）启动。
    // 对话/视觉两个槽位共用一把加载锁：两边同时加载会各自按「当前空闲显存」做预算，
    // 并发占满后 WDDM 分页。
    static LOAD_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _load_guard = LOAD_LOCK.lock().await;
    if !Path::new(gguf_path).exists() {
        return Err(format!("GGUF file not found: {gguf_path}"));
    }
    let launch = engine_for(Path::new(gguf_path)).ok_or_else(|| {
        let arch = crate::gguf_meta::read_llm_meta(Path::new(gguf_path))
            .map(|meta| meta.architecture)
            .unwrap_or_else(|_| "unknown".to_string());
        if ENGINE_ARCHS.contains(&arch.to_ascii_lowercase().as_str()) {
            "ai00-engine not found (set AI00_ENGINE_EXE or install runtime/engine)".to_string()
        } else {
            format!("ai00-engine does not support model architecture '{arch}' ({gguf_path})")
        }
    })?;
    let exe = launch.exe;
    stop_internal(m).await;

    // 上下文：自动（按显卡总显存分档）或每模型手动覆盖；元数据不可读时回退 0。
    let context_resolution = crate::gguf_context::resolve_path_async(Path::new(gguf_path)).await;
    let context_window = context_resolution
        .as_ref()
        .map(|r| r.effective_context)
        .unwrap_or(0);
    if let Some(r) = &context_resolution {
        log::info!(
            "[ai00-engine] context: model={} effective={} auto={} manual={:?} trained={} kv_est={}MB",
            gguf_path,
            r.effective_context,
            r.auto_context,
            r.manual_context,
            r.trained_context,
            r.kv_bytes / (1024 * 1024)
        );
    }
    let file_bytes = crate::local_models::installed_gguf_bytes(Path::new(gguf_path))
        .unwrap_or_else(|| std::fs::metadata(gguf_path).map(|md| md.len()).unwrap_or(0));
    // 多模态投影权重（mmproj）与主模型一起驻留显存，预算/估算都要计入。
    let mmproj = find_mmproj(Path::new(gguf_path));
    let mmproj_bytes = mmproj
        .as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|md| md.len())
        .unwrap_or(0);
    let kv_estimate = context_resolution
        .as_ref()
        .map(|r| r.kv_bytes)
        .unwrap_or(1024 * 1024 * 1024);
    let estimate = file_bytes + mmproj_bytes + file_bytes / 7 + kv_estimate;
    // MoE 大模型（Qwen4-35B-A3B 等）与另一 GGUF 槽位在 22GB 卡上放不下：
    // Windows WDDM 下引擎的 CUDA 空闲显存不含其他进程占用，共驻会打满物理显存；
    // 加载 MoE 引擎时直接停掉另一 GGUF 槽位（对话/视觉互斥，后续请求按需懒启动）。
    if launch.moe {
        let other = if std::ptr::eq(m, manager()) {
            vision_manager()
        } else {
            manager()
        };
        let other_running = other.child.lock().await.is_some();
        if other_running {
            log::info!(
                "[ai00-engine] MoE load: stopping other GGUF slot ({})",
                other.engine_id
            );
            stop_internal(other).await;
        }
    }
    // 自研引擎按自身预算放置权重/专家（MoE 溢出专家跑 CPU），不走 -ngl；
    // 按预计 GPU 占用做一次 best-effort 容量腾退（驱逐低优先级常驻引擎）。
    let need = if launch.moe {
        let total = crate::vram_monitor::query_vram(None)
            .map(|mem| mem.total_bytes)
            .unwrap_or(file_bytes);
        (file_bytes * 4 / 5)
            .min(total * 85 / 100)
            .saturating_add(mmproj_bytes)
            .saturating_add(kv_estimate)
    } else {
        estimate
    };
    let _ =
        tokio::task::spawn_blocking(move || crate::vram_manager::ensure_capacity(need, None)).await;

    let port = pick_free_port()?;
    let mut cmd = process_manager::create_tokio_command(exe.to_string_lossy().as_ref());
    cmd.arg("serve")
        .arg("--gpu")
        .arg("--model")
        .arg(gguf_path)
        .arg("--addr")
        .arg(format!("127.0.0.1:{port}"))
        .arg("--ctx")
        .arg(context_window.to_string())
        .arg("--parallel")
        .arg("1")
        .arg("--no-webui")
        .arg("--kv")
        .arg("q8");
    if launch.moe {
        // MoE：主分片整体读入匿名内存（避免外部慢盘逐 token 随机读），
        // PLE 表由引擎后台预热进页缓存（`STRATA_PRELOAD_PLE=1`）。
        cmd.arg("--arena");
    }
    cmd.env("STRATA_PRELOAD_PLE", "1");
    #[cfg(target_os = "windows")]
    if launch.moe {
        // WDDM：用真实空闲显存显式限专家池大小，避免物理显存打满后分页抖动。
        if let Some(expert_mb) = windows_moe_expert_budget_mb(file_bytes, mmproj_bytes, kv_estimate)
        {
            cmd.env("STRATA_EXPERT_MB", expert_mb.to_string());
        }
    }
    if let Some(mmproj_path) = &mmproj {
        cmd.arg("--mmproj")
            .arg(mmproj_path)
            .env("STRATA_IMAGE_MIN_TOKENS", "64")
            .env("STRATA_IMAGE_MAX_TOKENS", "2048");
    }
    let engine_timeout_secs = 600;
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    cmd.kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn ai00-engine: {e}"))?;
    bind_to_kill_on_close_job(&child);

    // stderr 日志泵（引擎日志走 stderr；加载失败原因在此）
    if let Some(stderr) = child.stderr.take() {
        tokio::spawn(async move {
            use tokio::io::AsyncReadExt;
            let mut reader = tokio::io::BufReader::new(stderr);
            let mut buf = [0u8; 4096];
            loop {
                match reader.read(&mut buf[..]).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let text = String::from_utf8_lossy(&buf[..n]);
                        for l in text.lines().filter(|l| !l.trim().is_empty()) {
                            log::info!("[ai00-engine] {l}");
                        }
                    }
                }
            }
        });
    }
    if let Some(stdout) = child.stdout.take() {
        tokio::spawn(async move {
            use tokio::io::AsyncReadExt;
            let mut reader = stdout;
            let mut buf = [0u8; 4096];
            loop {
                match reader.read(&mut buf[..]).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
        });
    }

    // 早期退出检测（端口冲突/参数错误等）：进程已死则立即报错
    if child.id().is_none() {
        return Err("ai00-engine exited immediately (see app log)".into());
    }

    // Job kill-on-close（防主进程强杀残留子进程）
    #[cfg(windows)]
    {
        use win32job::ExtendedLimitInfo;
        match win32job::Job::create() {
            Ok(job) => {
                let mut info = ExtendedLimitInfo::new();
                info.limit_kill_on_job_close();
                if let Err(e) = job.set_extended_limit_info(&info) {
                    log::warn!("[ai00-engine] job limit set failed: {e}");
                } else if let Some(handle) = child.raw_handle() {
                    match job.assign_process(handle as isize) {
                        Ok(()) => {
                            *m.server_job.lock().unwrap_or_else(|e| e.into_inner()) = Some(job);
                        }
                        Err(e) => log::warn!("[ai00-engine] job assign failed: {e}"),
                    }
                }
            }
            Err(e) => log::warn!("[ai00-engine] job create failed: {e}"),
        }
    }

    wait_ready(port, engine_timeout_secs, &mut child).await?;

    *m.child.lock().await = Some(child);
    if let Ok(mut mp) = m.model_path.lock() {
        *mp = Some(gguf_path.to_string());
    }
    m.port.store(port, Ordering::SeqCst);
    m.last_used_ms.store(now_ms(), Ordering::SeqCst);
    crate::vram_manager::notify_state(m.engine_id, m.display_name, true, "loaded");
    log::info!(
        "[ai00-engine] ready: slot={} model={} mmproj={:?} port={} ctx={}",
        m.engine_id,
        gguf_path,
        mmproj.as_deref(),
        port,
        context_window
    );
    Ok(format!("http://127.0.0.1:{port}/v1"))
}

/// 请求前后调用：刷新空闲计时（由 openai provider 对接层调用）。
pub fn touch_llama_server() {
    let now = now_ms();
    for cell in [&LLAMA_SERVER, &LLAMA_VISION_SERVER] {
        if let Some(m) = cell.get() {
            m.last_used_ms.store(now, Ordering::SeqCst);
        }
    }
}

// ---------------------------------------------------------------------------
// VRAM manager integration
// ---------------------------------------------------------------------------

/// GGUF 引擎 governed-engine adapter（对话 / 视觉各注册一个实例）。
struct LlamaGgufGoverned {
    manager: &'static LlamaServerManager,
    engine_id: &'static str,
    display_name: &'static str,
    priority: i32,
}

impl crate::vram_manager::ManagedEngine for LlamaGgufGoverned {
    fn id(&self) -> &str {
        self.engine_id
    }
    fn display_name(&self) -> String {
        self.display_name.to_string()
    }
    fn priority(&self) -> i32 {
        self.priority
    }
    fn is_resident(&self) -> bool {
        self.manager.port.load(Ordering::SeqCst) != 0
    }
    fn is_busy(&self) -> bool {
        // 近似：最近一次 ensure/使用在 BUSY_WINDOW 内视为可能活跃，
        // 防止刚拉起/刚请求即被预算驱逐掐断流式输出。
        let last = self.manager.last_used_ms.load(Ordering::SeqCst);
        last != 0 && now_ms().saturating_sub(last) < BUSY_WINDOW_MS
    }
    fn estimate_vram_bytes(&self) -> Option<u64> {
        let path = self.manager.model_path.lock().ok()?.clone()?;
        let bytes = std::fs::metadata(&path).ok()?.len();
        let mmproj_bytes = find_mmproj(Path::new(&path))
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|md| md.len())
            .unwrap_or(0);
        Some(bytes + mmproj_bytes + bytes / 7 + 1024 * 1024 * 1024)
    }
    fn last_used_ms(&self) -> u64 {
        self.manager.last_used_ms.load(Ordering::SeqCst)
    }
    fn evict(&self) -> Result<(), String> {
        // 同步等待确认：临时 current_thread runtime 执行 stop_internal。
        // 必须放到独立 OS 线程：调用方可能处于 tokio 运行时（含 spawn_blocking），
        // 直接在当前线程 block_on 会 panic。
        let mgr = self.manager;
        run_in_plain_thread(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("evict runtime: {e}"))?;
            rt.block_on(stop_internal(mgr));
            Ok::<(), String>(())
        })
        .unwrap_or_else(|| Err("evict thread panicked".to_string()))
    }
}

/// Register the GGUF engine with the VRAM manager (idempotent).
pub fn register_with_vram_manager() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::vram_manager::register_engine(std::sync::Arc::new(LlamaGgufGoverned {
            manager: manager(),
            engine_id: "llama-gguf",
            display_name: "GGUF 对话",
            priority: 0,
        }));
        crate::vram_manager::register_engine(std::sync::Arc::new(LlamaGgufGoverned {
            manager: vision_manager(),
            engine_id: "llama-gguf-vision",
            display_name: "GGUF 视觉",
            priority: 1,
        }));
    });
}

/// 手动停止（设置页用）。
#[tauri::command]
pub async fn gguf_local_stop() -> Result<(), String> {
    stop_internal(manager()).await;
    stop_internal(vision_manager()).await;
    Ok(())
}

/// 当前状态（前端展示用）。
#[derive(Debug, Serialize)]
pub struct LlamaServerStatus {
    pub running: bool,
    pub model_path: Option<String>,
    pub port: u16,
    pub idle_secs: u64,
}

async fn manager_status(m: &LlamaServerManager) -> LlamaServerStatus {
    let running = m.child.lock().await.is_some();
    let model_path = m.model_path.lock().ok().and_then(|g| g.clone());
    let port = m.port.load(Ordering::SeqCst);
    let last = m.last_used_ms.load(Ordering::SeqCst);
    let idle_secs = if last == 0 {
        0
    } else {
        now_ms().saturating_sub(last) / 1000
    };
    LlamaServerStatus {
        running,
        model_path,
        port,
        idle_secs,
    }
}

#[tauri::command]
pub async fn gguf_local_status() -> LlamaServerStatus {
    let chat = manager_status(manager()).await;
    if chat.running {
        return chat;
    }
    let vision = manager_status(vision_manager()).await;
    if vision.running {
        return vision;
    }
    chat
}

// ---------------------------------------------------------------------------
// 内置 GGUF 下载目录（unsloth 官方 HF 直链）
// ---------------------------------------------------------------------------

/// 远端 UnifiedManifest 未收录 GGUF 组件前的内置下载目录。
/// unsloth 官方 HF 仓库直链 + hf-mirror 回退（国内优先）。
#[derive(Debug, Clone, Serialize)]
pub struct BuiltinGgufEntry {
    pub key: String,
    pub display: String,
    /// models/ 下相对保存路径（download_model 的 url 字段语义）。
    pub file_rel: String,
    /// 近似大小（精确 total 由下载响应 content-length 提供）。
    pub size_bytes: u64,
    pub downloaded: bool,
    /// 就绪时可直接使用的 GGUF 绝对路径（models/llm 落盘即就绪）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolved_path: Option<String>,
    /// 是否提供内置下载（false = 仅本机手动放置，缺失时前端不拉起下载）。
    pub downloadable: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct BuiltinCatalogModel {
    pub(crate) key: &'static str,
    pub(crate) display: &'static str,
    pub(crate) file_rel: &'static str,
    /// 近似字节数（精确 total 由下载响应 content-length 提供）。
    pub(crate) size_bytes: u64,
    pub(crate) gguf_file: &'static str,
    /// 下载源 HF 仓库 id 与仓库内子目录（空串 = 仓库根）。
    pub(crate) download_repo: &'static str,
    pub(crate) download_dir: &'static str,
}

/// 内置 GGUF 目录（本地对话模型切换档）。
///
/// 2026-12-22 起所有推理改由自研 `ai00-engine` 承担，本地对话/视觉槽位不再登记
/// Spark-X2.6（`spark2_5` 架构仅 llama-server 支持），改为在 `gguf_builtin_catalog`
/// 中列出「自研引擎支持且本机存在」的自定义目录 GGUF（如 DeskForge-Qwen3.5-4B）。
/// 旧 llama-server 专属模型槽位已移除；下载目录保持为空，仅按本机文件就绪判定。
const BUILTIN_GGUF: &[BuiltinCatalogModel] = &[];

/// 内置本地 GGUF 模型目录（供 local_models 与上下文设置复用）。
pub(crate) fn builtin_gguf_models() -> &'static [BuiltinCatalogModel] {
    BUILTIN_GGUF
}

pub(crate) fn builtin_gguf_entry(key: &str) -> Option<&'static BuiltinCatalogModel> {
    BUILTIN_GGUF.iter().find(|m| m.key == key)
}

pub(crate) fn builtin_path(entry: &BuiltinCatalogModel) -> PathBuf {
    crate::runtime::get_models_dir().join(entry.file_rel)
}

/// 已知内置模型文件 → 展示名（设置页做友好名称）。
pub(crate) fn builtin_display_for_path(path: &Path) -> Option<String> {
    let file_name = path.file_name()?.to_str()?;
    BUILTIN_GGUF
        .iter()
        .find(|m| m.gguf_file == file_name)
        .map(|m| m.display.to_string())
}

/// 仓库内相对路径（空 download_dir = 仓库根）。
fn builtin_repo_path(entry: &BuiltinCatalogModel) -> String {
    if entry.download_dir.is_empty() {
        entry.gguf_file.to_string()
    } else {
        format!("{}/{}", entry.download_dir, entry.gguf_file)
    }
}

/// 内置 GGUF 下载直链（primary = hf-mirror 国内优先，fallback = huggingface）。
fn builtin_urls(entry: &BuiltinCatalogModel) -> (String, String) {
    let path = builtin_repo_path(entry);
    (
        format!(
            "https://hf-mirror.com/{}/resolve/main/{path}",
            entry.download_repo
        ),
        format!(
            "https://huggingface.co/{}/resolve/main/{path}",
            entry.download_repo
        ),
    )
}

/// 内置 GGUF 下载目录（含本地就绪判定）。
///
/// 就绪判定：models/llm/<file_rel> 落盘即就绪——纯 stat，零扫描开销。
/// unsloth / HF 缓存目录遍历已移除（曾为模型列表打开卡顿的根源）。
#[tauri::command]
pub fn gguf_builtin_catalog() -> Vec<BuiltinGgufEntry> {
    let models_dir = crate::runtime::get_models_dir();
    let mut out: Vec<BuiltinGgufEntry> = BUILTIN_GGUF
        .iter()
        .map(|m| {
            let on_disk = models_dir.join(m.file_rel);
            let resolved_path = if on_disk.exists() {
                Some(on_disk.to_string_lossy().into_owned())
            } else {
                None
            };
            BuiltinGgufEntry {
                key: m.key.to_string(),
                display: m.display.to_string(),
                file_rel: m.file_rel.to_string(),
                size_bytes: m.size_bytes,
                downloaded: resolved_path.is_some(),
                resolved_path,
                downloadable: !m.download_repo.is_empty(),
            }
        })
        .collect();
    // 本地模型槽位只列出自研 ai00-engine 能原生加载的 GGUF（models/llm + 自定义目录）。
    for info in list_gguf_models() {
        let path = Path::new(&info.gguf_path);
        if engine_for(path).is_none() {
            continue;
        }
        let display = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&info.id)
            .to_string();
        out.push(BuiltinGgufEntry {
            key: format!("engine:{}", info.gguf_path),
            display,
            file_rel: info.gguf_path.clone(),
            size_bytes: info.size_bytes,
            downloaded: true,
            resolved_path: Some(info.gguf_path),
            downloadable: false,
        });
    }
    out
}

/// 触发内置 GGUF 模型下载（复用通用下载链路：进度/断点/多源回退）。
#[tauri::command]
pub async fn gguf_builtin_download(key: String) -> Result<String, String> {
    let entry = BUILTIN_GGUF
        .iter()
        .find(|m| m.key == key)
        .ok_or_else(|| format!("unknown builtin gguf model: {key}"))?;
    if entry.download_repo.is_empty() {
        return Err(format!(
            "{} 仅支持本机手动放置：请把 {} 放入 models/llm/ 后重启客户端",
            entry.display, entry.gguf_file
        ));
    }
    let (primary, fallback) = builtin_urls(entry);
    // ModelScope 与 HF 同仓镜像（sync-models.py 双推），国内直连最稳
    let ms_url = format!(
        "https://modelscope.cn/models/cgisky/Ai00-X/resolve/master/{}",
        builtin_repo_path(entry)
    );
    let info = super::model_checker::ModelUpdateInfo {
        component: "llm-gguf".to_string(),
        name: entry.key.to_string(),
        key: entry.key.to_string(),
        url: entry.file_rel.to_string(),
        download_url: primary,
        available_hosts: [("hf".to_string(), fallback), ("ms".to_string(), ms_url)]
            .into_iter()
            .collect(),
        local_hash: None,
        remote_hash: "builtin-catalog".to_string(),
        needs_update: true,
    };
    crate::model_init::download_model(info).await
}

/// 懒启动/复用 ai00-engine serve（base URL 写入 core 全局槽），
/// 使 agent 通道的 `gguf-local:<path>` 引用可直接解析（无需先经 plugin 通道）。
#[tauri::command]
pub async fn gguf_ensure_server(gguf_path: String) -> Result<String, String> {
    ensure_llama_server(&gguf_path).await
}
