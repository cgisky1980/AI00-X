use crate::download_manager::DownloadStatus;
use crate::model_init::DOWNLOAD_MANAGER;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Duration;
use tokio::sync::Mutex;

const BUNDLED: &str = include_str!("../../../../local-models-manifest.json");

/// 内置 GGUF 模型在 `models/llm/` 的就绪路径。
fn builtin_model_path(entry: &crate::llama_server_manager::BuiltinCatalogModel) -> PathBuf {
    crate::llama_server_manager::builtin_path(entry)
}

/// 当前逻辑 `local` 指向的物理后端：优先 `ai.local_model`；否则沿用 primary 的物理
/// 本地引用；否则默认使用 agent/GUI 微调的 Qwen3.5-4B（视觉槽位同款，一个模型
/// 双用对话与 grounding）；再回退内置 GGUF 目录。没有可用本地模型时返回空串。
pub async fn selected_local_ref() -> String {
    if let Ok(service) = ai00_x_core::service::config::get_global_config_service() {
        if let Ok(config) = service
            .get_config::<ai00_x_core::service::config::GlobalConfig>(None)
            .await
        {
            if let Some(selected) = config
                .ai
                .local_model
                .as_deref()
                .map(str::trim)
                .filter(|v| !v.is_empty() && *v != "local")
                .filter(|v| local_ref_available(v))
            {
                return selected.to_string();
            }
            if let Some(primary) = config
                .ai
                .default_models
                .primary
                .as_deref()
                .map(str::trim)
                .filter(|v| ai00_x_core::service::config::types::is_physical_local_ref(v))
                .filter(|v| local_ref_available(v))
            {
                return primary.to_string();
            }
        }
    }
    // 默认本地对话模型：DeskForge-Qwen3.5-4B（带 mmproj 的 agent/GUI 微调 Qwen3.5-4B）。
    if let Some(vision_ref) = crate::dsh_manager::resolve_vision_gguf_ref() {
        return vision_ref;
    }
    for entry in crate::llama_server_manager::builtin_gguf_models() {
        if builtin_model_path(entry).is_file() {
            return format!("local-model:{}", entry.key);
        }
    }
    String::new()
}

/// 旧配置（如已下线的 `local-model:spark-*` / `rwkv-local`）或已移走的模型文件不算可用，
/// 让 `selected_local_ref` 自动回落到当前默认（DeskForge Qwen3.5-4B）。
fn local_ref_available(reference: &str) -> bool {
    if reference == "rwkv-local" || reference.starts_with("rwkv-local:") {
        return false;
    }
    if let Some(key) = reference.strip_prefix("local-model:") {
        return crate::llama_server_manager::builtin_gguf_entry(key).is_some();
    }
    if let Some(path) = reference.strip_prefix("gguf-local:") {
        return Path::new(path).is_file()
            && crate::llama_server_manager::engine_arch_supported(Path::new(path));
    }
    true
}

/// 当前本地选择的（物理引用, 展示名, 上下文窗口）——供网关模型列表与状态展示。
pub async fn selected_local_info() -> (String, String, Option<u32>) {
    let reference = selected_local_ref().await;
    if let Some(key) = reference.strip_prefix("local-model:") {
        if let Some(entry) = crate::llama_server_manager::builtin_gguf_entry(key) {
            let path = builtin_model_path(entry);
            let cw = crate::gguf_context::effective_context_window(&path)
                .await
                .or(Some(32768));
            return (reference, entry.display.to_string(), cw);
        }
        return (reference.clone(), key.to_string(), None);
    }
    if let Some(path_str) = reference.strip_prefix("gguf-local:") {
        let path = Path::new(path_str);
        let display = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(path_str)
            .to_string();
        let cw = crate::gguf_context::effective_context_window(path).await;
        return (reference, display, cw);
    }
    if reference.is_empty() {
        return (reference.clone(), "未安装本地模型".to_string(), None);
    }
    (reference.clone(), reference, None)
}

const SOURCES: &[&str] = &[
    "https://modelscope.cn/models/cgisky/Ai00-X/resolve/master/local-models-manifest.json",
    "https://huggingface.co/cgisky/ai00-x/resolve/main/local-models-manifest.json",
    "https://raw.githubusercontent.com/cgisky1980/AI00-X/master/local-models-manifest.json",
];

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Backend {
    Gguf,
}

#[derive(Clone, Deserialize, Serialize)]
struct ModelFile {
    name: String,
    size: u64,
    sha256: String,
    urls: Vec<String>,
}

#[derive(Clone, Deserialize, Serialize)]
struct ModelRelease {
    id: String,
    name: String,
    backend: Backend,
    version: u32,
    min_llama_build: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    context_window: Option<u32>,
    files: Vec<ModelFile>,
}

#[derive(Serialize)]
pub struct CatalogEntry {
    key: String,
    display: String,
    version: u32,
    installed_version: Option<u32>,
    size_bytes: u64,
    available: bool,
    install: Option<InstallStatus>,
}

#[derive(Clone, Default, Serialize)]
pub struct InstallStatus {
    running: bool,
    progress: u8,
    error: Option<String>,
}

static INSTALLS: LazyLock<Mutex<HashMap<String, InstallStatus>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static CATALOG: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

fn root() -> PathBuf {
    crate::runtime::get_models_dir().join("curated")
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
}

fn parse_catalog(bytes: &[u8]) -> Result<Vec<ModelRelease>, String> {
    let releases: Vec<ModelRelease> = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let mut ids = HashSet::new();
    for release in &releases {
        let mut names = HashSet::new();
        let valid_files = release.files.iter().all(|file| {
            !file.name.is_empty()
                && file.name.as_bytes()[0].is_ascii_alphanumeric()
                && file
                    .name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
                && names.insert(file.name.to_ascii_lowercase())
                && file.size > 0
                && file.sha256.len() == 64
                && file.sha256.bytes().all(|c| c.is_ascii_hexdigit())
                && !file.urls.is_empty()
                && file.urls.iter().all(|url| url.starts_with("https://"))
        });
        let layout = match (release.backend, release.files.as_slice()) {
            (Backend::Gguf, files) => {
                !files.is_empty() && files.iter().all(|file| file.name.ends_with(".gguf"))
            }
        };
        if !valid_id(&release.id)
            || !ids.insert(&release.id)
            || release.version == 0
            || release.name.trim().is_empty()
            || !valid_files
            || !layout
            || release
                .files
                .iter()
                .try_fold(0u64, |sum, file| sum.checked_add(file.size))
                .is_none()
        {
            return Err(format!("Invalid local model release: {}", release.id));
        }
    }
    Ok(releases)
}

fn bundled_catalog() -> Vec<ModelRelease> {
    parse_catalog(BUNDLED.as_bytes()).expect("valid bundled model manifest")
}

/// 内置清单是唯一白名单：远端/旧缓存里已下架的模型（Qwen/Spark/Inkling、
/// RWKV 7B 等）不再返回，避免模型选择器与网关重新暴露。
fn bundled_ids() -> HashSet<String> {
    bundled_catalog()
        .into_iter()
        .map(|release| release.id)
        .collect()
}

fn cached_catalog() -> Vec<ModelRelease> {
    let allowed = bundled_ids();
    std::fs::read(root().join("catalog.json"))
        .ok()
        .and_then(|data| parse_catalog(&data).ok())
        .unwrap_or_else(bundled_catalog)
        .into_iter()
        .filter(|release| allowed.contains(&release.id))
        .collect()
}

async fn refresh_catalog() -> Vec<ModelRelease> {
    let _guard = CATALOG.lock().await;
    let allowed = bundled_ids();
    let mut releases = cached_catalog();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build();
    if let Ok(client) = client {
        for source in SOURCES {
            let Ok(response) = client
                .get(*source)
                .send()
                .await
                .and_then(|r| r.error_for_status())
            else {
                continue;
            };
            let Ok(bytes) = response.bytes().await else {
                continue;
            };
            let Ok(remote) = parse_catalog(&bytes) else {
                continue;
            };
            for release in remote {
                if !allowed.contains(&release.id) {
                    continue;
                }
                if let Some(current) = releases.iter_mut().find(|current| current.id == release.id)
                {
                    if release.version > current.version && release.backend == current.backend {
                        *current = release;
                    }
                } else {
                    releases.push(release);
                }
            }
        }
    }
    if let Ok(bytes) = serde_json::to_vec(&releases) {
        let dir = root();
        if tokio::fs::create_dir_all(&dir).await.is_ok()
            && tokio::fs::write(dir.join("catalog.tmp"), bytes)
                .await
                .is_ok()
        {
            let _ = tokio::fs::rename(dir.join("catalog.tmp"), dir.join("catalog.json")).await;
        }
    }
    releases
}

fn compatible(_release: &ModelRelease) -> bool {
    true
}

fn installed(id: &str) -> Option<(ModelRelease, PathBuf)> {
    std::fs::read_dir(root().join(id))
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let version = entry.file_name().to_str()?.parse::<u32>().ok()?;
            let path = entry.path();
            let release = parse_catalog(&std::fs::read(path.join("release.json")).ok()?)
                .ok()?
                .pop()?;
            (release.id == id
                && release.version == version
                && compatible(&release)
                && release.files.iter().all(|file| {
                    std::fs::metadata(path.join(&file.name))
                        .is_ok_and(|meta| meta.is_file() && meta.len() == file.size)
                }))
            .then_some((release, path))
        })
        .max_by_key(|(release, _)| release.version)
}

#[tauri::command]
pub async fn local_model_catalog(refresh: bool) -> Vec<CatalogEntry> {
    let releases = if refresh {
        refresh_catalog().await
    } else {
        cached_catalog()
    };
    let tasks = INSTALLS.lock().await;
    releases
        .into_iter()
        .map(|release| CatalogEntry {
            installed_version: installed(&release.id).map(|(entry, _)| entry.version),
            install: tasks.get(&release.id).cloned(),
            key: release.id.clone(),
            display: release.name.clone(),
            version: release.version,
            size_bytes: release.files.iter().map(|file| file.size).sum(),
            available: compatible(&release),
        })
        .collect()
}

/// 已安装的 curated GGUF 模型：(绝对路径, 展示名)。供上下文设置页合并展示。
pub fn installed_gguf_entries() -> Vec<(String, String)> {
    cached_catalog()
        .into_iter()
        .filter_map(|release| {
            if release.backend != Backend::Gguf {
                return None;
            }
            let (installed_release, path) = installed(&release.id)?;
            let first = installed_release.files.first()?;
            Some((
                path.join(&first.name).to_string_lossy().into_owned(),
                release.name,
            ))
        })
        .collect()
}

#[tauri::command]
pub async fn install_local_model(id: String, version: u32) -> Result<(), String> {
    let release = cached_catalog()
        .into_iter()
        .find(|release| release.id == id && release.version == version && compatible(release))
        .ok_or_else(|| "Model release is unavailable. Refresh the model catalog.".to_string())?;
    let mut tasks = INSTALLS.lock().await;
    if tasks.get(&id).is_some_and(|task| task.running) {
        return Ok(());
    }
    tasks.insert(
        id.clone(),
        InstallStatus {
            running: true,
            ..Default::default()
        },
    );
    tauri::async_runtime::spawn(async move {
        let error = install(&release).await.err();
        INSTALLS.lock().await.insert(
            id,
            InstallStatus {
                running: false,
                progress: if error.is_none() { 100 } else { 0 },
                error,
            },
        );
    });
    Ok(())
}

/// 预热本地模型（灵动岛打开时调用）：只确保引擎已启动并加载权重，不产生推理。
///
/// 引擎首次加载 GGUF 要 6~8s，原先这笔开销压在用户第一条消息的 facets
/// 上（实测冷 8.4s、热 1.7s）；在岛打开时提前触发，第一条消息也能走热路径。
#[tauri::command]
pub async fn local_model_warmup(reference: String) -> Result<String, String> {
    activate(reference.trim()).await
}

/// 把模型槽或显式引用解析成 `client_factory` 可用的引用。
///
/// 槽位（`primary`/`fast` 及网关别名 `ai00-api`/`ai00-salvo`）指向本地模型
/// （`local-model:`/`gguf-local:`，如 Spark）时，先激活引擎并返回 `gguf-local:<路径>`；
/// 槽位是远端或普通 id 时原样返回。
///
/// 背景：编辑器内联 AI、一次性补全等入口直接 `get_client_resolved("primary")`，
/// 而 primary 设成虚拟本地 id 时模型清单里没有对应条目，工厂解析失败，表现为
/// 「Primary model not configured or invalid」。这里与 `ai_complete_once` 同一口径：
/// 先激活本地引擎（加载 GGUF 并写入 base URL），再交给工厂解析。
pub async fn resolve_local_slot(model_ref: &str) -> Result<String, String> {
    let original = model_ref.trim().to_string();
    let mut current = original.clone();
    for _ in 0..4 {
        if current == "local" || current == "rwkv-local" || current.starts_with("rwkv-local:") {
            current = if current == "local" {
                selected_local_ref().await
            } else {
                "local".to_string()
            };
            continue;
        }
        if current.is_empty() {
            return Err("No local model installed (select an ai00-engine GGUF)".to_string());
        }
        if current.starts_with("local-model:") || current.starts_with("gguf-local:") {
            return activate(&current).await;
        }
        let slot_name = match current.as_str() {
            "primary" | "ai00-api" | "ai00-salvo" => "primary",
            "fast" => "fast",
            _ => return Ok(current),
        };
        let Ok(service) = ai00_x_core::service::config::get_global_config_service() else {
            return Ok(original);
        };
        let Ok(config) = service
            .get_config::<ai00_x_core::service::config::GlobalConfig>(None)
            .await
        else {
            return Ok(original);
        };
        let defaults = &config.ai.default_models;
        let slot = if slot_name == "primary" {
            defaults.primary.as_deref()
        } else {
            defaults.fast.as_deref().or(defaults.primary.as_deref())
        };
        match slot.map(str::trim) {
            Some(value) if ai00_x_core::service::config::types::is_physical_local_ref(value) => {
                current = value.to_string();
            }
            Some("local") => {
                current = "local".to_string();
            }
            _ => return Ok(original),
        }
    }
    Ok(current)
}

fn verify(path: &Path, file: &ModelFile) -> std::io::Result<bool> {
    let input = std::fs::File::open(path)?;
    if input.metadata()?.len() != file.size {
        return Ok(false);
    }
    let mut reader = std::io::BufReader::with_capacity(1024 * 1024, input);
    let mut buffer = vec![0; 1024 * 1024];
    let mut hash = Sha256::new();
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hash.finalize()).eq_ignore_ascii_case(&file.sha256))
}

async fn verify_file(path: PathBuf, file: ModelFile) -> Result<bool, String> {
    tokio::task::spawn_blocking(move || verify(&path, &file).unwrap_or(false))
        .await
        .map_err(|e| e.to_string())
}

async fn install(release: &ModelRelease) -> Result<(), String> {
    if installed(&release.id).is_some_and(|(current, _)| current.version >= release.version) {
        return Ok(());
    }
    let parent = root().join(&release.id);
    let staging = parent.join(format!(".{}.partial", release.version));
    tokio::fs::create_dir_all(&staging)
        .await
        .map_err(|e| e.to_string())?;
    let total: u64 = release.files.iter().map(|file| file.size).sum();
    let mut completed = 0;
    for file in &release.files {
        let target = staging.join(&file.name);
        if !verify_file(target.clone(), file.clone()).await? {
            if target.exists() {
                tokio::fs::remove_file(&target)
                    .await
                    .map_err(|e| e.to_string())?;
            }
            let legacy = crate::runtime::get_models_dir()
                .join("llm")
                .join(&file.name);
            if verify_file(legacy.clone(), file.clone()).await? {
                tokio::fs::copy(&legacy, &target)
                    .await
                    .map_err(|e| e.to_string())?;
            } else {
                let task = format!("curated:{}:{}:{}", release.id, release.version, file.name);
                DOWNLOAD_MANAGER
                    .start_with_fallback(task.clone(), file.urls.clone(), target.clone())
                    .await?;
                loop {
                    let state = DOWNLOAD_MANAGER
                        .progress(&task)
                        .await
                        .ok_or("Download disappeared")?;
                    if state.status == DownloadStatus::Failed {
                        return Err(state
                            .error
                            .unwrap_or_else(|| format!("Download failed: {}", file.name)));
                    }
                    if state.status == DownloadStatus::Completed {
                        break;
                    }
                    if let Some(status) = INSTALLS.lock().await.get_mut(&release.id) {
                        status.progress = (((completed + state.progress.min(file.size)) as u128
                            * 100
                            / total as u128) as u8)
                            .min(99);
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            }
            if !verify_file(target, file.clone()).await? {
                return Err(format!("Checksum mismatch: {}", file.name));
            }
        }
        completed += file.size;
    }
    let metadata = serde_json::to_vec(&[release]).map_err(|e| e.to_string())?;
    tokio::fs::write(staging.join("release.json"), metadata)
        .await
        .map_err(|e| e.to_string())?;
    let destination = parent.join(release.version.to_string());
    if destination.exists() {
        tokio::fs::remove_dir_all(&destination)
            .await
            .map_err(|e| e.to_string())?;
    }
    tokio::fs::rename(staging, destination)
        .await
        .map_err(|e| e.to_string())
}

pub async fn activate(reference: &str) -> Result<String, String> {
    let trimmed = reference.trim();
    if trimmed.is_empty() || trimmed == "rwkv-local" || trimmed == "local" {
        let selected = selected_local_ref().await;
        if selected.is_empty() {
            return Err("No local model installed (select an ai00-engine GGUF)".to_string());
        }
        return Box::pin(activate(&selected)).await;
    }
    let resolved_local;
    let reference = if let Some(path) = trimmed.strip_prefix("rwkv-local:") {
        // 旧 path-aware RWKV 引用：.gguf 已转换模型可直接作为 gguf-local 运行。
        if !path.to_ascii_lowercase().ends_with(".gguf") {
            return Err(
                "RWKV .st models are no longer supported; convert them to rwkv7 GGUF first"
                    .to_string(),
            );
        }
        resolved_local = format!("gguf-local:{path}");
        resolved_local.as_str()
    } else {
        trimmed
    };
    if let Some(id) = reference.strip_prefix("local-model:") {
        // 内置本地 GGUF 槽位：按 models/llm 文件就绪判定。
        if let Some(entry) = crate::llama_server_manager::builtin_gguf_entry(id) {
            let path = builtin_model_path(entry);
            if path.is_file() {
                return activate_gguf(&path.to_string_lossy()).await;
            }
            return Err(format!("Local model {id} is not installed"));
        }
        if !valid_id(id) {
            return Err("Invalid local model ID".into());
        }
        let (release, path) =
            installed(id).ok_or_else(|| format!("Local model {id} is not installed"))?;
        let model = path
            .join(&release.files[0].name)
            .to_string_lossy()
            .into_owned();
        return activate_gguf(&model).await;
    }
    if let Some(path) = reference.strip_prefix("gguf-local:") {
        return activate_gguf(path).await;
    }
    Ok(reference.into())
}

async fn activate_gguf(path: &str) -> Result<String, String> {
    // ensure_llama_server 负责写入 `gguf路径 -> base URL` 映射（按槽位区分对话/视觉）。
    crate::llama_server_manager::ensure_llama_server(path).await?;
    Ok(format!("gguf-local:{path}"))
}

/// 走当前本地 GGUF 引擎（自研 `ai00-engine serve`）的一次性对话补全。
/// 供岛上私聊、记忆关系抽取等轻量本地调用共用。
pub async fn local_chat_complete(
    system: Option<&str>,
    user: &str,
    max_tokens: u32,
) -> Result<String, String> {
    use ai00_x_core::infrastructure::ai::AIClientFactory;
    let factory = AIClientFactory::get_global()
        .map_err(|e| format!("Failed to get AI client factory: {e}"))?;
    let model_ref = resolve_local_slot("local").await?;
    let client = factory
        .get_client_resolved(&model_ref)
        .await
        .map_err(|e| format!("Failed to resolve local model client: {e}"))?;
    let client = std::sync::Arc::new(client.as_ref().with_max_tokens(max_tokens));
    let mut messages = Vec::new();
    if let Some(system) = system.map(str::trim).filter(|s| !s.is_empty()) {
        messages.push(ai00_x_core::util::types::message::Message::system(
            system.to_string(),
        ));
    }
    messages.push(ai00_x_core::util::types::message::Message::user(
        user.to_string(),
    ));
    let response = client
        .send_message(messages, None)
        .await
        .map_err(|e| format!("local model call failed: {e}"))?;
    Ok(response.text.trim().to_string())
}

pub fn installed_gguf_bytes(path: &Path) -> Option<u64> {
    let model = path.parent()?.parent()?;
    if model.parent()? != root() {
        return None;
    }
    let metadata = std::fs::read(path.parent()?.join("release.json")).ok()?;
    let release = parse_catalog(&metadata).ok()?.pop()?;
    Some(release.files.iter().map(|file| file.size).sum())
}
