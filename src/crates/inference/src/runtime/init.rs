use once_cell::sync::OnceCell;
use std::path::PathBuf;

static RUNTIME_DIR: OnceCell<PathBuf> = OnceCell::new();
static MODELS_DIR: OnceCell<PathBuf> = OnceCell::new();

pub fn get_app_root_dir() -> PathBuf {
    let exe_path = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("."));
    exe_path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_default()
}

fn compute_dirs() -> (PathBuf, PathBuf) {
    // Allow environment variable overrides so that models/runtime can live
    // outside the target directory (surviving `cargo clean`).
    let exe_dir = get_app_root_dir();
    let runtime = std::env::var("AI00X_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| exe_dir.join("runtime"));
    let models = std::env::var("AI00X_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| exe_dir.join("models"));

    (runtime, models)
}

pub fn get_runtime_dir() -> PathBuf {
    RUNTIME_DIR
        .get_or_init(|| {
            let (dir, _) = compute_dirs();
            log::info!("[Runtime] Runtime directory: {}", dir.display());
            dir
        })
        .clone()
}

pub fn get_models_dir() -> PathBuf {
    MODELS_DIR
        .get_or_init(|| {
            let (_, dir) = compute_dirs();
            log::info!("[Models] Models directory: {}", dir.display());
            dir
        })
        .clone()
}

/// Startup hook kept for the loader's initialization step. All inference now runs in the
/// self-developed `ai00-engine` sidecars, so the desktop process loads no llama/ggml DLLs.
pub fn init_all_runtimes() -> Result<(), String> {
    log::info!("[Runtime] Runtime dir: {}", get_runtime_dir().display());
    Ok(())
}
