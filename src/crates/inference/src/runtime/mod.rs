pub mod cuda_detect;
pub mod init;

pub const LLAMA_CPP_VERSION: &str = env!("AI00_LLAMA_VERSION");
pub const MNN_VERSION: &str = "1.0.0";

pub use init::{
    find_gguf_lib_dir, find_llama_lib_dir, get_active_backend, get_app_root_dir, get_gguf_dir,
    get_llama_dir, get_mnn_dir, get_models_dir, get_runtime_dir, init_all_runtimes, init_llama_ffi,
    llama_build_lib_dir, set_active_backend, set_library_search_path, sync_ggml_dlls,
};
