//! mtmd FFI: llama.cpp multimodal audio front-end.
//!
//! Used by Qwen3-ASR (`qwen3a` encoder) and by the Qwen3-TTS code2wav
//! decoder (`mtmd_gen_audio_process` with `GEN_WAV`). Both run through
//! llama.cpp / ggml on the CUDA backend when available. No ONNX Runtime.

use std::ffi::{c_char, c_void, CStr, CString};
use std::os::raw::c_int;
use std::path::Path;
use std::sync::Arc;

use libloading::Library;

use super::llama::{LlamaContext, LlamaModel};

/// Mirrors `struct mtmd_context_params` from llama.cpp b12977 `tools/mtmd/mtmd.h`.
#[repr(C)]
struct MtmdContextParams {
    use_gpu: bool,
    device: *mut c_void,
    print_timings: bool,
    n_threads: c_int,
    image_marker: *const c_char,
    media_marker: *const c_char,
    flash_attn_type: c_int,
    warmup: bool,
    image_min_tokens: c_int,
    image_max_tokens: c_int,
    cb_eval: *mut c_void,
    cb_eval_user_data: *mut c_void,
    batch_max_tokens: i32,
    progress_callback: *mut c_void,
    progress_callback_user_data: *mut c_void,
}

/// Mirrors `struct mtmd_input_text`.
#[repr(C)]
struct MtmdInputText {
    text: *const c_char,
    text_len: usize,
    add_special: bool,
    parse_special: bool,
}

const MTMD_GEN_PROCESS_TYPE_GEN_WAV: c_int = 1;

/// Mirrors `struct mtmd_gen_inp` (b12977 layout).
#[repr(C)]
struct MtmdGenInp {
    r#type: c_int,
    code0: i32,
    embd: *mut f32,
    top_k: i32,
    top_p: f32,
    temp: f32,
    penalty_repeat: f32,
    penalty_last_n: i32,
    codes: *mut i32,
    n_codes: usize,
    feats: *const f32,
    n_feats: usize,
    speed: f32,
    backbone_state: *const u8,
    backbone_state_size: usize,
    backbone_n_past: i32,
    n_steps: i32,
    cfg_scale: f32,
}

/// Mirrors `struct mtmd_gen_out` (b12977 layout).
#[repr(C)]
struct MtmdGenOut {
    codes: *const i32,
    n_codes: usize,
    feats: *const f32,
    n_feats: usize,
    embd: *const f32,
    is_eos: bool,
    audio: *const f32,
    n_samples: usize,
}

impl Default for MtmdGenOut {
    fn default() -> Self {
        Self {
            codes: std::ptr::null(),
            n_codes: 0,
            feats: std::ptr::null(),
            n_feats: 0,
            embd: std::ptr::null(),
            is_eos: false,
            audio: std::ptr::null(),
            n_samples: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MtmdGenStateParams {
    seed: u32,
}

type FnDefaultMarker = unsafe extern "C" fn() -> *const c_char;
type FnParamsDefault = unsafe extern "C" fn() -> MtmdContextParams;
type FnInit = unsafe extern "C" fn(*const c_char, *const c_void, MtmdContextParams) -> *mut c_void;
type FnFree = unsafe extern "C" fn(*mut c_void);
type FnSupportAudio = unsafe extern "C" fn(*const c_void) -> bool;
type FnAudioSampleRate = unsafe extern "C" fn(*const c_void) -> c_int;
type FnGetMarker = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnBitmapFromAudio = unsafe extern "C" fn(usize, *const f32) -> *mut c_void;
type FnBitmapFree = unsafe extern "C" fn(*mut c_void);
type FnChunksInit = unsafe extern "C" fn() -> *mut c_void;
type FnChunksFree = unsafe extern "C" fn(*mut c_void);
type FnTokenize = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *const MtmdInputText,
    *const *const c_void,
    usize,
) -> i32;
type FnHelperEvalChunks = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const c_void,
    i32,
    i32,
    i32,
    bool,
    *mut i32,
) -> i32;
type FnGenInpDefault = unsafe extern "C" fn(*const c_void) -> MtmdGenInp;
type FnGenStateParamsDefault = unsafe extern "C" fn() -> MtmdGenStateParams;
type FnGenStateInit = unsafe extern "C" fn(*mut c_void, MtmdGenStateParams) -> *mut c_void;
type FnGenStateFree = unsafe extern "C" fn(*mut c_void);
type FnGenStateReset = unsafe extern "C" fn(*mut c_void);
type FnGenAudioProcess =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *const MtmdGenInp, *mut MtmdGenOut) -> i32;

pub struct MtmdContext {
    // Keep the library loaded for the lifetime of the context.
    _lib: Library,
    ptr: *mut c_void,
    marker: String,
    sample_rate: i32,
    supports_audio: bool,
    free: FnFree,
    bitmap_from_audio: FnBitmapFromAudio,
    bitmap_free: FnBitmapFree,
    chunks_init: FnChunksInit,
    chunks_free: FnChunksFree,
    tokenize: FnTokenize,
    eval_chunks: FnHelperEvalChunks,
    gen_inp_default: FnGenInpDefault,
    gen_audio_process: FnGenAudioProcess,
    gen_state_params_default: FnGenStateParamsDefault,
    gen_state_init: FnGenStateInit,
    gen_state_free: FnGenStateFree,
    gen_state_reset: FnGenStateReset,
    gen_state: *mut c_void,
}

// SAFETY: the context is created and used on the same ASR worker thread.
unsafe impl Send for MtmdContext {}

impl MtmdContext {
    pub fn load(mmproj: &Path, model: &Arc<LlamaModel>, use_gpu: bool) -> Result<Self, String> {
        let runtime_dir = crate::runtime::init::find_llama_lib_dir()
            .ok_or_else(|| "llama.cpp runtime directory not found (llama.dll)".to_string())?;
        let dll_path = runtime_dir.join(if cfg!(target_os = "windows") {
            "mtmd.dll"
        } else if cfg!(target_os = "macos") {
            "libmtmd.dylib"
        } else {
            "libmtmd.so"
        });
        if !dll_path.is_file() {
            return Err(format!(
                "mtmd library not found at: {} (reinstall llama.cpp runtime)",
                dll_path.display()
            ));
        }

        let lib = unsafe { Library::new(&dll_path) }
            .map_err(|e| format!("Failed to load {}: {}", dll_path.display(), e))?;

        unsafe {
            let params_default: FnParamsDefault = sym(&lib, b"mtmd_context_params_default\0")?;
            let default_marker: FnDefaultMarker = sym(&lib, b"mtmd_default_marker\0")?;
            let init: FnInit = sym(&lib, b"mtmd_init_from_file\0")?;
            let free: FnFree = sym(&lib, b"mtmd_free\0")?;
            let support_audio: FnSupportAudio = sym(&lib, b"mtmd_support_audio\0")?;
            let audio_sample_rate: FnAudioSampleRate = sym(&lib, b"mtmd_get_audio_sample_rate\0")?;
            let get_marker: FnGetMarker = sym(&lib, b"mtmd_get_marker\0")?;
            let bitmap_from_audio: FnBitmapFromAudio = sym(&lib, b"mtmd_bitmap_init_from_audio\0")?;
            let bitmap_free: FnBitmapFree = sym(&lib, b"mtmd_bitmap_free\0")?;
            let chunks_init: FnChunksInit = sym(&lib, b"mtmd_input_chunks_init\0")?;
            let chunks_free: FnChunksFree = sym(&lib, b"mtmd_input_chunks_free\0")?;
            let tokenize: FnTokenize = sym(&lib, b"mtmd_tokenize\0")?;
            let eval_chunks: FnHelperEvalChunks = sym(&lib, b"mtmd_helper_eval_chunks\0")?;
            let gen_inp_default: FnGenInpDefault = sym(&lib, b"mtmd_gen_inp_default\0")?;
            let gen_audio_process: FnGenAudioProcess = sym(&lib, b"mtmd_gen_audio_process\0")?;
            let gen_state_params_default: FnGenStateParamsDefault =
                sym(&lib, b"mtmd_gen_state_params_default\0")?;
            let gen_state_init: FnGenStateInit = sym(&lib, b"mtmd_gen_state_init\0")?;
            let gen_state_free: FnGenStateFree = sym(&lib, b"mtmd_gen_state_free\0")?;
            let gen_state_reset: FnGenStateReset = sym(&lib, b"mtmd_gen_state_reset\0")?;

            let mut params = params_default();
            params.use_gpu = use_gpu;
            params.print_timings = false;
            params.warmup = true;
            params.n_threads = 4;

            let c_path = CString::new(mmproj.to_string_lossy().as_bytes())
                .map_err(|_| "Invalid mmproj path".to_string())?;
            let ptr = init(c_path.as_ptr(), model.ptr.cast(), params);
            if ptr.is_null() {
                return Err(format!("mtmd_init_from_file failed: {}", mmproj.display()));
            }

            let supports_audio = support_audio(ptr);
            let sample_rate = audio_sample_rate(ptr);
            let marker_ptr = get_marker(ptr);
            let marker = if marker_ptr.is_null() {
                let fallback = default_marker();
                if fallback.is_null() {
                    "<__media__>".to_string()
                } else {
                    CStr::from_ptr(fallback).to_string_lossy().into_owned()
                }
            } else {
                CStr::from_ptr(marker_ptr).to_string_lossy().into_owned()
            };

            Ok(Self {
                _lib: lib,
                ptr,
                marker,
                sample_rate,
                supports_audio,
                free,
                bitmap_from_audio,
                bitmap_free,
                chunks_init,
                chunks_free,
                tokenize,
                eval_chunks,
                gen_inp_default,
                gen_audio_process,
                gen_state_params_default,
                gen_state_init,
                gen_state_free,
                gen_state_reset,
                gen_state: std::ptr::null_mut(),
            })
        }
    }

    pub fn marker(&self) -> &str {
        &self.marker
    }

    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    pub fn supports_audio(&self) -> bool {
        self.supports_audio
    }

    /// Tokenize `prompt` (must contain [`Self::marker`]) with one audio bitmap,
    /// encode it and evaluate it on `ctx`. Returns the new KV position.
    pub fn eval_prompt(
        &self,
        ctx: &mut LlamaContext,
        prompt: &str,
        samples: &[f32],
        n_batch: i32,
    ) -> Result<i32, String> {
        unsafe {
            let bitmap = (self.bitmap_from_audio)(samples.len(), samples.as_ptr());
            if bitmap.is_null() {
                return Err("mtmd_bitmap_init_from_audio failed".to_string());
            }
            let chunks = (self.chunks_init)();
            if chunks.is_null() {
                (self.bitmap_free)(bitmap);
                return Err("mtmd_input_chunks_init failed".to_string());
            }

            let text =
                CString::new(prompt).map_err(|_| "Prompt contains interior NUL".to_string())?;
            let input = MtmdInputText {
                text: text.as_ptr(),
                text_len: text.as_bytes().len(),
                add_special: false,
                parse_special: true,
            };
            let bitmaps = [bitmap as *const c_void];

            let rc = (self.tokenize)(self.ptr, chunks, &input, bitmaps.as_ptr(), bitmaps.len());
            if rc != 0 {
                (self.chunks_free)(chunks);
                (self.bitmap_free)(bitmap);
                return Err(format!("mtmd_tokenize failed: code {}", rc));
            }

            let mut new_n_past: i32 = 0;
            let rc = (self.eval_chunks)(
                self.ptr,
                ctx.ptr.cast(),
                chunks,
                0,
                0,
                n_batch,
                true,
                &mut new_n_past,
            );
            (self.chunks_free)(chunks);
            (self.bitmap_free)(bitmap);

            if rc != 0 {
                return Err(format!("mtmd_helper_eval_chunks failed: code {}", rc));
            }
            Ok(new_n_past)
        }
    }

    /// Reset the GEN_WAV decoder state for a new synthesis session.
    pub fn reset_gen_state(&mut self) {
        if self.ensure_gen_state() {
            unsafe { (self.gen_state_reset)(self.gen_state) };
        }
    }

    fn ensure_gen_state(&mut self) -> bool {
        if !self.gen_state.is_null() {
            return true;
        }
        unsafe {
            let params = (self.gen_state_params_default)();
            let state = (self.gen_state_init)(self.ptr, params);
            if state.is_null() {
                return false;
            }
            self.gen_state = state;
        }
        true
    }

    /// Decode audio codes to PCM via the mmproj code2wav decoder (GEN_WAV).
    ///
    /// `codes` is a flat frame-major buffer (16 codebooks per frame).
    pub fn gen_wav(&mut self, codes: &[i32]) -> Result<Vec<f32>, String> {
        if !self.ensure_gen_state() {
            return Err(
                "mtmd_gen_state_init failed (model does not support audio generation)".to_string(),
            );
        }
        unsafe {
            let mut inp = (self.gen_inp_default)(self.ptr);
            inp.r#type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            inp.codes = codes.as_ptr() as *mut i32;
            inp.n_codes = codes.len();

            let mut out = MtmdGenOut::default();
            let rc = (self.gen_audio_process)(self.ptr, self.gen_state, &inp, &mut out);
            if rc != 0 {
                return Err(format!(
                    "mtmd_gen_audio_process(GEN_WAV) failed: code {}",
                    rc
                ));
            }

            let audio = if out.audio.is_null() || out.n_samples == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(out.audio, out.n_samples).to_vec()
            };
            Ok(audio)
        }
    }
}

impl Drop for MtmdContext {
    fn drop(&mut self) {
        unsafe {
            if !self.gen_state.is_null() {
                (self.gen_state_free)(self.gen_state);
                self.gen_state = std::ptr::null_mut();
            }
            if !self.ptr.is_null() {
                (self.free)(self.ptr);
                self.ptr = std::ptr::null_mut();
            }
        }
    }
}

fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, String> {
    unsafe {
        lib.get::<T>(name)
            .map(|s| *s)
            .map_err(|e| format!("mtmd.dll missing {}: {}", String::from_utf8_lossy(name), e))
    }
}
