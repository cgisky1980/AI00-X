//! ASR (Automatic Speech Recognition) Tauri command API.
//!
//! Currently provides:
//! - `asr_inspect_gguf` — inspect any GGUF file's metadata + tensor structure.
//!   Used to understand model layout before implementing inference.
//! - `asr_transcribe_file` — transcribe a local audio file.

use serde::Serialize;
use std::path::{Path, PathBuf};

use crate::asr::gguf::{GgufReader, MetaValue, TensorMeta};

/// Simplified metadata entry for the frontend.
#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct GgufMetaEntry {
    pub key: String,
    pub value: String,
}

/// Simplified tensor info for the frontend.
#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct GgufTensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub type_name: String,
    pub type_id: u32,
    pub num_elems: usize,
    /// Estimated byte size in the GGUF file (quantized).
    pub byte_size: usize,
}

/// Result of inspecting a GGUF file.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufInspectResult {
    pub path: String,
    pub architecture: Option<String>,
    pub tensor_count: usize,
    pub metadata: Vec<GgufMetaEntry>,
    pub tensors: Vec<GgufTensorInfo>,
    /// Tensors grouped by prefix (e.g. "blk.0", "audio", "token_embd").
    pub tensor_groups: Vec<(String, usize)>,
}

/// 文件转写结果。
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrTranscribeResult {
    pub text: String,
    pub ms: u64,
}

/// 转写本地音频文件（wav）。
///
/// 评测与音频导入场景使用。只读源文件：先复制到临时文件再交给 ASR worker
/// （`AsrTask::File` 分支在转写后会删除传入文件，不能把调用方路径直接送进去）。
#[tauri::command]
pub async fn asr_transcribe_file(path: String) -> Result<AsrTranscribeResult, String> {
    let source = PathBuf::from(&path);
    if !source.is_file() {
        return Err(format!("audio file not found: {path}"));
    }
    let started = std::time::Instant::now();
    let temp = std::env::temp_dir().join(format!("ai00x-asr-{}.wav", uuid::Uuid::new_v4()));
    tokio::fs::copy(&source, &temp)
        .await
        .map_err(|e| format!("copy audio to temp: {e}"))?;
    let temp_path = temp.to_string_lossy().to_string();
    let text = tokio::task::spawn_blocking(move || crate::model_init::transcribe_file(temp_path))
        .await
        .map_err(|e| format!("ASR task join failed: {e}"))??;
    Ok(AsrTranscribeResult {
        text,
        ms: started.elapsed().as_millis() as u64,
    })
}

/// Inspect a GGUF file: return all metadata and tensor info.
///
/// This is a read-only operation — it only parses the GGUF header, not the
/// tensor data. Safe to call on large model files.
#[tauri::command]
pub async fn asr_inspect_gguf(path: String) -> Result<GgufInspectResult, String> {
    let p = Path::new(&path);
    if !p.exists() {
        return Err(format!("File not found: {}", path));
    }

    let reader = GgufReader::open(p).map_err(|e| format!("Failed to open GGUF: {}", e))?;

    let architecture = reader.architecture().map(|s| s.to_string());

    // Serialize metadata to string representations.
    let mut metadata: Vec<GgufMetaEntry> = reader
        .metadata()
        .iter()
        .map(|(k, v)| GgufMetaEntry {
            key: k.clone(),
            value: meta_value_to_string(v),
        })
        .collect();
    metadata.sort_by(|a, b| a.key.cmp(&b.key));

    // Serialize tensor info.
    let tensors: Vec<GgufTensorInfo> = reader
        .list_tensors()
        .iter()
        .map(|t| GgufTensorInfo {
            name: t.name.clone(),
            shape: t.shape.clone(),
            type_name: t.type_name().to_string(),
            type_id: t.type_id,
            num_elems: t.num_elems(),
            byte_size: GgufReader::tensor_byte_size(t.type_id, t.num_elems()),
        })
        .collect();

    // Group tensors by prefix (everything before the last '.').
    let mut groups: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for t in reader.list_tensors() {
        let prefix = t
            .name
            .rsplit_once('.')
            .map(|(p, _)| p)
            .unwrap_or("(root)")
            .to_string();
        *groups.entry(prefix).or_insert(0) += 1;
    }
    let mut tensor_groups: Vec<(String, usize)> = groups.into_iter().collect();
    tensor_groups.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    Ok(GgufInspectResult {
        path,
        architecture,
        tensor_count: reader.tensors().len(),
        metadata,
        tensors,
        tensor_groups,
    })
}

fn meta_value_to_string(v: &MetaValue) -> String {
    match v {
        MetaValue::UInt8(x) => x.to_string(),
        MetaValue::Int8(x) => x.to_string(),
        MetaValue::UInt16(x) => x.to_string(),
        MetaValue::Int16(x) => x.to_string(),
        MetaValue::UInt32(x) => x.to_string(),
        MetaValue::Int32(x) => x.to_string(),
        MetaValue::UInt64(x) => x.to_string(),
        MetaValue::Int64(x) => x.to_string(),
        MetaValue::Float32(x) => format!("{:.6}", x),
        MetaValue::Float64(x) => format!("{:.6}", x),
        MetaValue::Bool(x) => x.to_string(),
        MetaValue::String(s) => s.clone(),
        MetaValue::Array(arr) => {
            if arr.is_empty() {
                "[]".to_string()
            } else if arr.len() <= 5 {
                format!(
                    "[{}]",
                    arr.iter()
                        .map(meta_value_to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                format!(
                    "[{}, ... ({} items)]",
                    arr.iter()
                        .take(3)
                        .map(meta_value_to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                    arr.len()
                )
            }
        }
    }
}

// Suppress unused import warning for TensorMeta — used in type annotations.
#[allow(unused_imports)]
use TensorMeta as _TensorMeta;
