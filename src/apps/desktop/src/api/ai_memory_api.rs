//! AI Memory Points API

use ai00_x_core::infrastructure::PathManager;
use ai00_x_core::service::ai_memory::{
    AIMemory, AIMemoryManager, MemoryKind, MemoryScope, MemoryType,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tauri::State;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateMemoryRequest {
    pub title: String,
    pub content: String,
    #[serde(rename = "type")]
    pub memory_type: MemoryType,
    pub importance: u8,
    pub tags: Option<Vec<String>>,
    #[serde(default)]
    pub kind: Option<MemoryKind>,
    #[serde(default)]
    pub scope: Option<MemoryScope>,
    #[serde(default)]
    pub confidence: Option<f32>,
    #[serde(default)]
    pub evidence: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateMemoryRequest {
    pub id: String,
    #[serde(default)]
    pub updated_at: Option<String>,
    pub title: String,
    pub content: String,
    #[serde(rename = "type")]
    pub memory_type: MemoryType,
    pub importance: u8,
    pub tags: Vec<String>,
    pub enabled: bool,
    #[serde(default)]
    pub kind: Option<MemoryKind>,
    #[serde(default)]
    pub scope: Option<MemoryScope>,
}

#[tauri::command]
pub async fn get_all_memories(
    path_manager: State<'_, Arc<PathManager>>,
) -> Result<Vec<AIMemory>, String> {
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;

    manager.get_all_memories().await.map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn add_memory(
    path_manager: State<'_, Arc<PathManager>>,
    request: CreateMemoryRequest,
) -> Result<AIMemory, String> {
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;

    let mut memory = AIMemory::new(
        request.title,
        request.content,
        request.memory_type,
        request.importance,
    );

    if let Some(tags) = request.tags {
        memory.tags = tags;
    }
    if let Some(kind) = request.kind {
        memory.kind = kind;
    }
    if let Some(scope) = request.scope {
        memory.scope = scope;
    }
    if let Some(confidence) = request.confidence {
        memory.confidence = confidence.clamp(0.0, 1.0);
    }
    if let Some(evidence) = request.evidence {
        memory.evidence = evidence;
    }
    if memory.kind == MemoryKind::Experience {
        memory.source = "tool_observation".into();
    }
    if memory.kind == MemoryKind::Fact
        && memory.tags.iter().any(|tag| tag == "island")
        && memory.memory_type == MemoryType::UserHabit
    {
        memory.source = "user_explicit".into();
    }

    manager.add_memory(memory).await.map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn update_memory(
    path_manager: State<'_, Arc<PathManager>>,
    request: UpdateMemoryRequest,
) -> Result<bool, String> {
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;

    let changed = manager
        .edit_memory_at(&request.id, request.updated_at.as_deref(), |memory| {
            memory.title = request.title;
            memory.content = request.content;
            memory.memory_type = request.memory_type;
            memory.tags = request.tags;
            memory.importance = request.importance.clamp(1, 5);
            memory.enabled = request.enabled;
        })
        .await
        .map_err(|e| e.to_string())?;
    invalidate_index();
    Ok(changed)
}

// Process-local only. The encoder is immutable for its lifetime, so changing
// weights on restart also discards every previous vector.
use crate::embedding::{cosine_similarity, embed_texts, EMBEDDING_DIMENSION};
use std::collections::HashMap;
use std::sync::Mutex;
type Index = HashMap<(String, String), Vec<f32>>;
static INDEX: Mutex<Option<Index>> = Mutex::new(None);
static REVISION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
use std::sync::atomic::Ordering::SeqCst;

fn invalidate_index() {
    REVISION.fetch_add(1, SeqCst);
    if let Ok(mut index) = INDEX.lock() {
        *index = None;
    }
}

#[tauri::command]
pub async fn embed_memory_query(
    path_manager: State<'_, Arc<PathManager>>,
    text: String,
) -> Result<Vec<(String, String, f32)>, String> {
    let revision = REVISION.load(SeqCst);
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;
    let cards = manager
        .get_enabled_memories()
        .await
        .map_err(|e| e.to_string())?;
    tokio::task::spawn_blocking(move || {
        let mut guard = INDEX.try_lock().map_err(|_| "index busy")?;
        if revision != REVISION.load(SeqCst) {
            return Err("stale index".into());
        }
        let index = guard.get_or_insert_with(HashMap::new);
        let mut inputs = vec![text.chars().take(512).collect::<String>()];
        let mut missing = Vec::new();
        let mut keys = Vec::new();
        for card in cards {
            if card.content.chars().count() > 140 {
                continue;
            }
            let key = (card.id, card.updated_at);
            if !index.contains_key(&key) {
                inputs.push(card.content);
                missing.push(key.clone());
            }
            keys.push(key);
        }
        let mut vectors = embed_texts(&inputs)
            .map_err(|_| "encoder unavailable")?
            .into_iter();
        if vectors.len() != inputs.len()
            || vectors
                .as_slice()
                .iter()
                .any(|v| v.len() != EMBEDDING_DIMENSION || !v.iter().all(|x| x.is_finite()))
        {
            return Err("invalid embedding batch".into());
        }
        let query = vectors.next().ok_or("empty query")?;
        index.extend(missing.into_iter().zip(vectors));
        let results = keys
            .into_iter()
            .map(|key| {
                let similarity = cosine_similarity(&query, &index[&key]);
                (key.0, key.1, similarity)
            })
            .collect();
        if revision != REVISION.load(SeqCst) {
            return Err("stale index".into());
        }
        Ok(results)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Bypass routing, cloud fallback, session state and prompt dumps.
#[tauri::command]
pub async fn island_private_chat(prompt: String) -> Result<String, String> {
    if std::env::var_os("AI00X_RWKV_PROMPT_DEBUG").is_some() {
        return Err("prompt debugging enabled".into());
    }
    crate::rwkv_llm::rwkv_chat(
        format!("User: {prompt}\n\nAssistant: "),
        512,
        1.0,
        0.85,
        40,
        0.2,
        0.2,
        0.996,
        None,
        Some("chat".into()),
    )
    .await
    .map(|reply| reply.text)
    .map_err(|_| "local inference unavailable".into())
}

#[tauri::command]
pub async fn forget_island_receipts(
    path_manager: State<'_, Arc<PathManager>>,
    topic: String,
) -> Result<usize, String> {
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;
    manager
        .forget_island_receipts(&topic)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn forget_island_preferences(
    path_manager: State<'_, Arc<PathManager>>,
    plan: HashMap<String, String>,
) -> Result<usize, String> {
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;
    let count = manager
        .forget_island_preferences(plan)
        .await
        .map_err(|e| e.to_string())?;
    invalidate_index();
    Ok(count)
}

#[tauri::command]
pub async fn delete_memory(
    path_manager: State<'_, Arc<PathManager>>,
    id: String,
) -> Result<bool, String> {
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;

    let result = manager.delete_memory(&id).await.map_err(|e| e.to_string());
    invalidate_index();
    result
}

#[tauri::command]
pub async fn toggle_memory(
    path_manager: State<'_, Arc<PathManager>>,
    id: String,
) -> Result<bool, String> {
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;

    let result = manager.toggle_memory(&id).await.map_err(|e| e.to_string());
    invalidate_index();
    result
}
