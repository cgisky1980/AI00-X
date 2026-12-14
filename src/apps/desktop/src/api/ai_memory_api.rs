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

    let saved = manager
        .add_memory(memory)
        .await
        .map_err(|e| e.to_string())?;
    if saved.is_island_preference() {
        crate::embedding::relations::wake();
    }
    Ok(saved)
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
        .edit_memory_at(&request.id, request.updated_at.as_deref(), move |memory| {
            memory.title = request.title;
            memory.content = request.content;
            memory.memory_type = request.memory_type;
            memory.tags = request.tags;
            memory.importance = request.importance.clamp(1, 5);
            memory.enabled = request.enabled;
        })
        .await
        .map_err(|e| e.to_string())?;
    crate::embedding::invalidate();
    Ok(changed)
}

use std::collections::HashMap;

#[tauri::command]
pub async fn embed_memory_query(
    path_manager: State<'_, Arc<PathManager>>,
    text: String,
    allowed: HashMap<String, String>,
) -> Result<Vec<crate::embedding::Hit>, String> {
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;
    crate::embedding::search(manager, text, allowed).await
}

#[tauri::command]
pub fn resume_memory_worker() {
    crate::embedding::relations::pause(false);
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
    crate::embedding::invalidate();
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

    let deleted = manager
        .delete_memory(&id)
        .await
        .map_err(|e| e.to_string())?;
    crate::embedding::invalidate();
    Ok(deleted)
}

#[tauri::command]
pub async fn toggle_memory(
    path_manager: State<'_, Arc<PathManager>>,
    id: String,
) -> Result<bool, String> {
    let manager = AIMemoryManager::new(path_manager.inner().clone())
        .await
        .map_err(|e| e.to_string())?;

    let enabled = manager
        .toggle_memory(&id)
        .await
        .map_err(|e| e.to_string())?;
    crate::embedding::invalidate();
    Ok(enabled)
}
