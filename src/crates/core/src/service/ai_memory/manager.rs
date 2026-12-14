//! AI memory point manager

use super::types::{AIMemory, MemoryStorage, MemoryType};
use crate::infrastructure::filesystem::{acquire_file_write_lock, atomic_write};
use crate::infrastructure::PathManager;
use crate::util::errors::{Ai00XError, Ai00XResult};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::fs;

/// AI memory point manager
pub struct AIMemoryManager {
    /// Storage file path
    storage_path: PathBuf,
}

#[cfg(test)]
#[path = "test/storage.rs"]
mod tests;

impl AIMemoryManager {
    /// Creates a new memory manager (user-level).
    pub async fn new(path_manager: Arc<PathManager>) -> Ai00XResult<Self> {
        let storage_path = path_manager.user_data_dir().join("ai_memories.json");

        Self::open(storage_path).await
    }

    /// Creates a new memory manager (project-level).
    pub async fn new_project(
        path_manager: Arc<PathManager>,
        workspace_path: &str,
    ) -> Ai00XResult<Self> {
        let workspace_path = PathBuf::from(workspace_path);
        let storage_path = path_manager.project_ai_memories_file(&workspace_path);

        Self::open(storage_path).await
    }

    async fn open(storage_path: PathBuf) -> Ai00XResult<Self> {
        if let Some(parent) = storage_path.parent() {
            fs::create_dir_all(parent).await.map_err(|e| {
                Ai00XError::io(format!("Failed to create memory storage directory: {e}"))
            })?;
        }
        Ok(Self { storage_path })
    }

    async fn load_storage(&self) -> Ai00XResult<MemoryStorage> {
        let bytes = match fs::read(&self.storage_path).await {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(MemoryStorage::new()),
            Err(e) => {
                return Err(Ai00XError::io(format!(
                    "Failed to read memory storage: {e}"
                )))
            }
        };
        let mut storage: MemoryStorage = serde_json::from_slice(&bytes).map_err(|e| {
            Ai00XError::Deserialization(format!("Failed to deserialize memory storage: {e}"))
        })?;
        storage
            .memories
            .retain(|m| !storage.revoked.contains_key(&m.id));
        storage
            .revisions
            .retain(|id, _| !storage.revoked.contains_key(id));
        Ok(storage)
    }

    // Every Tauri request opens its own manager. Lock before reading, otherwise
    // a stale snapshot can restore deleted records when another request saves.
    async fn mutate<T>(
        &self,
        change: impl FnOnce(&mut MemoryStorage) -> Ai00XResult<Option<T>>,
    ) -> Ai00XResult<Option<T>> {
        let lock = acquire_file_write_lock(&self.storage_path).await;
        let _guard = lock.lock().await;
        let mut storage = self.load_storage().await?;
        let result = change(&mut storage)?;
        if result.is_some() {
            let bytes = serde_json::to_vec_pretty(&storage).map_err(|e| {
                Ai00XError::serialization(format!("Failed to serialize memory storage: {e}"))
            })?;
            atomic_write(&self.storage_path, &bytes).await?;
        }
        Ok(result)
    }

    /// Returns the storage path (for debugging and logging).
    pub fn get_storage_path(&self) -> &PathBuf {
        &self.storage_path
    }

    /// Adds a memory point.
    pub async fn add_memory(&self, memory: AIMemory) -> Ai00XResult<AIMemory> {
        self.mutate(|storage| {
            if memory.kind == super::MemoryKind::Experience
                && memory.scope == super::MemoryScope::Episode
                && memory.evidence.iter().any(|r| {
                    r.strip_prefix("topic:")
                        .is_some_and(|id| storage.deleted_topics.contains(id))
                })
            {
                return Err(Ai00XError::validation("Deleted topic"));
            }
            if storage.revoked.contains_key(&memory.id)
                || storage.memories.iter().any(|m| m.id == memory.id)
            {
                return Err(Ai00XError::validation("Duplicate or revoked memory ID"));
            }
            storage.add_memory(memory.clone());
            Ok(Some(()))
        })
        .await?;
        Ok(memory)
    }

    pub async fn forget_island_receipts(&self, topic: &str) -> Ai00XResult<usize> {
        if topic.trim().is_empty() {
            return Err(Ai00XError::validation("Missing topic"));
        }
        let reference = format!("topic:{topic}");
        self.mutate(|storage| {
            storage.deleted_topics.insert(topic.to_owned());
            Ok(Some(storage.remove_matching(|m| {
                m.kind == super::MemoryKind::Experience
                    && m.scope == super::MemoryScope::Episode
                    && m.source == "tool_observation"
                    && m.tags.iter().any(|tag| tag == "island-receipt")
                    && m.evidence.contains(&reference)
            })))
        })
        .await
        .map(|n| n.unwrap_or_default())
    }

    /// Validate and revoke the confirmed snapshot in one locked write.
    pub async fn forget_island_preferences(
        &self,
        plan: std::collections::HashMap<String, String>,
    ) -> Ai00XResult<usize> {
        self.mutate(|storage| {
            let mut current = storage.memories.iter().filter(|m| m.is_island_preference());
            if current.clone().count() != plan.len()
                || current.any(|m| plan.get(&m.id) != Some(&m.updated_at))
            {
                return Err(Ai00XError::validation("Preference snapshot changed"));
            }
            Ok(Some(
                storage.remove_matching(AIMemory::is_island_preference),
            ))
        })
        .await
        .map(|n| n.unwrap_or_default())
    }

    pub async fn delete_memory(&self, id: &str) -> Ai00XResult<bool> {
        self.mutate(|storage| Ok(storage.remove_memory(id).then_some(())))
            .await
            .map(|r| r.is_some())
    }

    pub async fn update_memory(&self, memory: AIMemory) -> Ai00XResult<bool> {
        self.mutate(|storage| Ok(storage.update_memory(memory).then_some(())))
            .await
            .map(|r| r.is_some())
    }

    /// Merge legacy form fields into the latest snapshot without widening visibility.
    pub async fn edit_memory(
        &self,
        id: &str,
        edit: impl FnOnce(&mut AIMemory),
    ) -> Ai00XResult<bool> {
        self.edit_memory_at(id, None, edit).await
    }

    pub async fn edit_memory_at(
        &self,
        id: &str,
        expected: Option<&str>,
        edit: impl FnOnce(&mut AIMemory),
    ) -> Ai00XResult<bool> {
        self.mutate(|storage| {
            let Some(mut memory) = storage.memories.iter().find(|m| m.id == id).cloned() else {
                return Ok(None);
            };
            if expected.is_some_and(|version| version != memory.updated_at) {
                return Err(Ai00XError::validation("Memory version changed"));
            }
            edit(&mut memory);
            memory.id = id.to_owned();
            Ok(storage.update_memory(memory).then_some(()))
        })
        .await
        .map(|result| result.is_some())
    }

    pub async fn get_all_memories(&self) -> Ai00XResult<Vec<AIMemory>> {
        Ok(self.load_storage().await?.memories)
    }

    pub async fn get_enabled_memories(&self) -> Ai00XResult<Vec<AIMemory>> {
        Ok(self
            .get_all_memories()
            .await?
            .into_iter()
            .filter(|m| {
                m.enabled
                    && m.is_valid_now()
                    && m.scope == super::MemoryScope::User
                    && m.kind != super::MemoryKind::Belief
            })
            .collect())
    }

    /// Gets memory points for prompt assembly.
    /// Returns a formatted string that can be appended to the prompt directly.
    pub async fn get_memories_for_prompt(&self) -> Ai00XResult<Option<String>> {
        let memories = self.get_enabled_memories().await?;

        if memories.is_empty() {
            return Ok(None);
        }

        let mut sorted_memories = memories;
        sorted_memories.sort_by_key(|b| std::cmp::Reverse(b.importance));

        let mut prompt = String::from("# Memory Points\n");
        prompt.push_str("The following are important memory points set by the user, consider these information in the conversation\n\n");

        for memory in sorted_memories.iter() {
            let type_label = match memory.memory_type {
                MemoryType::TechPreference => "Technology Preference",
                MemoryType::ProjectContext => "Project Context",
                MemoryType::UserHabit => "User Habit",
                MemoryType::CodePattern => "Code Pattern",
                MemoryType::Decision => "Architecture Decision",
                MemoryType::Other => "Others",
            };

            prompt.push_str(&format!(
                "## {} [{}] (Importance: {}/5)\n{}\n",
                memory.title, type_label, memory.importance, memory.content
            ));
            prompt.push('\n');
        }
        prompt.push('\n');

        Ok(Some(prompt))
    }

    /// Toggles whether a memory point is enabled.
    pub async fn toggle_memory(&self, id: &str) -> Ai00XResult<bool> {
        self.mutate(|storage| {
            let Some(memory) = storage.memories.iter_mut().find(|m| m.id == id) else {
                return Ok(None);
            };
            memory.enabled = !memory.enabled;
            memory.updated_at = chrono::Utc::now().to_rfc3339();
            Ok(Some(memory.enabled))
        })
        .await
        .map(|r| r.unwrap_or(false))
    }
}
