//! AI memory point type definitions

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Memory type
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum MemoryType {
    /// Technology preference
    TechPreference,
    /// Project context
    ProjectContext,
    /// User habit
    UserHabit,
    /// Code pattern
    CodePattern,
    /// Architecture decision
    Decision,
    /// Other
    #[default]
    Other,
}

/// Lifecycle of a memory. `Fact` and `Belief` are durable claims, while
/// `Experience` and `Summary` are derived from a conversation or episode.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    #[default]
    Fact,
    Experience,
    Summary,
    Belief,
}

/// Visibility boundary for retrieval.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
#[serde(rename_all = "snake_case")]
pub enum MemoryScope {
    #[default]
    User,
    Project,
    Session,
    Episode,
}

/// AI memory point
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AIMemory {
    /// Unique identifier
    pub id: String,
    /// Title
    pub title: String,
    /// Content
    pub content: String,
    /// Type
    #[serde(rename = "type")]
    pub memory_type: MemoryType,
    /// Tags
    pub tags: Vec<String>,
    /// Source
    pub source: String,
    /// Created time (ISO 8601 format)
    pub created_at: String,
    /// Updated time (ISO 8601 format)
    pub updated_at: String,
    /// Importance 1-5
    pub importance: u8,
    /// Whether enabled
    pub enabled: bool,
    /// Semantic lifecycle kind. Defaults to `fact` for legacy records.
    #[serde(default)]
    pub kind: MemoryKind,
    /// Retrieval visibility boundary.
    #[serde(default)]
    pub scope: MemoryScope,
    /// Evidence references such as message IDs, files, or capture IDs.
    #[serde(default)]
    pub evidence: Vec<String>,
    /// Confidence in the claim, in the inclusive range 0..=1.
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    /// Optional validity interval in RFC3339.
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
}

fn default_confidence() -> f32 {
    1.0
}

impl AIMemory {
    /// Creates a new memory point.
    pub fn new(title: String, content: String, memory_type: MemoryType, importance: u8) -> Self {
        let now = chrono::Utc::now().to_rfc3339();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            title,
            content,
            memory_type,
            tags: vec![],
            source: "User manually added".to_string(),
            created_at: now.clone(),
            updated_at: now,
            importance: importance.min(5),
            enabled: true,
            kind: MemoryKind::Fact,
            scope: MemoryScope::User,
            evidence: vec![],
            confidence: 1.0,
            valid_from: None,
            valid_until: None,
        }
    }

    pub fn is_valid_now(&self) -> bool {
        let now = chrono::Utc::now();
        let after_start = self.valid_from.as_deref().map_or(true, |value| {
            chrono::DateTime::parse_from_rfc3339(value)
                .map_or(true, |date| now >= date.with_timezone(&chrono::Utc))
        });
        let before_end = self.valid_until.as_deref().map_or(true, |value| {
            chrono::DateTime::parse_from_rfc3339(value)
                .map_or(true, |date| now <= date.with_timezone(&chrono::Utc))
        });
        after_start && before_end
    }
}

/// Memory storage
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MemoryStorage {
    /// All memory points
    pub memories: Vec<AIMemory>,
    /// Metadata
    pub metadata: HashMap<String, String>,
    /// Deleted IDs and UTC deletion times only. Legacy files have no ledger.
    #[serde(default)]
    pub revoked: HashMap<String, String>,
}

impl MemoryStorage {
    /// Creates a new storage.
    pub fn new() -> Self {
        Self {
            memories: vec![],
            metadata: HashMap::new(),
            revoked: HashMap::new(),
        }
    }

    /// Adds a memory point.
    pub fn add_memory(&mut self, memory: AIMemory) {
        self.memories.push(memory);
        self.update_metadata();
    }

    /// Removes a memory point.
    pub fn remove_memory(&mut self, id: &str) -> bool {
        let len_before = self.memories.len();
        self.memories.retain(|m| m.id != id);
        let removed = self.memories.len() != len_before;
        if removed {
            self.revoked
                .insert(id.to_owned(), chrono::Utc::now().to_rfc3339());
            self.update_metadata();
        }
        removed
    }

    /// Updates a memory point.
    pub fn update_memory(&mut self, memory: AIMemory) -> bool {
        if let Some(pos) = self.memories.iter().position(|m| m.id == memory.id) {
            let mut updated = memory;
            updated
                .created_at
                .clone_from(&self.memories[pos].created_at);
            updated.updated_at = chrono::Utc::now().to_rfc3339();
            self.memories[pos] = updated;
            self.update_metadata();
            true
        } else {
            false
        }
    }

    /// Returns enabled memory points.
    pub fn get_enabled_memories(&self) -> Vec<&AIMemory> {
        self.memories
            .iter()
            .filter(|m| m.enabled && m.is_valid_now())
            .collect()
    }

    /// Updates metadata.
    fn update_metadata(&mut self) {
        self.metadata
            .insert("updated_at".to_string(), chrono::Utc::now().to_rfc3339());
        self.metadata
            .insert("count".to_string(), self.memories.len().to_string());
    }
}
