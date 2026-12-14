//! AI memory point manager

use super::types::{AIMemory, MemoryType};
use crate::infrastructure::filesystem::acquire_file_write_lock;
use crate::infrastructure::PathManager;
use crate::util::errors::{Ai00XError, Ai00XResult};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use std::{path::PathBuf, sync::Arc};
use tokio::fs;

#[derive(Clone)]
pub struct AIMemoryManager {
    storage_path: PathBuf,
}

#[cfg(test)]
#[path = "test/storage.rs"]
mod tests;

fn sql(error: rusqlite::Error) -> Ai00XError {
    Ai00XError::io(format!(
        "Memory database operation failed ({:?})",
        error.sqlite_error_code()
    ))
}

fn encode(m: &AIMemory) -> Ai00XResult<String> {
    serde_json::to_string(m).map_err(|_| Ai00XError::serialization("Invalid memory"))
}

fn decode(body: String) -> Ai00XResult<AIMemory> {
    serde_json::from_str(&body).map_err(|_| Ai00XError::Deserialization("Invalid memory".into()))
}

impl AIMemoryManager {
    pub async fn new(paths: Arc<PathManager>) -> Ai00XResult<Self> {
        Self::open(paths.user_data_dir().join("ai_memories.sqlite3")).await
    }

    pub async fn new_project(paths: Arc<PathManager>, workspace: &str) -> Ai00XResult<Self> {
        Self::open(
            paths
                .project_ai_memories_file(workspace.as_ref())
                .with_extension("sqlite3"),
        )
        .await
    }

    async fn open(storage_path: PathBuf) -> Ai00XResult<Self> {
        if let Some(parent) = storage_path.parent() {
            fs::create_dir_all(parent)
                .await
                .map_err(|_| Ai00XError::io("Memory directory unavailable"))?;
        }
        Ok(Self { storage_path })
    }

    async fn run<T: Send + 'static>(
        &self,
        write: bool,
        f: impl FnOnce(&Connection) -> Ai00XResult<T> + Send + 'static,
    ) -> Ai00XResult<T> {
        let path = self.storage_path.clone();
        // Concurrent first opens can race when SQLite switches a new file to WAL.
        let lock = acquire_file_write_lock(&path).await;
        let _guard = lock.lock().await;
        tokio::task::spawn_blocking(move || {
            let mut db = Connection::open(path).map_err(sql)?;
            db.busy_timeout(std::time::Duration::from_secs(5))
                .map_err(sql)?;
            db.execute_batch(include_str!("schema.sql")).map_err(sql)?;
            let tx = db
                .transaction_with_behavior(if write {
                    TransactionBehavior::Immediate
                } else {
                    TransactionBehavior::Deferred
                })
                .map_err(sql)?;
            let result = f(&tx)?;
            tx.commit().map_err(sql)?;
            Ok(result)
        })
        .await
        .map_err(|_| Ai00XError::io("Memory worker unavailable"))?
    }

    pub async fn add_memory(&self, memory: AIMemory) -> Ai00XResult<AIMemory> {
        self.run(true, move |db| {
            db.execute(
                "INSERT INTO cards(id,body) VALUES(?1,?2)",
                params![memory.id, encode(&memory)?],
            )
            .map_err(sql)?;
            Ok(memory)
        })
        .await
    }

    pub async fn forget_island_receipts(&self, topic: &str) -> Ai00XResult<usize> {
        if topic.trim().is_empty() {
            return Err(Ai00XError::validation("Missing topic"));
        }
        let topic = topic.to_owned();
        self.run(true, move |db| {
            db.execute("INSERT OR IGNORE INTO deleted_topics VALUES(?1)", [&topic])
                .map_err(sql)?;
            db.execute(
                "DELETE FROM cards WHERE scope='episode' AND kind='experience'
                AND json_extract(body,'$.source')='tool_observation'
                AND EXISTS(SELECT 1 FROM json_each(body,'$.tags') WHERE value='island-receipt')
                AND id IN (SELECT card FROM evidence WHERE ref=?1)",
                [format!("topic:{topic}")],
            )
            .map_err(sql)
        })
        .await
    }

    pub async fn forget_island_preferences(
        &self,
        plan: std::collections::HashMap<String, String>,
    ) -> Ai00XResult<usize> {
        self.run(true, move |db| {
            let current = Self::all(db)?
                .into_iter()
                .filter(AIMemory::is_island_preference)
                .map(|m| (m.id, m.updated_at))
                .collect::<std::collections::HashMap<_, _>>();
            if current != plan {
                return Err(Ai00XError::validation("Preference snapshot changed"));
            }
            let mut stmt = db.prepare("DELETE FROM cards WHERE id=?1").map_err(sql)?;
            for id in plan.keys() {
                stmt.execute([id]).map_err(sql)?;
            }
            Ok(plan.len())
        })
        .await
    }

    pub async fn delete_memory(&self, id: &str) -> Ai00XResult<bool> {
        let id = id.to_owned();
        self.run(true, move |db| {
            Ok(db
                .execute("DELETE FROM cards WHERE id=?1", [id])
                .map_err(sql)?
                == 1)
        })
        .await
    }

    pub async fn edit_memory_at(
        &self,
        id: &str,
        expected: Option<&str>,
        edit: impl FnOnce(&mut AIMemory) + Send + 'static,
    ) -> Ai00XResult<bool> {
        let id = id.to_owned();
        let expected = expected.map(str::to_owned);
        self.run(true, move |db| {
            let Some(body) = db
                .query_row("SELECT body FROM cards WHERE id=?1", [&id], |row| {
                    row.get::<_, String>(0)
                })
                .optional()
                .map_err(sql)?
            else {
                return Ok(false);
            };
            let mut old = decode(body)?;
            if expected.is_some_and(|v| v != old.updated_at) {
                return Err(Ai00XError::validation("Memory version changed"));
            }
            let mut next = old.clone();
            edit(&mut next);
            next.id.clone_from(&id);
            next.created_at.clone_from(&old.created_at);
            let now = chrono::Utc::now();
            next.updated_at = chrono::DateTime::parse_from_rfc3339(&old.updated_at)
                .ok()
                .and_then(|t| t.checked_add_signed(chrono::Duration::nanoseconds(1)))
                .map_or(now, |t| now.max(t.to_utc()))
                .to_rfc3339();
            if old.content != next.content && old.is_island_preference() {
                old.id = uuid::Uuid::new_v4().to_string();
                old.enabled = false;
                old.valid_until = Some(next.updated_at.clone());
                next.supersedes = Some(old.id.clone());
                db.execute("INSERT INTO revoked VALUES(?1)", [&old.id])
                    .map_err(sql)?;
                db.execute(
                    "INSERT INTO revisions VALUES(?1,?2,?3)",
                    params![old.id, id, encode(&old)?],
                )
                .map_err(sql)?;
            }
            db.execute(
                "UPDATE cards SET body=?1 WHERE id=?2",
                params![encode(&next)?, id],
            )
            .map_err(sql)?;
            Ok(true)
        })
        .await
    }

    fn all(db: &Connection) -> Ai00XResult<Vec<AIMemory>> {
        let mut stmt = db
            .prepare("SELECT body FROM cards ORDER BY rowid")
            .map_err(sql)?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0)).map_err(sql)?;
        rows.map(|row| decode(row.map_err(sql)?)).collect()
    }

    pub async fn get_all_memories(&self) -> Ai00XResult<Vec<AIMemory>> {
        self.run(false, Self::all).await
    }

    /// Empty output records an abstention so a rejected proposal isn't retried every turn.
    pub async fn store_relation(
        &self,
        card: &AIMemory,
        extractor: &'static str,
        triple: String,
    ) -> Ai00XResult<bool> {
        if !card.is_island_preference() || !card.enabled || !card.is_valid_now() {
            return Ok(false);
        }
        let id = card.id.clone();
        let version = card.updated_at.clone();
        self.run(true, move |db| {
            Ok(db
                .execute(
                    "INSERT OR REPLACE INTO memory_relations
                SELECT id,version,?3,?4 FROM cards WHERE id=?1 AND version=?2
                AND scope='user' AND kind='fact' AND json_extract(body,'$.enabled')=1",
                    params![id, version, extractor, triple],
                )
                .map_err(sql)?
                == 1)
        })
        .await
    }

    pub async fn relations(
        &self,
        extractor: &'static str,
    ) -> Ai00XResult<std::collections::HashMap<(String, String), String>> {
        self.run(false, move |db| {
            let mut stmt = db
                .prepare("SELECT card,version,triple FROM memory_relations WHERE extractor=?1")
                .map_err(sql)?;
            let rows = stmt
                .query_map([extractor], |r| Ok(((r.get(0)?, r.get(1)?), r.get(2)?)))
                .map_err(sql)?;
            rows.collect::<rusqlite::Result<_>>().map_err(sql)
        })
        .await
    }

    pub async fn text_vectors(
        &self,
        space: &'static str,
    ) -> Ai00XResult<Vec<(AIMemory, Option<Vec<f32>>)>> {
        self.run(false, move |db| {
            let mut stmt=db.prepare("SELECT c.body,v.vector FROM cards c LEFT JOIN vectors v ON v.card=c.id AND v.space=?1
                WHERE c.scope='user' AND c.kind='fact' AND json_extract(c.body,'$.enabled')=1 ORDER BY c.version").map_err(sql)?;
            let rows=stmt.query_map([space], |r|Ok((r.get::<_,String>(0)?,r.get::<_,Option<Vec<u8>>>(1)?))).map_err(sql)?;
            rows.map(|row| {
                let (body,blob)=row.map_err(sql)?;
                let vector=blob.map(|b|b.chunks_exact(4).map(|v|f32::from_le_bytes([v[0],v[1],v[2],v[3]])).collect());
                Ok((decode(body)?,vector))
            }).collect()
        }).await
    }

    pub async fn store_vector(
        &self,
        card: &AIMemory,
        space: &'static str,
        vector: &[f32],
    ) -> Ai00XResult<bool> {
        if vector.len() != 768 || vector.iter().any(|v| !v.is_finite()) {
            return Err(Ai00XError::validation("Invalid vector"));
        }
        let blob: Vec<u8> = vector.iter().flat_map(|v| v.to_le_bytes()).collect();
        let id = card.id.clone();
        let version = card.updated_at.clone();
        self.run(true,move |db| {
            Ok(db.execute("INSERT OR REPLACE INTO vectors SELECT id,?1,?2 FROM cards
              WHERE id=?3 AND version=?4 AND scope='user' AND kind='fact' AND json_extract(body,'$.enabled')=1",
              params![space,blob,id,version]).map_err(sql)?==1)
        }).await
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
        let id = id.to_owned();
        self.run(true, move |db| {
            let Some(body) = db
                .query_row("SELECT body FROM cards WHERE id=?1", [&id], |r| {
                    r.get::<_, String>(0)
                })
                .optional()
                .map_err(sql)?
            else {
                return Ok(false);
            };
            let mut m = decode(body)?;
            m.enabled = !m.enabled;
            m.updated_at = chrono::Utc::now().to_rfc3339();
            db.execute(
                "UPDATE cards SET body=?1 WHERE id=?2",
                params![encode(&m)?, id],
            )
            .map_err(sql)?;
            Ok(m.enabled)
        })
        .await
    }
}
