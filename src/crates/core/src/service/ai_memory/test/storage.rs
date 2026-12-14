use super::*;
use crate::service::ai_memory::{MemoryKind, MemoryScope};

fn path() -> PathBuf {
    std::env::temp_dir().join(format!("ai00-memory-{}.sqlite3", uuid::Uuid::new_v4()))
}

fn card(text: &str) -> AIMemory {
    AIMemory::new("test".into(), text.into(), MemoryType::UserHabit, 3)
}

#[test]
fn legacy_defaults_and_expired_memories_are_safe() {
    let legacy: AIMemory = serde_json::from_value(serde_json::json!({
        "id": "legacy", "title": "t", "content": "c", "type": "user_habit",
        "tags": [], "source": "legacy", "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2024-01-01T00:00:00Z", "importance": 3, "enabled": true
    }))
    .unwrap();
    assert_eq!(legacy.kind, MemoryKind::Fact);
    assert_eq!(legacy.scope, MemoryScope::User);
    assert!(legacy.is_valid_now());

    let mut expired = card("expired");
    expired.valid_until = Some("2020-01-01T00:00:00Z".into());
    assert!(!expired.is_valid_now());
}

#[tokio::test]
async fn derived_relations_follow_the_source_version() {
    let file = path();
    let db = AIMemoryManager::open(file.clone()).await.unwrap();
    let mut m = card("白鹭由小何负责");
    m.tags.push("island".into());
    db.add_memory(m.clone()).await.unwrap();
    let triple = "白鹭|负责人|小何";
    assert!(db.store_relation(&m, "r1", triple.into()).await.unwrap());
    assert!(db.relations("r2").await.unwrap().is_empty());
    assert_eq!(db.relations("r1").await.unwrap().len(), 1);
    db.edit_memory_at(&m.id, None, |m| m.content = "白鹭由小王负责".into())
        .await
        .unwrap();
    assert!(db.relations("r1").await.unwrap().is_empty());
    assert!(!db.store_relation(&m, "r1", triple.into()).await.unwrap());
    let next = db.get_all_memories().await.unwrap().remove(0);
    assert!(db.store_relation(&next, "r1", String::new()).await.unwrap());
    db.delete_memory(&m.id).await.unwrap();
    assert!(db.relations("r1").await.unwrap().is_empty());
    assert!(!db.store_relation(&next, "r1", String::new()).await.unwrap());
    fs::remove_file(file).await.unwrap();
}

#[tokio::test]
async fn vector_space_update_and_delete_are_atomic() {
    let file = path();
    let a = AIMemoryManager::open(file.clone()).await.unwrap();
    let card = a.add_memory(card("before")).await.unwrap();
    let v = vec![0.1; 768];
    assert!(a.store_vector(&card, "eg", &v).await.unwrap());
    assert!(a.text_vectors("other").await.unwrap()[0].1.is_none());
    assert_eq!(a.text_vectors("eg").await.unwrap()[0].1.as_ref(), Some(&v));
    a.edit_memory_at(&card.id, None, |m| m.content = "after".into())
        .await
        .unwrap();
    assert!(!a.store_vector(&card, "eg", &v).await.unwrap());
    let (new, empty) = a.text_vectors("eg").await.unwrap().remove(0);
    assert!(empty.is_none());
    assert!(a.store_vector(&new, "eg", &v).await.unwrap());
    a.delete_memory(&card.id).await.unwrap();
    assert!(!a.store_vector(&new, "eg", &v).await.unwrap());
    assert!(a.text_vectors("eg").await.unwrap().is_empty());
    fs::remove_file(file).await.unwrap();
}

#[tokio::test]
async fn edits_do_not_publish_private_or_invalid_records() {
    let file = path();
    let manager = AIMemoryManager::open(file.clone()).await.unwrap();
    let mut private = card("private");
    private.scope = MemoryScope::Session;
    private.evidence.push("message".into());
    private.confidence = 0.5;
    manager.add_memory(private.clone()).await.unwrap();
    manager
        .edit_memory_at(&private.id, None, |m| m.title = "edited".into())
        .await
        .unwrap();
    let saved = manager.get_all_memories().await.unwrap().remove(0);
    assert_eq!(saved.scope, private.scope);
    assert_eq!(saved.evidence, private.evidence);
    assert_eq!(saved.confidence, private.confidence);
    for until in ["bad", "2020-01-01T00:00:00Z"] {
        let mut invalid = card("invalid");
        invalid.valid_until = Some(until.into());
        manager.add_memory(invalid).await.unwrap();
    }
    assert!(manager.get_memories_for_prompt().await.unwrap().is_none());
    fs::remove_file(file).await.unwrap();
}

#[tokio::test]
async fn deleting_topic_revokes_receipts_and_rejects_late_writes() {
    let file = path();
    let manager = AIMemoryManager::open(file.clone()).await.unwrap();
    let receipt = |topic: &str| {
        let mut m = card("verified");
        m.kind = MemoryKind::Experience;
        m.scope = MemoryScope::Episode;
        m.tags.push("island-receipt".into());
        m.source = "tool_observation".into();
        m.evidence = vec![format!("topic:{topic}"), format!("message:{topic}-event")];
        m
    };
    manager.add_memory(receipt("one")).await.unwrap();
    manager.add_memory(receipt("other")).await.unwrap();
    manager.add_memory(card("preference")).await.unwrap();
    assert_eq!(manager.forget_island_receipts("one").await.unwrap(), 1);
    let reopened = AIMemoryManager::open(file.clone()).await.unwrap();
    assert!(reopened.add_memory(receipt("one")).await.is_err());
    assert_eq!(reopened.forget_island_receipts("one").await.unwrap(), 0);
    let raw = String::from_utf8_lossy(&fs::read(&file).await.unwrap()).into_owned();
    assert!(!raw.contains("one-event"));
    assert!(raw.contains("other-event") && raw.contains("preference"));
    fs::remove_file(file).await.unwrap();
}

#[tokio::test]
async fn corrections_keep_inactive_versions_until_atomic_forget() {
    let file = path();
    let manager = AIMemoryManager::open(file.clone()).await.unwrap();
    let mut old = card("old-name");
    old.tags.push("island".into());
    manager.add_memory(old.clone()).await.unwrap();
    manager.add_memory(card("unrelated")).await.unwrap();
    let stale = std::collections::HashMap::from([(old.id.clone(), "obsolete".to_string())]);
    manager
        .edit_memory_at(&old.id, None, |m| m.content = "new-name".into())
        .await
        .unwrap();
    let current = manager.get_all_memories().await.unwrap().remove(0);
    assert_ne!(current.supersedes.as_ref(), Some(&current.id));
    let archived = manager
        .run(false, |db| {
            decode(
                db.query_row("SELECT body FROM revisions", [], |r| r.get(0))
                    .map_err(sql)?,
            )
        })
        .await
        .unwrap();
    assert_eq!(current.supersedes.as_ref(), Some(&archived.id));
    assert!(!archived.enabled);
    assert!(manager.add_memory(archived.clone()).await.is_err());
    assert!(manager
        .edit_memory_at(&old.id, Some(&old.updated_at), |m| m.content.clear())
        .await
        .is_err());
    assert!(!manager
        .get_memories_for_prompt()
        .await
        .unwrap()
        .unwrap()
        .contains("old-name"));
    assert!(manager.forget_island_preferences(stale).await.is_err());
    assert_eq!(manager.get_all_memories().await.unwrap().len(), 2);
    let plan = std::collections::HashMap::from([(old.id.clone(), current.updated_at)]);
    assert_eq!(manager.forget_island_preferences(plan).await.unwrap(), 1);
    let raw = String::from_utf8_lossy(&fs::read(&file).await.unwrap()).into_owned();
    assert!(raw.contains("unrelated") && !raw.contains("old-name") && !raw.contains("new-name"));
    assert!(manager.add_memory(old).await.is_err());
    fs::remove_file(file).await.unwrap();
}

#[tokio::test]
async fn independent_writers_and_stale_replay() {
    let file = path();
    let a = AIMemoryManager::open(file.clone()).await.unwrap();
    let b = AIMemoryManager::open(file.clone()).await.unwrap();
    let (first, second) = tokio::join!(
        a.add_memory(card("private-value")),
        b.add_memory(card("keep"))
    );
    let first = first.unwrap();
    let second = second.unwrap();
    assert_eq!(a.get_all_memories().await.unwrap().len(), 2);
    let (delete, toggle) = tokio::join!(a.delete_memory(&first.id), b.toggle_memory(&second.id));
    assert!(delete.unwrap());
    assert!(!toggle.unwrap());
    assert!(!b
        .edit_memory_at(&first.id, None, |m| m.content.clear())
        .await
        .unwrap());
    assert!(b.add_memory(first.clone()).await.is_err());
    let raw = String::from_utf8_lossy(&fs::read(&file).await.unwrap()).into_owned();
    assert!(!raw.contains("private-value"));
    let reopened = AIMemoryManager::open(file.clone()).await.unwrap();
    assert_eq!(reopened.get_all_memories().await.unwrap().len(), 1);
    assert!(reopened.get_memories_for_prompt().await.unwrap().is_none());
    fs::remove_file(file).await.unwrap();
}

#[tokio::test]
async fn edit_preserves_creation_time() {
    let file = path();
    let mut original = card("old");
    original.created_at = "2024-01-01T00:00:00Z".into();
    let a = AIMemoryManager::open(file.clone()).await.unwrap();
    a.add_memory(original.clone()).await.unwrap();
    assert!(a
        .edit_memory_at(&original.id, None, |m| m.content = "new".into())
        .await
        .unwrap());
    let saved = a.get_all_memories().await.unwrap().remove(0);
    assert_eq!(saved.created_at, original.created_at);
    assert_eq!(saved.content, "new");
    fs::remove_file(file).await.unwrap();
}

#[tokio::test]
async fn unreadable_snapshot_is_never_overwritten() {
    let file = path();
    fs::write(&file, "{").await.unwrap();
    let a = AIMemoryManager::open(file.clone()).await.unwrap();
    assert!(a.add_memory(card("new")).await.is_err());
    assert_eq!(fs::read_to_string(&file).await.unwrap(), "{");
    fs::remove_file(file).await.unwrap();
}
