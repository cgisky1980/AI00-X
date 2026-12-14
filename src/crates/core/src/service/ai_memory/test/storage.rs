use super::*;
use crate::service::ai_memory::{MemoryKind, MemoryScope};

fn path() -> PathBuf {
    std::env::temp_dir().join(format!("ai00-memory-{}.json", uuid::Uuid::new_v4()))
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
    let mut storage = MemoryStorage::new();
    storage.add_memory(expired);
    assert!(storage.get_enabled_memories().is_empty());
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
        .edit_memory(&private.id, |m| m.title = "edited".into())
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
    let raw = fs::read_to_string(&file).await.unwrap();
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
        .edit_memory(&old.id, |m| m.content = "new-name".into())
        .await
        .unwrap();
    let current = manager.get_all_memories().await.unwrap().remove(0);
    assert_ne!(current.supersedes.as_ref(), Some(&current.id));
    let snapshot = manager.load_storage().await.unwrap();
    let archived = &snapshot.revisions[&old.id][0];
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
    let raw = fs::read_to_string(&file).await.unwrap();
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
    assert!(!b.update_memory(first.clone()).await.unwrap());
    assert!(b.add_memory(first.clone()).await.is_err());
    let raw = fs::read_to_string(&file).await.unwrap();
    assert!(!raw.contains("private-value"));
    let mut snapshot: MemoryStorage = serde_json::from_str(&raw).unwrap();
    assert!(snapshot.revoked.contains_key(&first.id));
    snapshot.memories.push(first);
    fs::write(&file, serde_json::to_vec(&snapshot).unwrap())
        .await
        .unwrap();
    let reopened = AIMemoryManager::open(file.clone()).await.unwrap();
    assert_eq!(reopened.get_all_memories().await.unwrap().len(), 1);
    assert!(reopened.get_memories_for_prompt().await.unwrap().is_none());
    fs::remove_file(file).await.unwrap();
}

#[tokio::test]
async fn legacy_edit_preserves_creation_time() {
    let file = path();
    let mut original = card("old");
    original.created_at = "2024-01-01T00:00:00Z".into();
    let legacy = serde_json::json!({"memories":[original],"metadata":{}});
    fs::write(&file, legacy.to_string()).await.unwrap();
    let a = AIMemoryManager::open(file.clone()).await.unwrap();
    let mut edit = card("new");
    edit.id = original.id;
    assert!(a.update_memory(edit).await.unwrap());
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
