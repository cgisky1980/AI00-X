use super::*;
use ai00_x_core::service::ai_memory::MemoryType;

#[tokio::test]
#[ignore = "requires b12977 CPU and EG2 GGUF in target/release"]
async fn local_memory_roundtrip() {
    use ai00_x_core::infrastructure::PathManager;
    use std::time::{Duration, Instant};
    let dir = tempfile::tempdir().unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../target/release");
    // Only the child can open the test store. Never inherit the user's data root.
    if std::env::var_os("AI00X_MEMORY_TEST_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["local_memory_roundtrip", "--ignored", "--nocapture"])
            .env("AI00X_MEMORY_TEST_CHILD", dir.path())
            .env("AI00X_DATA_DIR", dir.path())
            .env("AI00X_MODELS_DIR", root.join("models"))
            .env("AI00X_RUNTIME_DIR", root.join("runtime"))
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let paths = std::sync::Arc::new(PathManager::new().unwrap());
    let expected = PathBuf::from(std::env::var_os("AI00X_MEMORY_TEST_CHILD").unwrap()).join("data");
    assert_eq!(paths.user_data_dir(), expected);
    let open = || AIMemoryManager::new(paths.clone());
    let db = open().await.unwrap();
    let mut allowed = HashMap::new();
    for (i, s) in [
        "记住，灵动岛使用Tauri",
        "Tauri依赖Rust",
        "Rust使用Cargo",
        "出差通常坐高铁",
    ]
    .into_iter()
    .enumerate()
    {
        let mut card = AIMemory::new("test".into(), s.into(), MemoryType::UserHabit, 3);
        card.tags.push("island".into());
        card.id = i.to_string();
        allowed.insert(card.id.clone(), card.updated_at.clone());
        db.add_memory(card).await.unwrap();
    }
    let q = "灵动岛的构建工具";
    let start = Instant::now();
    let hits = search(open().await.unwrap(), q.into(), allowed.clone())
        .await
        .unwrap();
    println!("first query {:?}", start.elapsed());
    assert!(hits.iter().any(|h| h.0 == "2" && h.3 == 3));
    drop(
        tokio::time::timeout(Duration::from_secs(30), QUERY.lock())
            .await
            .unwrap(),
    );
    assert_eq!(
        db.text_vectors(SPACE)
            .await
            .unwrap()
            .iter()
            .filter(|(_, v)| v.is_some())
            .count(),
        4
    );
    println!("backfill finished {:?}", start.elapsed());
    for _ in 0..2 {
        let start = Instant::now();
        let hits = search(
            open().await.unwrap(),
            "商务旅行选哪种交通工具".into(),
            allowed.clone(),
        )
        .await
        .unwrap();
        println!(
            "semantic {:?}, hits {:?}",
            start.elapsed(),
            hits.iter().map(|h| (&h.0, h.2)).collect::<Vec<_>>()
        );
        assert!(hits.iter().any(|h| h.0 == "3" && h.2 > 0.75));
        drop(QUERY.lock().await);
    }
    db.delete_memory("1").await.unwrap();
    invalidate();
    let hits = search(open().await.unwrap(), q.into(), allowed)
        .await
        .unwrap();
    assert!(!hits.iter().any(|h| h.0 == "1" || h.0 == "2" && h.3 > 0));
    drop(QUERY.lock().await);
    invalidate();
    crate::api::island_images::shutdown_encoder();
}

#[test]
fn authorized_graph_requires_every_intermediate_card() {
    let mut entries = Vec::new();
    for (i, content) in [
        "记住，灵动岛使用Tauri",
        "Tauri依赖Rust",
        "Rust使用Cargo",
        "Cargo使用工具箱",
    ]
    .iter()
    .enumerate()
    {
        let mut card = AIMemory::new("test".into(), content.to_string(), MemoryType::UserHabit, 3);
        card.tags.push("island".into());
        card.id = i.to_string();
        let mut vector = vec![0.; 768];
        vector[i] = 1.;
        entries.push((card, Some(vector)));
    }
    let run = |rows: &[Entry]| {
        let versions = rows
            .iter()
            .map(|(m, v)| (m.id.clone(), m.updated_at.clone(), v.is_some()))
            .collect();
        let links = Graph::new(rows, "灵动岛的构建工具");
        let index = Index::build(rows, &links, versions).unwrap();
        let hits = index
            .search(rows[0].1.as_ref().unwrap(), &links, rows)
            .unwrap();
        for mut hit in links.lookup(rows, None).unwrap() {
            let hot = hits.iter().find(|h| h.0 == hit.0).unwrap();
            hit.2 = hot.2;
            assert_eq!(&hit, hot);
        }
        assert!(hits.iter().any(|h| h.0 == "0" && h.2 > 0.99));
        let mut graph: Vec<_> = hits
            .into_iter()
            .filter(|h| h.3 > 0)
            .map(|h| (h.3, h.0))
            .collect();
        graph.sort();
        graph
    };
    assert_eq!(
        run(&entries),
        vec![(1, "0".into()), (2, "1".into()), (3, "2".into())]
    );
    entries.remove(1);
    assert_eq!(run(&entries), vec![(1, "0".into())]);
    assert!(relation("灵动岛不使用Tauri").is_none());
}

#[tokio::test]
async fn cold_and_offline_graph_preserve_parents() {
    let rows: Vec<Entry> = [
        "北极星 又叫 Polaris",
        "北极星 使用 Tauri",
        "Tauri 依赖 Rust",
        "Rust 使用 Cargo",
    ]
    .into_iter()
    .enumerate()
    .map(|(i, s)| {
        let mut card = AIMemory::new("test".into(), s.into(), MemoryType::UserHabit, 3);
        card.tags.push("island".into());
        card.id = i.to_string();
        (card, None)
    })
    .collect();
    assert!(Graph::new(&rows, "RustDesk").roots.is_empty());
    assert!(relation("北极星计划使用Tauri").is_none());
    let graph = Graph::new(&rows, "Polaris的框架");
    let generation = GENERATION.load(Ordering::SeqCst);
    let (tx, rx) = tokio::sync::oneshot::channel();
    let start = std::time::Instant::now();
    let cold = resolve(&rows, &graph, generation, rx).await.unwrap();
    println!("cold graph {:?}", start.elapsed());
    drop(tx);
    let (tx, rx) = tokio::sync::oneshot::channel();
    drop(tx);
    assert_eq!(cold, resolve(&rows, &graph, generation, rx).await.unwrap());
    assert_eq!(cold.len(), 3);
    assert_eq!(cold[1].4.as_deref(), Some("0"));
    assert_eq!(cold[2].4.as_deref(), Some("1"));
    let (_, rx) = tokio::sync::oneshot::channel();
    assert!(resolve(&rows, &graph, generation.wrapping_sub(1), rx)
        .await
        .is_err());
}
