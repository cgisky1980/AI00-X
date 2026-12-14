use super::*;
use ai00_x_core::service::ai_memory::MemoryType;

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
        entries.push((card, vector));
    }
    let run = |rows: &[Entry]| {
        let versions = rows
            .iter()
            .map(|(m, _)| (m.id.clone(), m.updated_at.clone()))
            .collect();
        let index = Index::build(rows, versions).unwrap();
        let hits = index.search(&rows[0].1, "灵动岛的构建工具", rows).unwrap();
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
