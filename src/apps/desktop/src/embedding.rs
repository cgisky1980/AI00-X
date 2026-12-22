//! Local EmbeddingGemma 2 text retrieval. The model process is shared with the
//! media adapter, but text-only requests do not load a projection.
use crate::api::island_images::encode_text;
use ai00_x_core::service::ai_memory::AIMemoryManager;
use std::path::PathBuf;

pub fn get_embedding_dir() -> PathBuf {
    crate::runtime::get_models_dir().join("embedding")
}

const SPACE: &str = "eg2:031f0d4b:q4_k_xl:ai00-engine:mean:768:search:v1";
static QUERY: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

use ai00_x_core::service::ai_memory::AIMemory;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use triviumdb::{Database, SearchConfig};

#[path = "memory_relations.rs"]
pub(crate) mod relations;

type Entry = (AIMemory, Option<Vec<f32>>);
pub type Hit = (String, String, f32, u8, Option<String>);
static GENERATION: AtomicU64 = AtomicU64::new(0);
static INDEX: Mutex<Option<Index>> = Mutex::new(None);
const ERROR: &str = "Memory retrieval index unavailable";

pub fn invalidate() {
    GENERATION.fetch_add(1, Ordering::SeqCst);
    relations::wake();
    if let Ok(mut index) = INDEX.lock() {
        index.take();
    }
}

static RELATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:请)?(?:记住[，,：: ]*)?([\p{L}\d_.+-]{2,32}?)\s*(?:的\s*)?(又叫|别名是|简称|负责人是|负责|使用|采用|依赖|包含|属于|基于|包管理器是|构建命令是|框架是)\s*([\p{L}\d_.+-]{2,32})[。！!]?$").unwrap()
});

fn relation(text: &str) -> Option<(String, String, bool)> {
    if [
        "不",
        "没",
        "以前",
        "之前",
        "如果",
        "暂时",
        "可能",
        "据说",
        "改用",
        "曾经",
        "除非",
        "计划",
        "打算",
        "假如",
        "仅当",
        "是否",
        "也许",
        "考虑",
        "临时",
        "这次",
        "本次",
        "建议",
        "希望",
        "听说",
        "有人说",
        "下周",
        "将使用",
        "请让",
        "原来",
        "吗",
        "是谁",
        "负责的是",
    ]
    .iter()
    .any(|w| text.contains(w))
    {
        return None;
    }
    let c = RELATION.captures(text.trim())?;
    Some((
        c[1].to_lowercase(),
        c[3].to_lowercase(),
        matches!(&c[2], "又叫" | "别名是" | "简称"),
    ))
}

fn mentions(input: &str, name: &str) -> bool {
    let part = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '+');
    input.match_indices(name).any(|(i, _)| {
        !(name.starts_with(part) && input[..i].ends_with(part)
            || name.ends_with(part) && input[i + name.len()..].starts_with(part))
    })
}

// Same authorized adjacency for cold lookup and Trivium links. No synthetic vectors.
struct Graph {
    roots: Vec<usize>,
    edges: HashMap<usize, Vec<usize>>,
    enriched: Vec<(usize, String)>,
}

impl Graph {
    #[cfg(test)]
    fn new(rows: &[Entry], text: &str) -> Self {
        Self::from_cards(rows, text, &relations::Relations::new())
    }

    fn from_cards(rows: &[Entry], text: &str, known: &relations::Relations) -> Self {
        let mut enriched = Vec::new();
        let input = text.to_lowercase();
        let mut subjects: HashMap<String, Vec<usize>> = HashMap::new();
        let mut objects = Vec::new();
        let mut roots = Vec::new();
        for (i, (card, _)) in rows.iter().enumerate() {
            if !card.is_island_preference() {
                continue;
            }
            let model = || {
                if known.is_empty() {
                    return None;
                }
                let raw = known.get(&(card.id.clone(), card.updated_at.clone()))?;
                let parsed = relations::grounded(card, raw)?;
                enriched.push((i, raw.clone()));
                Some(parsed)
            };
            let Some((subject, object, alias)) = relation(&card.content).or_else(model) else {
                continue;
            };
            if mentions(&input, &subject) || alias && mentions(&input, &object) {
                roots.push(i);
            }
            if alias {
                subjects.entry(object.clone()).or_default().push(i);
                objects.push((i, subject.clone()));
            }
            subjects.entry(subject).or_default().push(i);
            objects.push((i, object));
        }
        roots.truncate(8);
        let mut edges = HashMap::<usize, Vec<usize>>::new();
        for (i, object) in objects {
            if let Some(targets) = subjects.get(&object) {
                let out = edges.entry(i).or_default();
                for &j in targets {
                    if out.len() == 16 {
                        break;
                    }
                    if i != j && !out.contains(&j) {
                        out.push(j);
                    }
                }
            }
        }
        Self {
            roots,
            edges,
            enriched,
        }
    }

    fn lookup(&self, rows: &[Entry], index: Option<&Index>) -> Result<Vec<Hit>, String> {
        let mut result = Vec::new();
        let mut frontier = self.roots.clone();
        let mut visited: HashSet<_> = frontier.iter().copied().collect();
        let hit = |i: usize, d, parent| {
            (
                rows[i].0.id.clone(),
                rows[i].0.updated_at.clone(),
                0.,
                d,
                parent,
            )
        };
        for &i in &frontier {
            result.push(hit(i, 1, None));
        }
        for depth in 2..=3 {
            let mut next = Vec::new();
            for i in frontier {
                let Some(edges) = self.edges.get(&i) else {
                    continue;
                };
                let allowed = match index {
                    Some(idx) if rows[i].1.is_some() => {
                        Some(idx.db.neighbors(idx.ids[i], 1).map_err(|_| ERROR)?)
                    }
                    _ => None,
                };
                for &j in edges {
                    if let (Some(idx), Some(ids)) = (index, &allowed) {
                        if rows[j].1.is_some() && !ids.contains(&idx.ids[j]) {
                            continue;
                        }
                    }
                    if visited.insert(j) {
                        result.push(hit(j, depth, Some(rows[i].0.id.clone())));
                        next.push(j);
                        if next.len() == 16 {
                            break;
                        }
                    }
                }
                if next.len() == 16 {
                    break;
                }
            }
            frontier = next;
        }
        Ok(result)
    }
}

// Drop the database before its private temporary directory.
struct Index {
    db: Database<f32>,
    _dir: tempfile::TempDir,
    versions: Vec<(String, String, bool)>,
    enriched: Vec<(usize, String)>,
    nodes: HashMap<u64, usize>,
    ids: Vec<u64>,
}

impl Index {
    fn build(
        rows: &[Entry],
        graph: &Graph,
        versions: Vec<(String, String, bool)>,
    ) -> Result<Self, String> {
        let dir = tempfile::Builder::new()
            .prefix("ai00-memory-")
            .tempdir()
            .map_err(|_| ERROR)?;
        let path = dir.path().join("derived.tdb");
        let mut db = Database::<f32>::open(path.to_str().ok_or(ERROR)?, 768).map_err(|_| ERROR)?;
        let mut nodes = HashMap::new();
        let mut ids = vec![0; rows.len()];
        for (chunk, batch) in rows.chunks(512).enumerate() {
            let mut tx = triviumdb::database::TxBuilder::new();
            let mut positions = Vec::new();
            for (offset, (_, v)) in batch.iter().enumerate() {
                if let Some(v) = v {
                    tx.insert(v, serde_json::Value::Null);
                    positions.push(chunk * 512 + offset);
                }
            }
            if positions.is_empty() {
                continue;
            }
            let assigned = db.commit_tx(tx).map_err(|_| ERROR)?;
            if assigned.len() != positions.len() {
                return Err(ERROR.into());
            }
            for (id, i) in assigned.into_iter().zip(positions) {
                ids[i] = id;
                nodes.insert(id, i);
            }
        }
        let mut links = triviumdb::database::TxBuilder::new();
        let mut linked = false;
        for (&i, edges) in &graph.edges {
            for &j in edges {
                if rows[i].1.is_some() && rows[j].1.is_some() {
                    links.link(ids[i], ids[j], "evidence", 1.);
                    linked = true;
                }
            }
        }
        if linked {
            db.commit_tx(links).map_err(|_| ERROR)?;
        }
        Ok(Self {
            db,
            _dir: dir,
            versions,
            enriched: graph.enriched.clone(),
            nodes,
            ids,
        })
    }

    fn search(&self, q: &[f32], graph: &Graph, rows: &[Entry]) -> Result<Vec<Hit>, String> {
        let cfg = SearchConfig {
            top_k: 16,
            expand_depth: 0,
            force_brute_force: true,
            ..Default::default()
        };
        let mut result = graph.lookup(rows, Some(self))?;
        for h in self.db.search_advanced(q, &cfg).map_err(|_| ERROR)? {
            let Some(&i) = self.nodes.get(&h.id) else {
                continue;
            };
            let m = &rows[i].0;
            if let Some(hit) = result.iter_mut().find(|hit| hit.0 == m.id) {
                hit.2 = h.score;
            } else {
                result.push((m.id.clone(), m.updated_at.clone(), h.score, 0, None));
            }
        }
        Ok(result)
    }
}

// EG2 stores unit vectors. Serve the first exact search before publishing a new index.
fn uncached(rows: &[Entry], graph: &Graph, query: &[f32]) -> Result<Vec<Hit>, String> {
    let mut hits = graph.lookup(rows, None)?;
    let mut scores: Vec<_> = rows
        .iter()
        .filter_map(|(m, v)| {
            let score = v
                .as_ref()?
                .iter()
                .zip(query)
                .map(|(a, b)| a * b)
                .sum::<f32>();
            Some((m, score))
        })
        .collect();
    scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    for (m, score) in scores.into_iter().take(16) {
        if let Some(hit) = hits.iter_mut().find(|h| h.0 == m.id) {
            hit.2 = score;
        } else {
            hits.push((m.id.clone(), m.updated_at.clone(), score, 0, None));
        }
    }
    Ok(hits)
}

fn current(generation: u64) -> bool {
    generation == GENERATION.load(Ordering::SeqCst)
}

async fn resolve(
    rows: &[Entry],
    graph: &Graph,
    generation: u64,
    rx: tokio::sync::oneshot::Receiver<Vec<Hit>>,
) -> Result<Vec<Hit>, String> {
    let hits = match tokio::time::timeout(std::time::Duration::from_millis(65), rx).await {
        Ok(Ok(hits)) => hits,
        _ => graph.lookup(rows, None)?,
    };
    if !current(generation) {
        return Err("stale memory".into());
    }
    Ok(hits)
}

pub async fn search(
    manager: AIMemoryManager,
    text: String,
    allowed: HashMap<String, String>,
) -> Result<Vec<Hit>, String> {
    let generation = GENERATION.load(Ordering::SeqCst);
    let mut rows = manager.text_vectors(SPACE).await.map_err(|_| ERROR)?;
    rows.retain(|(m, _)| {
        allowed.get(&m.id) == Some(&m.updated_at)
            && m.is_valid_now()
            && m.content.chars().count() <= 140
    });
    if rows.is_empty() {
        return Ok(vec![]);
    }
    rows.reverse();
    let snapshot = std::sync::Arc::new(rows);
    let known = manager
        .relations(relations::EXTRACTOR)
        .await
        .unwrap_or_default();
    let graph = std::sync::Arc::new(Graph::from_cards(&snapshot, &text, &known));
    let (tx, rx) = tokio::sync::oneshot::channel();
    if let Ok(guard) = QUERY.try_lock() {
        let rows = snapshot.clone();
        let links = graph.clone();
        tokio::spawn(async move {
            let _guard = guard;
            if !current(generation) {
                return;
            }
            if rows.iter().any(|(_, v)| v.is_some()) {
                let Ok(query) = encode_text(text.chars().take(512).collect(), false).await else {
                    return;
                };
                let data = rows.clone();
                let _ = tokio::task::spawn_blocking(move || -> Result<(), String> {
                    let cache = INDEX.lock().map_err(|_| ERROR)?;
                    if !current(generation) {
                        return Err(ERROR.into());
                    }
                    let versions: Vec<_> = data
                        .iter()
                        .map(|(m, v)| (m.id.clone(), m.updated_at.clone(), v.is_some()))
                        .collect();
                    if let Some(idx) = cache
                        .as_ref()
                        .filter(|idx| idx.versions == versions && idx.enriched == links.enriched)
                    {
                        let _ = tx.send(idx.search(&query, &links, &data)?);
                        return Ok(());
                    }
                    drop(cache);
                    let _ = tx.send(uncached(&data, &links, &query)?);
                    if current(generation) {
                        let next = Index::build(&data, &links, versions)?;
                        let mut cache = INDEX.lock().map_err(|_| ERROR)?;
                        if current(generation) {
                            *cache = Some(next);
                        }
                    }
                    Ok(())
                })
                .await;
            } else {
                drop(tx);
            }
            // Do not charge document encoding to the interactive deadline.
            for (card, _) in rows.iter().filter(|(_, v)| v.is_none()).take(8) {
                if !current(generation) {
                    break;
                }
                let Ok(v) = encode_text(card.content.clone(), true).await else {
                    break;
                };
                if !current(generation) || manager.store_vector(card, SPACE, &v).await.is_err() {
                    break;
                }
            }
        });
    } else {
        drop(tx);
    }
    resolve(&snapshot, &graph, generation, rx).await
}

#[cfg(test)]
#[path = "test/memory_graph.rs"]
mod tests;
