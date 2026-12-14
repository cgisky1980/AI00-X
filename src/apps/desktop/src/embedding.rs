//! Local EmbeddingGemma 2 text retrieval. The model process is shared with the
//! media adapter, but text-only requests do not load a projection.
use crate::api::island_images::encode_text;
use ai00_x_core::service::ai_memory::AIMemoryManager;
use std::path::PathBuf;

pub fn get_embedding_dir() -> PathBuf {
    crate::runtime::get_models_dir().join("embedding")
}

const SPACE: &str = "eg2:031f0d4b:q4_k_xl:b12977:mean:768:search:v1";
static QUERY: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

use ai00_x_core::service::ai_memory::AIMemory;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use triviumdb::{Database, SearchConfig};

type Entry = (AIMemory, Vec<f32>);
pub type Hit = (String, String, f32, u8);
static GENERATION: AtomicU64 = AtomicU64::new(0);
static INDEX: Mutex<Option<Index>> = Mutex::new(None);
const ERROR: &str = "Memory retrieval index unavailable";

pub fn invalidate() {
    GENERATION.fetch_add(1, Ordering::SeqCst);
    if let Ok(mut index) = INDEX.lock() {
        index.take();
    }
}

// A derived index contains only vectors, opaque node numbers and typed edges.
// Drop the database before its private temporary directory.
struct Index {
    db: Database<f32>,
    _dir: tempfile::TempDir,
    versions: Vec<(String, String)>,
    nodes: HashMap<u64, usize>,
}

static RELATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
    r"^(?:请)?(?:记住[，,：: ]*)?([\p{L}\d_.+-]{2,32}?)(?:的)?(又叫|别名是|简称|负责人是|负责|使用|采用|依赖|包含|属于|基于|包管理器是|构建命令是|框架是)\s*([\p{L}\d_.+-]{2,32})[。！!]?$"
).unwrap()
});

fn relation(text: &str) -> Option<(String, String)> {
    if [
        "不", "没", "以前", "之前", "如果", "暂时", "可能", "据说", "改用",
    ]
    .iter()
    .any(|w| text.contains(w))
    {
        return None;
    }
    let c = RELATION.captures(text.trim())?;
    Some((c[1].to_lowercase(), c[3].to_lowercase()))
}

impl Index {
    fn build(rows: &[Entry], versions: Vec<(String, String)>) -> Result<Self, String> {
        let dir = tempfile::Builder::new()
            .prefix("ai00-memory-")
            .tempdir()
            .map_err(|_| ERROR)?;
        let path = dir.path().join("derived.tdb");
        let mut db = Database::<f32>::open(path.to_str().ok_or(ERROR)?, 768).map_err(|_| ERROR)?;
        let mut nodes = HashMap::new();
        let mut subjects: HashMap<String, Vec<u64>> = HashMap::new();
        let mut objects = Vec::new();
        for (i, (card, v)) in rows.iter().enumerate() {
            let node = db.insert(v, serde_json::Value::Null).map_err(|_| ERROR)?;
            nodes.insert(node, i);
            if card.is_island_preference() {
                if let Some((subject, object)) = relation(&card.content) {
                    subjects.entry(subject).or_default().push(node);
                    objects.push((node, object));
                }
            }
        }
        for (node, object) in objects {
            if let Some(targets) = subjects.get(&object) {
                for &target in targets.iter().filter(|&&id| id != node).take(16) {
                    db.link(node, target, "evidence", 1.).map_err(|_| ERROR)?;
                }
            }
        }
        Ok(Self {
            db,
            _dir: dir,
            versions,
            nodes,
        })
    }

    fn search(&self, q: &[f32], text: &str, rows: &[Entry]) -> Result<Vec<Hit>, String> {
        let cfg = SearchConfig {
            top_k: 16,
            expand_depth: 0,
            force_brute_force: true,
            ..Default::default()
        };
        let hits = self.db.search_advanced(q, &cfg).map_err(|_| ERROR)?;
        let mut scores: HashMap<u64, (f32, u8)> =
            hits.into_iter().map(|h| (h.id, (h.score, 0))).collect();
        let input = text.to_lowercase();
        let mut frontier = Vec::new();
        for (&node, &i) in &self.nodes {
            if rows[i].0.is_island_preference()
                && relation(&rows[i].0.content).is_some_and(|(subject, _)| input.contains(&subject))
            {
                frontier.push(node);
            }
        }
        // The DB contains only this turn's approved IDs. Check each hop again.
        frontier.sort_unstable();
        frontier.truncate(8);
        let mut visited: HashSet<_> = frontier.iter().copied().collect();
        for &node in &frontier {
            scores.entry(node).or_default().1 = 1;
        }
        for depth in 2..=3 {
            let mut next = Vec::new();
            for node in frontier {
                for id in self.db.neighbors(node, 1).map_err(|_| ERROR)? {
                    if !self.nodes.contains_key(&id) || !visited.insert(id) {
                        continue;
                    }
                    scores.entry(id).or_default().1 = depth;
                    next.push(id);
                    if next.len() >= 16 {
                        break;
                    }
                }
                if next.len() >= 16 {
                    break;
                }
            }
            frontier = next;
        }
        Ok(scores
            .into_iter()
            .filter_map(|(id, (score, depth))| {
                let (key, version) = self.versions.get(*self.nodes.get(&id)?)?;
                Some((key.clone(), version.clone(), score, depth))
            })
            .collect())
    }
}

pub async fn search(
    manager: AIMemoryManager,
    text: String,
    allowed: HashMap<String, String>,
) -> Result<Vec<Hit>, String> {
    let _guard = QUERY.try_lock().map_err(|_| "index busy")?;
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
    let query = encode_text(text.chars().take(512).collect(), false).await?;
    let mut entries = Vec::new();
    let mut remaining = 8;
    for (card, cached) in rows.into_iter().rev() {
        if generation != GENERATION.load(Ordering::SeqCst) {
            return Err("stale memory".into());
        }
        let vector = match cached {
            Some(v) => v,
            None if remaining > 0 => {
                remaining -= 1;
                let v = encode_text(card.content.clone(), true).await?;
                if !manager
                    .store_vector(&card, SPACE, &v)
                    .await
                    .map_err(|_| ERROR)?
                {
                    continue;
                }
                v
            }
            None => continue,
        };
        entries.push((card, vector));
    }
    tokio::task::spawn_blocking(move || {
        let mut cache = INDEX.lock().map_err(|_| ERROR)?;
        if generation != GENERATION.load(Ordering::SeqCst) {
            return Err("stale memory".into());
        }
        let versions: Vec<_> = entries
            .iter()
            .map(|(m, _)| (m.id.clone(), m.updated_at.clone()))
            .collect();
        if cache.as_ref().is_none_or(|idx| idx.versions != versions) {
            *cache = Some(Index::build(&entries, versions)?);
        }
        let result = cache
            .as_ref()
            .ok_or(ERROR)?
            .search(&query, &text, &entries)?;
        if generation != GENERATION.load(Ordering::SeqCst) {
            return Err("stale memory".into());
        }
        Ok(result)
    })
    .await
    .map_err(|_| ERROR)?
}

#[cfg(test)]
#[path = "test/memory_graph.rs"]
mod tests;
