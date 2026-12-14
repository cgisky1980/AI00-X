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

pub async fn search(
    manager: AIMemoryManager,
    query: String,
) -> Result<Vec<(String, String, f32)>, String> {
    let _guard = QUERY.try_lock().map_err(|_| "index busy")?;
    let query = encode_text(query.chars().take(512).collect(), false).await?;
    let mut rows = manager
        .text_vectors(SPACE)
        .await
        .map_err(|_| "memory index unavailable")?;
    let mut results = Vec::new();
    // Bounded catch-up after first launch or a model revision change.
    let mut remaining = 8;
    for (card, cached) in rows.drain(..).rev() {
        if !card.enabled || !card.is_valid_now() || card.content.chars().count() > 140 {
            continue;
        }
        let vector = match cached {
            Some(v) => v,
            None if remaining > 0 => {
                remaining -= 1;
                let v = encode_text(card.content.clone(), true).await?;
                if !manager
                    .store_vector(&card, SPACE, &v)
                    .await
                    .map_err(|_| "memory index unavailable")?
                {
                    continue;
                }
                v
            }
            None => continue,
        };
        if vector.len() != query.len() {
            continue;
        }
        let score = query.iter().zip(&vector).map(|(a, b)| a * b).sum::<f32>();
        if score.is_finite() {
            results.push((card.id, card.updated_at, score.clamp(-1., 1.)));
        }
    }
    Ok(results)
}
