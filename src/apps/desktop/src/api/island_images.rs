//! Explicit, local-only screenshot retrieval. No raw pixels in persistent storage.
use ai00_x_core::infrastructure::PathManager;
use base64::{engine::general_purpose::STANDARD, Engine};
use rusqlite::{params, Connection};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};
use tokio::{
    process::{Child, Command},
    sync::Mutex,
};
use uuid::Uuid;

const SPACE: &str = "gemma2:031f0d4b:UD-Q4_K_XL:mmproj-Q8_0:b12977:mean:768:png480:v1";
const DIM: usize = 768;
const MODEL: &str = "embeddinggemma-2-UD-Q4_K_XL.gguf";
const PROJ: &str = "mmproj-Q8_0.gguf";
struct RunningEncoder {
    child: Child,
    client: reqwest::Client,
    url: String,
    key: String,
    marker: String,
    dir: PathBuf,
    exe: PathBuf,
    last_used: tokio::time::Instant,
    vision: bool,
}

static ENCODER: Mutex<Option<RunningEncoder>> = Mutex::const_new(None);
const IDLE: Duration = Duration::from_secs(90);

// Linearize privacy changes with the final SQLite insert, never with inference.
static SAVE_EPOCH: std::sync::Mutex<u64> = std::sync::Mutex::new(0);

#[tauri::command]
pub fn island_images_cancel_pending() -> Result<(), String> {
    crate::embedding::relations::pause(true);
    let mut epoch = SAVE_EPOCH.lock().map_err(|_| "无法取消截图保存")?;
    *epoch = epoch.wrapping_add(1);
    Ok(())
}

fn commit_if_current(
    epoch: &std::sync::Mutex<u64>,
    expected: u64,
    commit: impl FnOnce() -> rusqlite::Result<bool>,
) -> Result<bool, String> {
    let current = epoch.lock().map_err(|_| "无法保存截图索引")?;
    if *current != expected {
        return Ok(false);
    }
    commit().map_err(|_| "无法保存截图索引".to_owned())
}

pub(crate) fn shutdown_encoder() {
    if let Ok(mut slot) = ENCODER.try_lock() {
        slot.take();
    }
}

async fn retire_idle(last_used: tokio::time::Instant, idle: Duration) {
    tokio::time::sleep_until(last_used + idle).await;
    let mut slot = ENCODER.lock().await;
    if slot
        .as_ref()
        .is_some_and(|worker| worker.last_used == last_used)
    {
        if let Some(mut worker) = slot.take() {
            let _ = worker.child.kill().await;
        }
    }
}

fn verify(path: &Path, expected: &str) -> Result<(), String> {
    let mut file = std::fs::File::open(path).map_err(|_| "缺少本地 EmbeddingGemma 2 增强包")?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash).map_err(|_| "无法读取增强包")?;
    if format!("{:x}", hash.finalize()) != expected {
        return Err("增强包版本或校验值不匹配".into());
    }
    Ok(())
}

fn validate_image(encoded: &str) -> Result<(), String> {
    let invalid = "截图格式不支持";
    if encoded.len() > 2_000_000 {
        return Err(invalid.into());
    }
    let bytes = STANDARD.decode(encoded).map_err(|_| invalid)?;
    let (w, h) =
        image::io::Reader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Png)
            .into_dimensions()
            .map_err(|_| invalid)?;
    if w == 0 || h == 0 || w.max(h) > 480 {
        return Err(invalid.into());
    }
    Ok(())
}

fn normalize(mut v: Vec<f32>) -> Result<Vec<f32>, String> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if v.len() != DIM || !norm.is_finite() || norm < 1e-6 {
        return Err("视觉向量无效".into());
    }
    v.iter_mut().for_each(|x| *x /= norm);
    Ok(v)
}

async fn encode(
    dir: PathBuf,
    exe: PathBuf,
    text: String,
    image: Option<String>,
) -> Result<Vec<f32>, String> {
    encode_input(dir, exe, text, image, true, false).await
}

pub(crate) async fn encode_text(text: String, document: bool) -> Result<Vec<f32>, String> {
    let dir = crate::embedding::get_embedding_dir().join("embeddinggemma-2-031f0d4b");
    let exe = crate::runtime::get_runtime_dir()
        .join("llama/b12977-cpu")
        .join(if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        });
    encode_input(dir, exe, text, None, false, document).await
}

async fn encode_input(
    dir: PathBuf,
    exe: PathBuf,
    text: String,
    image: Option<String>,
    vision: bool,
    document: bool,
) -> Result<Vec<f32>, String> {
    if let Some(data) = &image {
        validate_image(data)?;
    }
    let mut slot = tokio::time::timeout(Duration::from_secs(5), ENCODER.lock())
        .await
        .map_err(|_| "图片索引忙，请稍后再试")?;
    // Own the child across awaits. Cancellation or failure drops it via kill_on_drop.
    let mut cached = slot.take();
    let warm = cached.as_mut().is_some_and(|worker| {
        worker.dir == dir
            && worker.vision == vision
            && worker.exe == exe
            && worker.last_used.elapsed() < IDLE
            && matches!(worker.child.try_wait(), Ok(None))
    });
    let mut running = if warm {
        cached.take().ok_or("模型缓存不可用")?
    } else {
        drop(cached);
        let models = dir.clone();
        tokio::task::spawn_blocking(move || {
            verify(
                &models.join(MODEL),
                "ea905fd08e8061db77a0031cbb5096d459d7cfd2bdd0ad2ba66e483f16719493",
            )?;
            if vision {
                verify(
                    &models.join(PROJ),
                    "90e7b0238009e2954f856f2081dcf7f35af026b64c765e98f4777053e1754460",
                )?;
            }
            Ok::<_, String>(())
        })
        .await
        .map_err(|_| "增强包校验失败")??;
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .map_err(|_| "本地服务端口不可用")?
            .port();
        let marker = format!("<{}>", Uuid::new_v4());
        let key = Uuid::new_v4().to_string();
        let mut command = Command::new(&exe);
        #[cfg(windows)]
        command.creation_flags(0x08000000);
        command.arg("-m").arg(dir.join(MODEL));
        if vision {
            command.arg("--mmproj").arg(dir.join(PROJ));
        }
        let child = command
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--embeddings",
                "--pooling",
                "mean",
                "-c",
                "2048",
                "-b",
                "2048",
                "-ub",
                "2048",
                "-np",
                "1",
                "--no-webui",
                "--log-disable",
                "-ngl",
                "0",
                "--no-mmproj-offload",
            ])
            .env("LLAMA_MEDIA_MARKER", &marker)
            .env("LLAMA_API_KEY", &key)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| "无法启动预编译 llama-server")?;
        #[cfg(windows)]
        crate::llama_server_manager::bind_to_kill_on_close_job(&child);
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|_| "本地连接失败")?;
        RunningEncoder {
            vision,
            dir,
            exe,
            last_used: tokio::time::Instant::now(),
            child,
            client,
            url: format!("http://127.0.0.1:{port}"),
            key,
            marker,
        }
    };
    let work = async {
        if !warm {
            loop {
                if running
                    .child
                    .try_wait()
                    .map_err(|_| "模型状态未知")?
                    .is_some()
                {
                    return Err("本地模型启动失败".to_string());
                }
                if running
                    .client
                    .get(format!("{}/health", running.url))
                    .bearer_auth(&running.key)
                    .send()
                    .await
                    .is_ok_and(|r| r.status().is_success())
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(60)).await;
            }
        }
        let input = match image {
            Some(data) => {
                json!({"prompt_string":format!("title: none | text: {}", running.marker), "multimodal_data":[data]})
            }
            None if document => json!(format!("title: none | text: {text}")),
            None => json!(format!("task: search result | query: {text}")),
        };
        let response = running
            .client
            .post(format!("{}/v1/embeddings", running.url))
            .bearer_auth(&running.key)
            .json(&json!({"input":input,"encoding_format":"float"}))
            .send()
            .await
            .map_err(|_| "本地编码失败")?;
        if !response.status().is_success() {
            return Err(format!("本地编码失败 ({})", response.status()));
        }
        let mut body = response
            .json::<serde_json::Value>()
            .await
            .map_err(|_| "模型响应无效")?;
        normalize(
            serde_json::from_value(body["data"][0]["embedding"].take())
                .map_err(|_| "模型未返回向量")?,
        )
    };
    let vector = tokio::time::timeout(Duration::from_secs(45), work)
        .await
        .map_err(|_| "图片编码超时")??;
    running.last_used = tokio::time::Instant::now();
    tokio::spawn(retire_idle(running.last_used, IDLE));
    *slot = Some(running);
    Ok(vector)
}

#[cfg(test)]
#[path = "test/island_images.rs"]
mod tests;

#[derive(Serialize)]
pub struct Match {
    title: String,
    at: i64,
    score: f32,
}

fn open(path: &Path) -> rusqlite::Result<Connection> {
    let db = Connection::open(path)?;
    db.execute_batch("PRAGMA secure_delete=ON;
        CREATE TABLE IF NOT EXISTS images(
            topic TEXT NOT NULL, space TEXT NOT NULL, digest BLOB NOT NULL,
            title TEXT NOT NULL, at INTEGER NOT NULL, vector BLOB NOT NULL,
            PRIMARY KEY(topic,space,digest));
        CREATE INDEX IF NOT EXISTS image_titles ON images(topic,space,title,at DESC);
        CREATE TABLE IF NOT EXISTS generations(topic TEXT PRIMARY KEY, generation INTEGER NOT NULL);")?;
    Ok(db)
}

fn generation(db: &Connection, topic: &str) -> rusqlite::Result<i64> {
    db.query_row(
        "SELECT coalesce(max(generation),0) FROM generations WHERE topic=?1",
        [topic],
        |r| r.get(0),
    )
}

fn purge(db: &mut Connection, topic: &str) -> rusqlite::Result<usize> {
    let tx = db.transaction()?;
    tx.execute("INSERT INTO generations VALUES(?1,1) ON CONFLICT(topic) DO UPDATE SET generation=generation+1",[topic])?;
    let count = tx.execute("DELETE FROM images WHERE topic=?1", [topic])?;
    tx.commit()?;
    Ok(count)
}

fn insert(
    db: &Connection,
    topic: &str,
    expected: i64,
    digest: &[u8],
    title: &str,
    vector: &[f32],
) -> rusqlite::Result<bool> {
    let blob: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
    let n=db.execute("INSERT INTO images(topic,space,digest,title,at,vector)
        SELECT ?1,?2,?3,?4,unixepoch(),?5 WHERE coalesce((SELECT generation FROM generations WHERE topic=?1),0)=?6
        ON CONFLICT(topic,space,digest) DO UPDATE SET title=excluded.title,at=excluded.at,vector=excluded.vector",
        params![topic,SPACE,digest,title,blob,expected])?;
    Ok(n == 1)
}

fn search(
    db: &Connection,
    topic: &str,
    query: Option<&[f32]>,
    text: &str,
) -> rusqlite::Result<Vec<Match>> {
    let needle = text.to_lowercase();
    let mut stmt = db.prepare(if query.is_some() {
        "SELECT title,at,vector FROM images WHERE topic=?1 AND space=?2 ORDER BY at DESC"
    } else {
        "SELECT title,at FROM images WHERE topic=?1 AND space=?2 ORDER BY at DESC"
    })?;
    let mut rows = stmt.query(params![topic, SPACE])?;
    let mut hits = Vec::new();
    while let Some(row) = rows.next()? {
        let title: String = row.get(0)?;
        let score = if !needle.is_empty() && title.to_lowercase().contains(&needle) {
            1.0
        } else if let Some(q) = query {
            let rusqlite::types::ValueRef::Blob(bytes) = row.get_ref(2)? else {
                continue;
            };
            if bytes.len() != DIM * 4 {
                continue;
            }
            let mut dot = 0.0;
            let mut norm = 0.0;
            for (s, value) in bytes.chunks_exact(4).zip(q) {
                let x = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                dot += x * value;
                norm += x * x;
            }
            if !norm.is_finite() || norm < 1e-12 {
                continue;
            }
            (dot / norm.sqrt()).clamp(-1., 1.)
        } else {
            continue;
        };
        let hit = Match {
            title,
            at: row.get(1)?,
            score,
        };
        let rank = hits.partition_point(|m: &Match| m.score >= score);
        if rank < 3 {
            hits.insert(rank, hit);
            hits.truncate(3);
        }
    }
    Ok(hits)
}

fn direct_matches(
    db: &Connection,
    topic: &str,
    text: &str,
) -> rusqlite::Result<Option<Vec<Match>>> {
    let any: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM images WHERE topic=?1 AND space=?2)",
        params![topic, SPACE],
        |row| row.get(0),
    )?;
    if !any {
        return Ok(Some(vec![]));
    }
    if text.is_empty() {
        return Ok(None);
    }
    let mut stmt = db.prepare("SELECT title,at FROM images WHERE topic=?1 AND space=?2 AND title=?3 ORDER BY at DESC LIMIT 3")?;
    let hits = stmt
        .query_map(params![topic, SPACE, text], |row| {
            Ok(Match {
                title: row.get(0)?,
                at: row.get(1)?,
                score: 1.0,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok((!hits.is_empty()).then_some(hits))
}

fn db_path(paths: &PathManager) -> PathBuf {
    paths.user_data_dir().join("island-images.sqlite3")
}

#[tauri::command]
pub async fn island_images_clear(
    path_manager: tauri::State<'_, Arc<PathManager>>,
    topic: String,
) -> Result<usize, String> {
    let path = db_path(&path_manager);
    if !path.exists() {
        return Ok(0);
    }
    tokio::task::spawn_blocking(move || purge(&mut open(&path)?, &topic))
        .await
        .map_err(|_| "清除失败")?
        .map_err(|_| "无法清除截图索引".into())
}

#[derive(Serialize)]
pub struct ImageResult {
    saved: bool,
    title_only: bool,
    matches: Vec<Match>,
}

#[tauri::command]
pub async fn island_images_query(
    path_manager: tauri::State<'_, Arc<PathManager>>,
    topic: String,
    text: String,
    image: Option<String>,
    save: bool,
) -> Result<ImageResult, String> {
    let save_epoch = *SAVE_EPOCH.lock().map_err(|_| "无法访问截图索引")?;
    if topic.is_empty()
        || text.chars().count() > 100
        || (image.is_none() && (text.is_empty() || save))
    {
        return Err("请指定当前话题和截图或简短描述".into());
    }
    let path = db_path(&path_manager);
    let err = "无法访问截图索引";
    std::fs::create_dir_all(path_manager.user_data_dir()).map_err(|_| err)?;
    let revision = {
        let db = open(&path).map_err(|_| err)?;
        if !save {
            if let Some(matches) = direct_matches(&db, &topic, &text).map_err(|_| err)? {
                return Ok(ImageResult {
                    saved: false,
                    title_only: false,
                    matches,
                });
            }
        }
        generation(&db, &topic).map_err(|_| err)?
    };
    let digest = image
        .as_ref()
        .map(|s| Sha256::digest(s.as_bytes()).to_vec());
    let dir = crate::embedding::get_embedding_dir().join("embeddinggemma-2-031f0d4b");
    let exe = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let cpu = crate::runtime::get_runtime_dir()
        .join("llama/b12977-cpu")
        .join(exe);
    let binary = if cpu.is_file() {
        cpu
    } else {
        crate::runtime::get_llama_dir().join(exe)
    };
    let vector = match encode(dir, binary, text.clone(), image).await {
        Ok(v) => Some(v),
        Err(_) if !save && digest.is_none() => None,
        Err(e) => return Err(e),
    };
    tokio::task::spawn_blocking(move || {
        let db = open(&path).map_err(|_| err)?;
        if generation(&db, &topic).map_err(|_| err)? != revision {
            return Err("索引已清除".to_string());
        }
        if save {
            let saved = commit_if_current(&SAVE_EPOCH, save_epoch, || {
                insert(
                    &db,
                    &topic,
                    revision,
                    digest.as_deref().ok_or(rusqlite::Error::InvalidQuery)?,
                    &text,
                    vector.as_deref().ok_or(rusqlite::Error::InvalidQuery)?,
                )
            })?;
            if !saved {
                return Err("已取消保存".into());
            }
            Ok(ImageResult {
                saved,
                title_only: false,
                matches: vec![],
            })
        } else {
            let matches = search(&db, &topic, vector.as_deref(), &text).map_err(|_| err)?;
            if generation(&db, &topic).map_err(|_| err)? != revision {
                return Err("索引已清除".into());
            }
            Ok(ImageResult {
                saved: false,
                title_only: vector.is_none(),
                matches,
            })
        }
    })
    .await
    .map_err(|_| err.to_string())?
}
