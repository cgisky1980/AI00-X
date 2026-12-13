//! Opt-in local capture of real island-intent requests for offline validation.
//!
//! Disabled by default. Enable with `AI00_X_ISLAND_CAPTURE=1`; records append to
//! `<app_data_dir>/jev/island-traffic.jsonl` (override the directory with
//! `AI00_X_ISLAND_CAPTURE_DIR`, sample every Nth request with
//! `AI00_X_ISLAND_CAPTURE_EVERY=N`). The payload is kept verbatim so a human can
//! label the true intent offline. Data stays on the local machine and is never
//! uploaded.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tauri::Manager;

const MAX_BYTES: u64 = 32 * 1024 * 1024;
const MAX_LINE_BYTES: usize = 256 * 1024;

static APPEND_LOCK: Mutex<()> = Mutex::new(());
static COUNTER: AtomicUsize = AtomicUsize::new(0);

#[derive(Serialize)]
struct CaptureRecord<'a> {
    at: u128,
    payload: serde_json::Value,
    predicted: &'a str,
    probabilities: &'a std::collections::BTreeMap<String, f32>,
    head: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    sub_label: Option<&'a str>,
    latency_ms: u64,
    source: &'a str,
}

pub fn enabled() -> bool {
    std::env::var("AI00_X_ISLAND_CAPTURE").as_deref() == Ok("1")
}

fn sample_every() -> usize {
    std::env::var("AI00_X_ISLAND_CAPTURE_EVERY")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .filter(|value: &usize| *value > 0)
        .unwrap_or(1)
}

fn capture_path(app: &tauri::AppHandle) -> PathBuf {
    if let Ok(dir) = std::env::var("AI00_X_ISLAND_CAPTURE_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir).join("island-traffic.jsonl");
        }
    }
    app.path()
        .app_data_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join("jev")
        .join("island-traffic.jsonl")
}

fn rotate_if_needed(path: &Path) {
    let too_big = std::fs::metadata(path).is_ok_and(|meta| meta.len() >= MAX_BYTES);
    if too_big {
        let backup = path.with_extension("jsonl.1");
        let _ = std::fs::remove_file(&backup);
        let _ = std::fs::rename(path, backup);
    }
}

pub fn record(app: &tauri::AppHandle, payload: &str, guess: &crate::jev::IntentGuess) {
    if !enabled() {
        return;
    }
    let every = sample_every();
    if every > 1 {
        let index = COUNTER.fetch_add(1, Ordering::Relaxed);
        if !index.is_multiple_of(every) {
            return;
        }
    }
    let Ok(payload) = serde_json::from_str::<serde_json::Value>(payload) else {
        return;
    };
    let record = CaptureRecord {
        at: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_millis())
            .unwrap_or(0),
        payload,
        predicted: &guess.label,
        probabilities: &guess.probabilities,
        head: &guess.head,
        sub_label: guess.sub_label.as_deref(),
        latency_ms: guess.latency_ms,
        source: &guess.source,
    };
    let Ok(mut line) = serde_json::to_string(&record) else {
        return;
    };
    if line.len() > MAX_LINE_BYTES {
        return;
    }
    line.push('\n');

    let path = capture_path(app);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _guard = APPEND_LOCK.lock();
    rotate_if_needed(&path);
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = file.write_all(line.as_bytes());
    }
}
