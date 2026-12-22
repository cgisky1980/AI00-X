//! Dedicated RWKV-7 0.1B feature engine for the island intent heads.
//!
//! The backbone (`router-0.1B.gguf`) runs in the self-developed `ai00-engine hidden`
//! sidecar; callers submit prompts over loopback HTTP and get back the mean-pooled
//! last-layer hidden (768 dims), independent of the chat model.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tokio::process::{Child, Command};
use tokio::sync::Mutex;

pub const MODEL_FILE: &str = "router-0.1B.gguf";
pub const HIDDEN_DIM: usize = 768;
const IDLE: Duration = Duration::from_secs(300);

struct Running {
    child: Child,
    client: reqwest::Client,
    url: String,
    dir: PathBuf,
    exe: PathBuf,
    last_used: tokio::time::Instant,
}

static RUNNING: Mutex<Option<Running>> = Mutex::const_new(None);
static LOADED: AtomicBool = AtomicBool::new(false);

fn models_dir() -> PathBuf {
    crate::runtime::get_models_dir().join("rwkv")
}

pub fn model_path() -> PathBuf {
    models_dir().join(MODEL_FILE)
}

pub fn configured() -> bool {
    model_path().is_file()
}

pub fn ready() -> bool {
    LOADED.load(Ordering::SeqCst)
}

async fn retire_idle(last_used: tokio::time::Instant, idle: Duration) {
    tokio::time::sleep_until(last_used + idle).await;
    let mut slot = RUNNING.lock().await;
    if slot
        .as_ref()
        .is_some_and(|worker| worker.last_used == last_used)
    {
        if let Some(mut worker) = slot.take() {
            let _ = worker.child.kill().await;
        }
        LOADED.store(false, Ordering::SeqCst);
    }
}

async fn start(dir: PathBuf, exe: PathBuf) -> Result<Running, String> {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map_err(|_| "本地服务端口不可用")?
        .port();
    let mut command = Command::new(&exe);
    #[cfg(windows)]
    command.creation_flags(0x08000000);
    let child = command
        .arg("hidden")
        .arg("--model")
        .arg(dir.join(MODEL_FILE))
        .args(["--addr", &format!("127.0.0.1:{port}")])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| "无法启动自研推理引擎 ai00-engine".to_string())?;
    #[cfg(windows)]
    crate::llama_server_manager::bind_to_kill_on_close_job(&child);
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|_| "本地连接失败".to_string())?;
    let url = format!("http://127.0.0.1:{port}");
    let mut running = Running {
        child,
        client,
        url,
        dir,
        exe,
        last_used: tokio::time::Instant::now(),
    };
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    loop {
        if running
            .child
            .try_wait()
            .map_err(|_| "模型状态未知".to_string())?
            .is_some()
        {
            return Err("JEV 0.1B 引擎启动失败".to_string());
        }
        if running
            .client
            .get(format!("{}/health", running.url))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
        {
            break;
        }
        if tokio::time::Instant::now() >= deadline {
            let _ = running.child.kill().await;
            return Err("JEV 0.1B 引擎启动超时".to_string());
        }
        tokio::time::sleep(Duration::from_millis(60)).await;
    }
    LOADED.store(true, Ordering::SeqCst);
    Ok(running)
}

/// Mean-pooled last-layer hidden for one prompt.
pub async fn mean_hidden(prompt: String, max_tokens: usize) -> Result<(Vec<f32>, usize), String> {
    if !configured() {
        return Err(format!("JEV backbone missing: {}", model_path().display()));
    }
    let dir = models_dir();
    let exe = crate::llama_server_manager::find_engine_exe()
        .ok_or_else(|| "未找到自研推理引擎 ai00-engine".to_string())?;
    let mut slot = tokio::time::timeout(Duration::from_secs(5), RUNNING.lock())
        .await
        .map_err(|_| "JEV 引擎忙，请稍后再试".to_string())?;
    // Own the child across awaits. Cancellation or failure drops it via kill_on_drop.
    let mut cached = slot.take();
    let warm = cached.as_mut().is_some_and(|worker| {
        worker.dir == dir
            && worker.exe == exe
            && worker.last_used.elapsed() < IDLE
            && matches!(worker.child.try_wait(), Ok(None))
    });
    let mut running = if warm {
        cached.take().ok_or("JEV 模型缓存不可用".to_string())?
    } else {
        drop(cached);
        start(dir, exe).await?
    };
    let work = async {
        let response = running
            .client
            .post(format!("{}/v1/hidden", running.url))
            .json(&serde_json::json!({"prompt": prompt, "max_tokens": max_tokens}))
            .send()
            .await
            .map_err(|_| "JEV 本地推理失败".to_string())?;
        if !response.status().is_success() {
            return Err(format!("JEV 本地推理失败 ({})", response.status()));
        }
        let mut body = response
            .json::<serde_json::Value>()
            .await
            .map_err(|_| "JEV 模型响应无效".to_string())?;
        let hidden: Vec<f32> = serde_json::from_value(body["hidden"].take())
            .map_err(|_| "JEV 模型未返回特征".to_string())?;
        let tokens = body["tokens"].as_u64().unwrap_or(0) as usize;
        Ok::<_, String>((hidden, tokens))
    };
    let result = tokio::time::timeout(Duration::from_secs(30), work)
        .await
        .map_err(|_| "JEV 本地推理超时".to_string())?;
    match result {
        Ok(features) => {
            running.last_used = tokio::time::Instant::now();
            tokio::spawn(retire_idle(running.last_used, IDLE));
            *slot = Some(running);
            Ok(features)
        }
        Err(error) => {
            let _ = running.child.kill().await;
            LOADED.store(false, Ordering::SeqCst);
            Err(error)
        }
    }
}

/// Kick off model loading without blocking the caller (island open).
pub fn warmup() {
    if !configured() {
        return;
    }
    tauri::async_runtime::spawn(async move {
        let _ = mean_hidden("warmup".to_string(), 8).await;
    });
}
