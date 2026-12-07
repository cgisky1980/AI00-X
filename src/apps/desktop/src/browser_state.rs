//! 受控浏览器会话状态按话题加密存取（P3.4）。
//!
//! 岛内 CUA 第二次跑同一个话题时直接带上次的 cookie / localStorage，省掉重复登录。
//! 落盘形态：`<user_data>/browser-cdp/state/<topic 哈希>.a00bs`（AES-256-GCM，密钥由
//! 本机 machine id 派生——换机器即解不开，符合「不外传」的边界）。
//!
//! 恢复是**惰性**的：`island_browser_state_bind` 只登记「会话 → 话题」绑定，
//! 真正第一次用到浏览器时才由 crate 回调加载器解密注入，不为非浏览器任务白开浏览器。
//! 话题删除时由前端调 `island_browser_state_delete` 一并删除。

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;

use aes_gcm::aead::{Aead, KeyInit};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use sha2::{Digest, Sha256};

const STATE_MAGIC: &[u8] = b"AI00BS1";

fn state_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("Ai00-X")
        .join("browser-cdp")
        .join("state")
}

fn state_path(topic_id: &str) -> PathBuf {
    let digest = Sha256::digest(topic_id.as_bytes());
    let name: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();
    state_dir().join(format!("{name}.a00bs"))
}

/// 密钥 = SHA-256(machine id + 固定盐)：本机可解，跨机不可解。
fn state_key() -> Result<[u8; 32], String> {
    let mut hasher = Sha256::new();
    hasher.update(crate::machine_id::get_machine_id().as_bytes());
    hasher.update(b"ai00-x/browser-cdp/state/v1");
    Ok(hasher.finalize().into())
}

fn encrypt(plain: &[u8]) -> Result<Vec<u8>, String> {
    let key_bytes = state_key()?;
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&key_bytes));
    // 每次随机 nonce（12 字节），与密文一起落盘。
    let nonce_bytes: [u8; 12] = rand::random();
    let nonce = Nonce::from_slice(&nonce_bytes);
    let cipher_text = cipher
        .encrypt(nonce, plain)
        .map_err(|e| format!("encrypt browser state: {e}"))?;
    let mut out = Vec::with_capacity(STATE_MAGIC.len() + nonce_bytes.len() + cipher_text.len());
    out.extend_from_slice(STATE_MAGIC);
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&cipher_text);
    Ok(out)
}

fn decrypt(blob: &[u8]) -> Result<Vec<u8>, String> {
    if blob.len() <= STATE_MAGIC.len() + 12 || &blob[..STATE_MAGIC.len()] != STATE_MAGIC {
        return Err("browser state file is not recognized".to_string());
    }
    let key_bytes = state_key()?;
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&key_bytes));
    let nonce = Nonce::from_slice(&blob[STATE_MAGIC.len()..STATE_MAGIC.len() + 12]);
    cipher
        .decrypt(nonce, &blob[STATE_MAGIC.len() + 12..])
        .map_err(|_| "browser state cannot be decrypted on this machine".to_string())
}

fn load_state(topic_id: &str) -> Option<ai00_x_browser_cdp::BrowserState> {
    let blob = std::fs::read(state_path(topic_id)).ok()?;
    let plain = match decrypt(&blob) {
        Ok(value) => value,
        Err(reason) => {
            log::warn!("[browser-cdp] skip state restore: {reason}");
            return None;
        }
    };
    match serde_json::from_slice::<ai00_x_browser_cdp::BrowserState>(&plain) {
        Ok(state) => Some(state),
        Err(error) => {
            log::warn!("[browser-cdp] skip state restore: parse failed: {error}");
            None
        }
    }
}

/// 登记「会话 → 话题」绑定；首次用到浏览器时自动恢复（`clean=true` 表示用户要干净会话）。
#[tauri::command]
pub async fn island_browser_state_bind(
    session_id: String,
    topic_id: String,
    clean: bool,
) -> Result<(), String> {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    REGISTERED.get_or_init(|| {
        ai00_x_browser_cdp::set_state_loader(Arc::new(|key: &str| load_state(key)));
    });
    ai00_x_browser_cdp::bind_state(&session_id, &topic_id, clean);
    Ok(())
}

/// 把当前受控浏览器会话的状态按话题加密落盘；本轮没开过浏览器则返回 false。
#[tauri::command]
pub async fn island_browser_state_save(
    topic_id: String,
    session_id: String,
) -> Result<bool, String> {
    if !ai00_x_browser_cdp::has_session(&session_id) {
        return Ok(false);
    }
    let state = ai00_x_browser_cdp::export_state(&session_id)
        .await
        .map_err(|e| e.to_string())?;
    let plain = serde_json::to_vec(&state).map_err(|e| format!("serialize browser state: {e}"))?;
    let blob = encrypt(&plain)?;
    tokio::task::spawn_blocking(move || {
        let path = state_path(&topic_id);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create state dir: {e}"))?;
        }
        std::fs::write(&path, &blob).map_err(|e| format!("write browser state: {e}"))?;
        log::info!("[browser-cdp] state saved ({} bytes)", blob.len());
        Ok::<(), String>(())
    })
    .await
    .map_err(|e| format!("browser state task failed: {e}"))??;
    Ok(true)
}

/// 立即恢复话题的浏览器状态（没有存档或解不开时返回 false，不阻断流程）。
#[tauri::command]
pub async fn island_browser_state_restore(
    topic_id: String,
    session_id: String,
) -> Result<bool, String> {
    let Some(state) = load_state(&topic_id) else {
        return Ok(false);
    };
    ai00_x_browser_cdp::import_state(&session_id, &state)
        .await
        .map_err(|e| e.to_string())?;
    Ok(true)
}

/// 删除话题的浏览器状态（话题删除时调用）。
#[tauri::command]
pub async fn island_browser_state_delete(topic_id: String) -> Result<(), String> {
    tokio::task::spawn_blocking(move || {
        let path = state_path(&topic_id);
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| format!("delete browser state: {e}"))?;
        }
        Ok::<(), String>(())
    })
    .await
    .map_err(|e| format!("browser state task failed: {e}"))?
}

/// 立刻收掉会话的受控页面（用户停止时中止长导航）。
#[tauri::command]
pub async fn island_browser_close(session_id: String) -> Result<(), String> {
    ai00_x_browser_cdp::close_session(&session_id)
        .await
        .map_err(|e| e.to_string())
}
