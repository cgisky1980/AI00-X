//! Native ASR via the `ai00-engine asr` sidecar (Qwen3-ASR in pure Rust, the only ASR engine).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub struct NativeAsr {
    child: Child,
    port: u16,
}

fn pick_port() -> Result<u16, String> {
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("cannot bind a local port: {e}"))?
        .local_addr()
        .map(|a| a.port())
        .map_err(|e| format!("local_addr: {e}"))
}

fn http(
    port: u16,
    method: &str,
    path: &str,
    content_type: &str,
    body: &[u8],
) -> Result<(u16, Vec<u8>), String> {
    let mut stream = TcpStream::connect_timeout(
        &format!("127.0.0.1:{port}")
            .parse()
            .map_err(|e| format!("addr: {e}"))?,
        Duration::from_secs(2),
    )
    .map_err(|e| format!("connect ASR engine: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(600)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(head.as_bytes())
        .map_err(|e| format!("ASR request write: {e}"))?;
    stream
        .write_all(body)
        .map_err(|e| format!("ASR request body: {e}"))?;
    stream.flush().ok();
    let mut resp = Vec::new();
    stream
        .read_to_end(&mut resp)
        .map_err(|e| format!("ASR response read: {e}"))?;
    let split = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed ASR response".to_string())?;
    let head_txt = String::from_utf8_lossy(&resp[..split]);
    let status = head_txt
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((status, resp[split + 4..].to_vec()))
}

impl NativeAsr {
    pub fn load(model_dir: &Path, use_gpu: bool) -> Result<Self, String> {
        let exe = crate::llama_server_manager::find_engine_exe()
            .ok_or_else(|| "ai00-engine executable not found".to_string())?;
        let port = pick_port()?;
        log::info!(
            "[ASR] starting native ai00-engine: {} asr --model-dir {} (gpu={})",
            exe.display(),
            model_dir.display(),
            use_gpu
        );
        let mut cmd = Command::new(&exe);
        cmd.arg("asr")
            .arg("--model-dir")
            .arg(model_dir)
            .arg("--addr")
            .arg(format!("127.0.0.1:{port}"));
        if use_gpu {
            cmd.arg("--gpu");
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn ai00-engine asr: {e}"))?;
        crate::llama_server_manager::bind_std_child_to_kill_on_close_job(&child);
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(format!("ai00-engine asr exited early: {status}"));
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err("ai00-engine asr not ready after 180s".to_string());
            }
            if let Ok((200, body)) = http(port, "GET", "/health", "application/json", &[]) {
                if body.windows(2).any(|w| w == b"ok") {
                    log::info!("[ASR] native engine ready on 127.0.0.1:{port}");
                    return Ok(Self { child, port });
                }
            }
            std::thread::sleep(Duration::from_millis(300));
        }
    }

    pub fn decode(&mut self, audio_16k: &[f32], language: Option<&str>) -> Result<String, String> {
        if audio_16k.is_empty() {
            return Err("empty audio".to_string());
        }
        let mut body = Vec::with_capacity(audio_16k.len() * 4);
        for &s in audio_16k {
            body.extend_from_slice(&s.to_le_bytes());
        }
        let q = language
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| format!("?language={}", url_encode(l)))
            .unwrap_or_default();
        let (status, resp) = http(
            self.port,
            "POST",
            &format!("/v1/asr{q}"),
            "application/octet-stream",
            &body,
        )?;
        let v: serde_json::Value = serde_json::from_slice(&resp)
            .map_err(|e| format!("ASR response JSON: {e}: {}", String::from_utf8_lossy(&resp)))?;
        if status != 200 {
            return Err(format!(
                "ASR engine error {status}: {}",
                v["error"].as_str().unwrap_or("unknown")
            ));
        }
        Ok(v["text"].as_str().unwrap_or("").to_string())
    }
}

impl Drop for NativeAsr {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}
