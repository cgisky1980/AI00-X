//! 分模式 state 客户端行为探针（不依赖 Tauri GUI）。
//!
//! 覆盖计划 §6.1/§7.3 的恢复场景：
//! 1) 文件缺失 → `state_mode_unavailable`；
//! 2) 补回文件 → 装载成功并回传指纹；
//! 3) 同指纹同会话重复请求 → 会话缓存命中；
//! 4) 同 mode 换 checkpoint → 旧缓存不得命中（cached_tokens=0、指纹变化）；
//! 5) 再次移走文件 → 失败；随后无 mode 请求 → 零态成功（回退归因）。
//!
//! 用法（PowerShell）：
//! ```powershell
//! $env:MODEL_PATH="...\rwkv-3B-g1m-1130-int8.st"; $env:VOCAB_JSON="...\vocab.json"
//! $env:STATE_FILE_A="...\dispatch-a.safetensors"; $env:STATE_FILE_B="...\dispatch-b.safetensors"
//! $env:STATES_DIR="$env:TEMP\ai00-state-probe"; $env:PROBE_SESSION="state-probe"
//! cargo run --release --example state_mode_probe -p ai00-x-desktop
//! ```

use std::path::{Path, PathBuf};

use ai00_x_desktop_lib::rwkv_llm::{self, InferenceEvent, StateMode};

/// 会话缓存只在 prompt > 128 token 时写入；这里用长材料确保第二阶段能观察到命中。
fn probe_prompt() -> String {
    let material = "项目材料：本周进度正常，风险可控。".repeat(40);
    format!("System: 只输出一个 JSON 对象。\n\nUser: {{\"text\":\"测试\",\"materials\":[\"{material}\"]}}\n\nAssistant: ")
}

struct Outcome {
    text: String,
    mode: Option<StateMode>,
    sha: Option<String>,
    cached_tokens: usize,
    /// 从提交到首个流式 token 的时延（含排队、state 装载与 prefill）。
    ttft_ms: u128,
    input_tokens: usize,
}

async fn run(prompt: &str, mode: Option<StateMode>, session: &str) -> Result<Outcome, String> {
    let max_tokens: usize = std::env::var("PROBE_MAX_TOKENS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let started = std::time::Instant::now();
    let mut rx = rwkv_llm::pool_infer(
        prompt.to_string(),
        max_tokens,
        0.1,
        1,
        0.0,
        0.0,
        0.996,
        None,
        Some(session.to_string()),
        false,
        false,
        String::new(),
        mode,
    )
    .await?;
    let mut ttft_ms = None;
    while let Some(event) = rx.recv().await {
        match event {
            InferenceEvent::Token(_) => {
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_millis());
                }
            }
            InferenceEvent::Done {
                text,
                cached_tokens,
                state_mode,
                state_sha256,
                input_tokens,
                ..
            } => {
                return Ok(Outcome {
                    text,
                    mode: state_mode,
                    sha: state_sha256,
                    cached_tokens,
                    ttft_ms: ttft_ms.unwrap_or(started.elapsed().as_millis()),
                    input_tokens,
                });
            }
            InferenceEvent::Error(error) => return Err(error),
        }
    }
    Err("stream closed without Done".to_string())
}

fn copy_state(source: &Path, states_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(states_dir).map_err(|e| e.to_string())?;
    std::fs::copy(source, states_dir.join("dispatch.safetensors"))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// 打印已收集的检查结果；中途失败时也能看到前面的证据。
fn report(checks: &[(&str, bool, String)]) -> Result<(), String> {
    let mut failed = 0;
    for (name, ok, detail) in checks {
        println!(
            "{{\"check\":\"{name}\",\"ok\":{},\"detail\":{}}}",
            ok,
            serde_json::to_string(detail).unwrap_or_default()
        );
        if !ok {
            failed += 1;
        }
    }
    if failed > 0 {
        return Err(format!("{failed} check(s) failed"));
    }
    println!("all checks passed");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), String> {
    let model = std::env::var("MODEL_PATH").map_err(|_| "MODEL_PATH missing")?;
    let vocab = std::env::var("VOCAB_JSON").map_err(|_| "VOCAB_JSON missing")?;
    let file_a = PathBuf::from(std::env::var("STATE_FILE_A").map_err(|_| "STATE_FILE_A missing")?);
    let file_b = PathBuf::from(std::env::var("STATE_FILE_B").map_err(|_| "STATE_FILE_B missing")?);
    let states_dir = PathBuf::from(std::env::var("STATES_DIR").unwrap_or_else(|_| {
        std::env::temp_dir()
            .join("ai00-state-probe")
            .display()
            .to_string()
    }));
    let session = std::env::var("PROBE_SESSION").unwrap_or_else(|_| "state-probe".to_string());
    std::env::set_var("AI00_X_RWKV_STATES_DIR", &states_dir);

    let _ = std::fs::remove_dir_all(&states_dir);
    rwkv_llm::init_engine_internal(None, Some(model), Some(vocab)).await?;
    let prompt = std::env::var("PROBE_PROMPT").unwrap_or_else(|_| probe_prompt());
    let mut checks: Vec<(&str, bool, String)> = Vec::new();

    // 1) 缺文件 → 明确错误
    let missing = run(&prompt, Some(StateMode::Dispatch), &session).await;
    checks.push((
        "missing-file",
        matches!(&missing, Err(e) if e.contains("state_mode_unavailable")),
        format!("{:?}", missing.err()),
    ));

    // 2) 补回文件 A → 成功，指纹 = A
    copy_state(&file_a, &states_dir)?;
    let first = match run(&prompt, Some(StateMode::Dispatch), &session).await {
        Ok(outcome) => outcome,
        Err(error) => {
            checks.push(("restored-load", false, error));
            return report(&checks);
        }
    };
    checks.push((
        "restored-load",
        first.mode == Some(StateMode::Dispatch) && first.sha.is_some(),
        format!(
            "mode={:?} sha={:?} input_tokens={} ttft_ms={} text={}",
            first.mode,
            first.sha,
            first.input_tokens,
            first.ttft_ms,
            first.text.chars().take(120).collect::<String>()
        ),
    ));
    if std::env::var("PROBE_EXPECT_JSON").is_ok_and(|value| value == "1") {
        checks.push((
            "json-whole",
            serde_json::from_str::<serde_json::Value>(first.text.trim()).is_ok(),
            first.text.chars().take(160).collect::<String>(),
        ));
    }

    // 3) 同指纹同会话 → 缓存命中
    let cached = match run(&prompt, Some(StateMode::Dispatch), &session).await {
        Ok(outcome) => outcome,
        Err(error) => {
            checks.push(("same-fingerprint-cache", false, error));
            return report(&checks);
        }
    };
    checks.push((
        "same-fingerprint-cache",
        cached.cached_tokens > 0,
        format!(
            "cached_tokens={} ttft_ms={}",
            cached.cached_tokens, cached.ttft_ms
        ),
    ));

    // 4) 换 checkpoint B → 指纹变化，旧缓存不命中
    copy_state(&file_b, &states_dir)?;
    let swapped = match run(&prompt, Some(StateMode::Dispatch), &session).await {
        Ok(outcome) => outcome,
        Err(error) => {
            checks.push(("checkpoint-swap", false, error));
            return report(&checks);
        }
    };
    checks.push((
        "checkpoint-swap",
        swapped.sha != first.sha && swapped.cached_tokens == 0,
        format!(
            "sha_changed={} cached_tokens={}",
            swapped.sha != first.sha,
            swapped.cached_tokens
        ),
    ));

    // 5) 再移走 → 失败；无 mode 回退 → 零态成功（摘要归因）
    std::fs::remove_file(states_dir.join("dispatch.safetensors")).map_err(|e| e.to_string())?;
    let missing_again = run(&prompt, Some(StateMode::Dispatch), &session).await;
    checks.push((
        "missing-again",
        matches!(&missing_again, Err(e) if e.contains("state_mode_unavailable")),
        format!("{:?}", missing_again.err()),
    ));
    let fallback = match run(&prompt, None, &session).await {
        Ok(outcome) => outcome,
        Err(error) => {
            checks.push(("fallback-zero-state", false, error));
            return report(&checks);
        }
    };
    checks.push((
        "fallback-zero-state",
        fallback.mode.is_none() && fallback.sha.is_none(),
        format!(
            "mode={:?} sha={:?} chars={}",
            fallback.mode,
            fallback.sha,
            fallback.text.chars().count()
        ),
    ));

    report(&checks)
}
