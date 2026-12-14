//! From client/ run: cargo run --release -p ai00-x-desktop --example chat_pool_check
//! A standalone two-slot G1N/S0 probe. No installation, GUI or external calls.
use ai00_x_desktop_lib::{
    jev,
    rwkv_llm::{self, InferenceEvent, StateMode},
};
use serde_json::{json, Value};
use std::{env, time::Duration};
use tokio::sync::mpsc::UnboundedReceiver;

const S0: &str = "8c80d725977d24f028c41681ff4e226b9b6c022194af6ab00ee544a492cd46c7";
const VERSION: &str = "jev-zh-r1";
const A: &str = "User: 我打算学游泳。\n\nAssistant: 你最担心什么？\n\nUser: 我怕水，能详细说说初学者该怎样克服紧张吗？\n\nAssistant: ";
const B: &str = "User: 我的猫叫芝麻。\n\nAssistant: 记住啦。\n\nUser: 我的猫叫什么名字？只说名字。\n\nAssistant: ";
const STREAM: &str = "User: 请详细讲一个小松鼠寻找冬天食物的童话故事。\n\nAssistant: ";
type Events = UnboundedReceiver<InferenceEvent>;

#[derive(PartialEq)]
struct Reply {
    text: String,
    input: usize,
    output: usize,
    stop: Option<String>,
}

// A replay request is non-streaming. Require precisely one terminal event, then EOF.
async fn reply(mut rx: Events) -> Result<Reply, String> {
    let result = match rx.recv().await {
        Some(InferenceEvent::Done {
            text,
            input_tokens,
            output_tokens,
            cached_tokens: 0,
            stop_sequence,
            state_mode: Some(StateMode::Chat),
            state_sha256: Some(sha),
        }) if sha == S0 && !text.trim().is_empty() && input_tokens > 0 && output_tokens > 0 => {
            Reply {
                text,
                input: input_tokens,
                output: output_tokens,
                stop: stop_sequence,
            }
        }
        Some(InferenceEvent::Error(error)) => return Err(error),
        _ => return Err("missing or invalid uncached S0 chat reply".into()),
    };
    if rx.recv().await.is_some() {
        return Err("unexpected event after Done".into());
    }
    Ok(result)
}

async fn check_reply(rx: Events, expected: &Reply, phase: &str) -> Result<(), String> {
    let actual = reply(rx).await.map_err(|e| format!("{phase}: {e}"))?;
    if actual != *expected {
        return Err(format!(
            "{phase}: text, token count or stop differs from serial replay"
        ));
    }
    Ok(())
}

// Compare every head and every hidden coordinate, excluding only the timer.
async fn classify() -> Result<(Value, Vec<f32>), String> {
    let (mut guess, hidden) =
        jev::classify_island_with_features(r#"{"text":"给刚才的报告加一页结论"}"#, Some("zh-CN"))
            .await?;
    if guess.model_version.as_deref() != Some(VERSION)
        || guess.semantic.is_none()
        || guess.lookup.is_none()
        || guess.continuation.is_none()
        || guess.completeness.is_none()
    {
        return Err("incomplete Chinese JEV candidate".into());
    }
    guess.latency_ms = 0;
    Ok((json!(guess), hidden))
}

// Streaming probes provide a synchronization point without sleeps or timing guesses.
async fn stream() -> Result<Events, String> {
    rwkv_llm::pool_infer(
        STREAM.into(),
        256,
        0.95,
        50,
        0.0,
        0.5,
        0.99654026,
        None,
        None,
        true,
        false,
        String::new(),
        Some(StateMode::Chat),
    )
    .await
}

async fn started(rx: &mut Events) -> Result<(), String> {
    match rx.recv().await {
        Some(InferenceEvent::Token(text)) if !text.is_empty() && !rx.is_closed() => Ok(()),
        Some(InferenceEvent::Error(error)) => Err(error),
        _ => Err("stream did not start or finished before overlap".into()),
    }
}

async fn cancelled(mut rx: Events) -> Result<(), String> {
    loop {
        match rx.recv().await {
            Some(InferenceEvent::Token(_)) => continue,
            Some(InferenceEvent::Error(e)) if e == "cancelled" && rx.recv().await.is_none() => {
                return Ok(());
            }
            Some(InferenceEvent::Error(e)) => return Err(format!("cancellation failed: {e}")),
            _ => return Err("missing cancellation event".into()),
        }
    }
}

async fn exercise() -> Result<(), String> {
    let baseline = classify().await?;
    let a = reply(rwkv_llm::replay_chat_with_seed(A.into(), 42).await?).await?;
    let b = reply(rwkv_llm::replay_chat_with_seed(B.into(), 117).await?).await?;
    if a.text == b.text {
        return Err("serial replies do not distinguish requests".into());
    }
    // Submit both before awaiting either reply. Reverse slot order on the second pass.
    for reverse in [false, true] {
        let (left, right) = if reverse {
            ((B, 117, &b), (A, 42, &a))
        } else {
            ((A, 42, &a), (B, 117, &b))
        };
        let first = rwkv_llm::replay_chat_with_seed(left.0.into(), left.1).await?;
        let second = rwkv_llm::replay_chat_with_seed(right.0.into(), right.1).await?;
        if classify().await? != baseline {
            return Err("JEV drift during parallel replay".into());
        }
        check_reply(second, right.2, "parallel second").await?;
        check_reply(first, left.2, "parallel first").await?;
    }

    // Drop row 0 while row 1 is active. Its state must follow it into the vacant row.
    let mut dropped = stream().await?;
    started(&mut dropped).await?;
    let survivor = rwkv_llm::replay_chat_with_seed(A.into(), 42).await?;
    // Two JEV requests can be drained in a single pool iteration. Instead, wait for
    // two *new* stream chunks after submission, proving the pool advanced twice.
    for _ in 0..dropped.len() + 2 {
        started(&mut dropped).await?;
    }
    for _ in 0..2 {
        if classify().await? != baseline || dropped.is_closed() || survivor.is_closed() {
            return Err("JEV drift or missing overlap before disconnect".into());
        }
    }
    drop(dropped);
    let replacement = rwkv_llm::replay_chat_with_seed(B.into(), 117).await?;
    check_reply(survivor, &a, "disconnect survivor").await?;
    check_reply(replacement, &b, "replacement").await?;

    // Cancel two active streams and a queued replay. A new request must use the new epoch.
    let mut first = stream().await?;
    let mut second = stream().await?;
    started(&mut first).await?;
    started(&mut second).await?;
    let queued = rwkv_llm::replay_chat_with_seed(B.into(), 117).await?;
    if first.is_closed() || second.is_closed() || !rwkv_llm::rwkv_chat_stream_cancel()? {
        return Err("failed to cancel two live streams".into());
    }
    let fresh = rwkv_llm::replay_chat_with_seed(A.into(), 42).await?;
    cancelled(first).await?;
    cancelled(second).await?;
    cancelled(queued).await?;
    check_reply(fresh, &a, "new epoch").await?;
    if classify().await? != baseline {
        return Err("JEV drift after cancellation".into());
    }
    println!(
        "{}",
        json!({"ok": true, "jev": VERSION, "state_sha256": S0, "seeds": [42,117],
               "serial_tokens": [a.output,b.output], "parallel_orders": 2,
               "disconnect": true, "cancelled": 3, "reuse": true, "jev_matches": 5})
    );
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let models = env::current_dir()?.join(".ai00-x-dev/models");
    let rwkv = models.join("rwkv");
    let manifest = models
        .join("jev/candidates")
        .join(VERSION)
        .join("manifest.json");
    env::set_var("AI00X_MODELS_DIR", &models);
    env::set_var("AI00_X_RWKV_STATES_DIR", rwkv.join("states"));
    env::set_var("AI00_X_JEV_MULTIDIM", "1");
    env::set_var("AI00_X_JEV_MANIFEST", manifest);
    env::set_var("AI00X_RWKV_SLOTS", "2");
    env::set_var("AI00_X_RWKV_CHAT_DECODE", "single");
    rwkv_llm::init_engine_internal(
        None,
        Some(rwkv.join("rwkv-3B-int8.st").display().to_string()),
        Some(rwkv.join("vocab.json").display().to_string()),
    )
    .await?;
    tokio::time::timeout(Duration::from_secs(180), exercise()).await??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc::unbounded_channel;

    fn events(values: Vec<InferenceEvent>) -> Events {
        let (tx, rx) = unbounded_channel();
        for event in values {
            assert!(tx.send(event).is_ok());
        }
        rx
    }

    fn done(text: &str, sha: &str) -> InferenceEvent {
        InferenceEvent::Done {
            text: text.into(),
            input_tokens: 10,
            output_tokens: 3,
            cached_tokens: 0,
            stop_sequence: None,
            state_mode: Some(StateMode::Chat),
            state_sha256: Some(sha.into()),
        }
    }

    #[tokio::test]
    async fn mismatches_and_duplicate_replies_fail() -> Result<(), String> {
        let baseline = reply(events(vec![done("甲", S0)])).await?;
        check_reply(events(vec![done("甲", S0)]), &baseline, "same").await?;
        assert!(
            check_reply(events(vec![done("乙", S0)]), &baseline, "swapped")
                .await
                .is_err()
        );
        assert!(reply(events(vec![done("甲", "wrong")])).await.is_err());
        assert!(reply(events(vec![done("甲", S0), done("甲", S0)]))
            .await
            .is_err());
        Ok(())
    }

    #[tokio::test]
    async fn cancellation_requires_a_single_terminal_error() -> Result<(), String> {
        let cancel = || InferenceEvent::Error("cancelled".into());
        cancelled(events(vec![InferenceEvent::Token("字".into()), cancel()])).await?;
        assert!(cancelled(events(vec![])).await.is_err());
        assert!(cancelled(events(vec![done("甲", S0)])).await.is_err());
        assert!(cancelled(events(vec![cancel(), cancel()])).await.is_err());
        Ok(())
    }
}
