//! Keep the desktop inference pool alive across alternating JEV and chat requests.
//! Set MODEL_PATH, VOCAB_JSON and AI00_X_RWKV_STATES_DIR before
//! starting a run. Each line on stdin is a request, each line on stdout a reply.
//! {"id":"1","op":"classify","text":"你好","locale":"zh"}
//! {"id":"2","op":"chat","prompt":"User: 你好\n\nAssistant: ","seed":42}
use ai00_x_desktop_lib::{
    jev,
    rwkv_llm::{self, InferenceEvent, StateMode},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::time::Instant;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
enum Request {
    Classify {
        id: String,
        text: String,
        locale: Option<String>,
    },
    Chat {
        id: String,
        prompt: String,
        seed: u32,
    },
}

fn parse(line: &str) -> Result<Request, String> {
    let request: Request = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let (id, input) = match &request {
        Request::Classify { id, text, .. } => (id, text),
        Request::Chat { id, prompt, .. } => (id, prompt),
    };
    if id.trim().is_empty() || input.trim().is_empty() {
        return Err("empty id or input".into());
    }
    Ok(request)
}

async fn collect_reply(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<InferenceEvent>,
) -> Result<Value, String> {
    while let Some(event) = rx.recv().await {
        match event {
            InferenceEvent::Token(_) => {}
            InferenceEvent::Error(error) => return Err(error),
            InferenceEvent::Done {
                mut text,
                input_tokens,
                output_tokens,
                state_sha256,
                state_mode,
                stop_sequence,
                ..
            } => {
                if state_mode != Some(StateMode::Chat)
                    || !state_sha256.as_ref().is_some_and(|sha| {
                        sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit())
                    })
                {
                    return Err("missing chat state fingerprint".into());
                }
                // Match DesktopRwkvEngine::infer_with_state_mode.
                if stop_sequence.as_deref() == Some("</tool_call>") {
                    text.push_str("</tool_call>");
                }
                return Ok(json!({
                    "text": text,
                    "sha": state_sha256,
                    "stop": stop_sequence,
                    "tokens": output_tokens,
                    "input_tokens": input_tokens,
                    "state_mode": state_mode,
                }));
            }
        }
    }
    Err("missing Done event".into())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    std::env::var("AI00_X_RWKV_STATES_DIR")?;
    rwkv_llm::init_engine_internal(
        None,
        Some(std::env::var("MODEL_PATH")?),
        Some(std::env::var("VOCAB_JSON")?),
    )
    .await?;
    let mut out = std::io::stdout();
    for line in std::io::stdin().lock().lines() {
        let request = parse(&line?)?;
        let start = Instant::now();
        let (id, mut result) = match request {
            Request::Classify { id, text, locale } => {
                let payload = json!({ "text": text }).to_string();
                let guess = jev::classify_island_for_locale(&payload, locale.as_deref()).await?;
                (id, json!({"guess":guess}))
            }
            Request::Chat { id, prompt, seed } => {
                let rx = rwkv_llm::replay_chat_with_seed(prompt, seed).await?;
                let mut reply = collect_reply(rx).await?;
                reply["sampling_seed"] = json!(seed);
                (id, reply)
            }
        };
        result["id"] = json!(id);
        result["elapsed_ms"] = json!(start.elapsed().as_millis());
        writeln!(out, "{result}")?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifier_receives_only_current_text_and_locale() {
        let request = parse(r#"{"id":"1","op":"classify","text":"问题","locale":"zh"}"#);
        assert!(matches!(request, Ok(Request::Classify { text, locale, .. })
            if text == "问题" && locale.as_deref() == Some("zh")));
        assert!(parse(r#"{"id":"1","op":"classify","text":"问题","expected":"qa"}"#).is_err());
        assert!(parse(r#"{"id":"1","op":"classify","text":" "}"#).is_err());
    }

    #[test]
    fn prompt_is_preserved_and_malformed_requests_fail() {
        let request =
            parse(r#"{"id":"2","op":"chat","prompt":"User: 你好\n\nAssistant: ","seed":117}"#);
        assert!(
            matches!(request, Ok(Request::Chat { prompt, seed: 117, .. })
            if prompt == "User: 你好\n\nAssistant: ")
        );
        assert!(parse(r#"{"id":"2","op":"chat","prompt":"","seed":42}"#).is_err());
        assert!(parse(r#"{"id":"","op":"chat","prompt":"test","seed":42}"#).is_err());
        assert!(parse(r#"{"id":"2","op":"chat","prompt":"test"}"#).is_err());
        assert!(parse(r#"{"id":"2","op":"missing"}"#).is_err());
    }

    #[tokio::test]
    async fn unexpected_seed_is_rejected_before_inference() {
        for seed in [0, 41, 43, 116, 118, u32::MAX] {
            assert!(matches!(
                rwkv_llm::replay_chat_with_seed(String::new(), seed).await,
                Err(message) if message.contains("seed")
            ));
        }
    }

    async fn simulate(events: Vec<InferenceEvent>) -> Result<Value, String> {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        for event in events {
            assert!(tx.send(event).is_ok());
        }
        drop(tx);
        collect_reply(rx).await
    }

    fn done(sha: Option<String>) -> InferenceEvent {
        InferenceEvent::Done {
            text: "<tool_call>{}".into(),
            input_tokens: 12,
            output_tokens: 4,
            cached_tokens: 0,
            stop_sequence: Some("</tool_call>".into()),
            state_mode: Some(StateMode::Chat),
            state_sha256: sha,
        }
    }

    #[tokio::test]
    async fn done_restores_tool_stop_and_reports_actual_state() {
        let sha = "a".repeat(64);
        let reply = simulate(vec![
            InferenceEvent::Token("partial".into()),
            done(Some(sha.clone())),
        ])
        .await
        .unwrap();
        assert_eq!(reply["text"], "<tool_call>{}</tool_call>");
        assert_eq!(reply["sha"], sha);
        assert_eq!(reply["state_mode"], "chat");
        assert_eq!(reply["tokens"], 4);
        assert_eq!(reply["input_tokens"], 12);
    }

    #[tokio::test]
    async fn missing_state_errors_or_early_eof_cannot_pass_as_replies() {
        assert!(simulate(vec![done(None)]).await.is_err());
        assert!(simulate(vec![done(Some("invalid".into()))]).await.is_err());
        assert!(simulate(vec![]).await.is_err());
        assert_eq!(
            simulate(vec![InferenceEvent::Error("failed".into())]).await,
            Err("failed".into())
        );
    }
}
