//! Run fixed chat requests through the desktop inference pool in an isolated process.
use ai00_x_desktop_lib::rwkv_llm::{self, InferenceEvent, StateMode};
use serde_json::{json, Value};
use std::io::{BufRead, Write};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let data = std::fs::File::open(args.next().ok_or("missing questions file")?)?;
    let mut out = std::fs::File::create_new(args.next().ok_or("missing new output file")?)?;
    let model = std::env::var("MODEL_PATH")?;
    let vocab = std::env::var("VOCAB_JSON")?;
    std::env::var("AI00_X_RWKV_STATES_DIR")?;
    rwkv_llm::init_engine_internal(None, Some(model), Some(vocab)).await?;
    for line in std::io::BufReader::new(data).lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let start = std::time::Instant::now();
        let mut rx = rwkv_llm::pool_infer(
            row["prompt"].as_str().ok_or("missing prompt")?.to_owned(),
            512,
            0.95,
            50,
            0.0,
            0.5,
            0.99654026,
            Some(
                ["\n\n", "\n\nUser:", "\nUser:", "</tool_call>"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            ),
            None,
            false,
            false,
            String::new(),
            Some(StateMode::Chat),
        )
        .await?;
        loop {
            match rx.recv().await.ok_or("missing Done event")? {
                InferenceEvent::Done {
                    text,
                    state_sha256,
                    state_mode,
                    stop_sequence,
                    output_tokens,
                    ..
                } => {
                    if state_mode != Some(StateMode::Chat) || state_sha256.is_none() {
                        return Err("missing chat state fingerprint".into());
                    }
                    writeln!(
                        out,
                        "{}",
                        json!({"id":row["id"],"text":text,"sha":state_sha256,
                        "stop":stop_sequence,"tokens":output_tokens,"elapsed_ms":start.elapsed().as_millis()})
                    )?;
                    break;
                }
                InferenceEvent::Error(e) => return Err(e.into()),
                InferenceEvent::Token(_) => {}
            }
        }
    }
    Ok(())
}
