use ai00_x_desktop_lib::{jev, rwkv_llm};
use serde_json::{json, Value};
use std::io::{BufRead, Write};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = std::fs::File::open(args.next().ok_or("missing corpus")?)?;
    let mut out = std::fs::File::create_new(args.next().ok_or("missing output")?)?;
    rwkv_llm::init_engine_internal(
        None,
        Some(std::env::var("MODEL_PATH")?),
        Some(std::env::var("VOCAB_JSON")?),
    )
    .await?;
    for line in std::io::BufReader::new(input).lines() {
        let line = line?;
        let value: Value = serde_json::from_str(&line)?;
        let guess = jev::classify_island(&line).await?;
        writeln!(out, "{}", json!({"input": value,"guess":guess}))?;
    }
    Ok(())
}
