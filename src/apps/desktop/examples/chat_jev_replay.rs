//! Replay current turns through the desktop G1N pool and the installed JEV heads.
//! Input is JSONL with either `text` or `turns`, and an optional UI `locale`.
//! The UI locale selects the heads and is never included in the hidden-state prompt.
//! Pass a third output path to save the exact same forward pass for offline checks.
use ai00_x_desktop_lib::{jev, rwkv_llm};
use serde_json::{json, Value};
use std::io::{BufRead, Write};

fn request(row: &Value) -> Result<(String, Option<&str>), &'static str> {
    let text = row
        .get("text")
        .or_else(|| row.get("turns")?.as_array()?.last()?.get("content"))
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .ok_or("missing current user text")?;
    let locale = row
        .get("effective_locale")
        .or_else(|| row.get("locale"))
        .and_then(Value::as_str);
    Ok((json!({ "text": text }).to_string(), locale))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = std::fs::File::open(args.next().ok_or("missing corpus")?)?;
    let mut out = std::fs::File::create_new(args.next().ok_or("missing output")?)?;
    let mut features = args.next().map(std::fs::File::create_new).transpose()?;
    rwkv_llm::init_engine_internal(
        None,
        Some(std::env::var("MODEL_PATH")?),
        Some(std::env::var("VOCAB_JSON")?),
    )
    .await?;
    for line in std::io::BufReader::new(input).lines() {
        let line = line?;
        let value: Value = serde_json::from_str(&line)?;
        let (payload, locale) = request(&value)?;
        let (guess, hidden) = jev::classify_island_with_features(&payload, locale).await?;
        if let Some(file) = &mut features {
            writeln!(file, "{}", serde_json::to_string(&hidden)?)?;
        }
        writeln!(out, "{}", json!({"input": value,"guess":guess}))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_current_text_enters_the_prompt() {
        let row = json!({"locale":"zh-CN", "effective_locale":"en",
            "turns":[{"content":"previous"},{"content":"again"}],
            "context":{"tasks":["linked"]},"expected":{"action":"followup"}});
        let (payload, locale) = request(&row).unwrap();
        assert_eq!(payload, r#"{"text":"again"}"#);
        assert_eq!(locale, Some("en"));
        let raw = json!({"text":"问候"});
        assert_eq!(request(&raw).unwrap(), (raw.to_string(), None));
        assert!(request(&json!({"turns":[]})).is_err());
        assert!(request(&json!({"text":"  "})).is_err());
    }
}
