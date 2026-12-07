//! Evaluate a frozen linear head using the desktop GGUF backend.
use ai00_x_desktop_lib::jev::text::{predict, Classifier, LinearHead};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead},
    path::Path,
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    std::env::set_var(
        "AI00_X_JEV_TEXT_MODEL",
        args.next().ok_or("Missing GGUF path")?,
    );
    let weights = args.next().ok_or("Missing head path")?;
    let classifier: Classifier = serde_json::from_value(json!(args
        .next()
        .ok_or("Missing classifier")?
        .to_string_lossy()))?;
    let head = LinearHead::load(classifier, Path::new(&weights))?;
    for line in io::stdin().lock().lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let payload = row["payload"].as_str().ok_or("Missing payload")?;
        let started = Instant::now();
        let guess = predict(&head, payload)?;
        println!(
            "{}",
            json!({
                "id": row["id"], "expected": row["expected"], "label": guess.label,
                "confidence": guess.probabilities[&guess.label], "ms": started.elapsed().as_secs_f64() * 1000.0,
            })
        );
    }
    Ok(())
}
