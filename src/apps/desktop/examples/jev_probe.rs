//! Dev-only Jev native alignment and batch-evaluation probe.
//!
//! Single WAV:
//!   jev_probe --wav audio.wav --out trace-dir --text text.gguf --audio audio.safetensors
//! Batch manifest:
//!   jev_probe --manifest eval/manifest.json --variants clean --out predictions.json
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

use ai00_x_desktop_lib::jev;
use serde_json::json;

fn main() {
    let mut wav = None;
    let mut out = None;
    let mut text = None;
    let mut audio = None;
    let mut head = None;
    let mut manifest = None;
    let mut variants = None;
    let mut limit = None;
    let mut dump_hidden = None;
    let mut gpu_layers = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--wav" => wav = args.next().map(PathBuf::from),
            "--out" => out = args.next().map(PathBuf::from),
            "--text" => text = args.next(),
            "--audio" => audio = args.next(),
            "--head" => head = args.next(),
            "--manifest" => manifest = args.next().map(PathBuf::from),
            "--variants" => variants = args.next(),
            "--limit" => limit = args.next().and_then(|value| value.parse().ok()),
            "--dump-hidden" => dump_hidden = args.next().map(PathBuf::from),
            "--gpu-layers" => gpu_layers = args.next(),
            other => panic!("unknown argument: {}", other),
        }
    }
    if let Some(text) = text {
        std::env::set_var("AI00_X_JEV_TEXT_MODEL", text);
    }
    if let Some(audio) = audio {
        std::env::set_var("AI00_X_JEV_AUDIO_MODEL", audio);
    }
    if let Some(head) = head {
        std::env::set_var("AI00_X_JEV_INTENT_HEAD", head);
    }
    if let Some(layers) = gpu_layers {
        std::env::set_var("AI00_X_JEV_GPU_LAYERS", layers);
    }
    if let Some(manifest) = manifest {
        run_manifest(
            &manifest,
            out.as_deref(),
            variants.as_deref(),
            limit,
            dump_hidden.as_deref(),
        );
        return;
    }

    let wav = wav.expect("--wav is required");
    let out = out.expect("--out is required");
    std::fs::create_dir_all(&out).expect("create output dir");

    let samples = jev::read_wav_16k(&wav).expect("read WAV");
    println!(
        "samples: {} ({:.2}s)",
        samples.len(),
        samples.len() as f32 / 16000.0
    );
    let trace = jev::debug_trace(jev::DEFAULT_QUESTION, &jev::DEFAULT_CRITERIA, &samples)
        .expect("jev debug trace");

    std::fs::write(out.join("mel.bin"), floats(&trace.mel)).expect("write mel");
    std::fs::write(
        out.join("audio_embeddings.bin"),
        floats(&trace.audio_embeddings),
    )
    .expect("write audio embeddings");
    std::fs::write(
        out.join("ids.json"),
        json!({ "prefix": trace.prefix_ids, "suffix": trace.suffix_ids }).to_string(),
    )
    .expect("write ids");
    std::fs::write(
        out.join("decision.json"),
        json!({
            "audio_tokens": trace.audio_tokens,
            "mel_frames": trace.mel_frames,
            "logits": trace.logits,
            "probabilities": trace.probabilities,
            "latency_ms": trace.latency_ms,
        })
        .to_string(),
    )
    .expect("write decision");
    println!(
        "audio_tokens={} prefix={} suffix={} latency_ms={}",
        trace.audio_tokens,
        trace.prefix_ids.len(),
        trace.suffix_ids.len(),
        trace.latency_ms
    );
}

fn run_manifest(
    manifest: &std::path::Path,
    out: Option<&std::path::Path>,
    variants: Option<&str>,
    limit: Option<usize>,
    dump_hidden: Option<&std::path::Path>,
) {
    let out = out.expect("--out is required with --manifest");
    let filter: Option<HashSet<String>> =
        variants.map(|value| value.split(',').map(str::to_string).collect());
    let value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(manifest).expect("read manifest"))
            .expect("parse manifest");
    let items = value.as_array().expect("manifest must be an array");
    let mut records = Vec::new();
    let mut hidden_bytes = Vec::new();
    let mut hidden_index = Vec::new();
    let mut cold = true;
    for item in items.iter().take(limit.unwrap_or(usize::MAX)) {
        if let Some(filter) = &filter {
            if !item["variant"]
                .as_str()
                .is_some_and(|value| filter.contains(value))
            {
                continue;
            }
        }
        let path = item["path"].as_str().expect("manifest path");
        let samples = match jev::read_wav_16k(std::path::Path::new(path)) {
            Ok(samples) => samples,
            Err(error) => {
                records.push(json!({ "id": item["id"], "error": error, "cold": cold }));
                cold = false;
                continue;
            }
        };
        let started = Instant::now();
        let guess = jev::classify_with(jev::DEFAULT_QUESTION, &jev::DEFAULT_CRITERIA, &samples);
        let wall_ms = started.elapsed().as_millis() as u64;
        match guess {
            Ok(guess) => {
                if dump_hidden.is_some() {
                    if let Ok(hidden) = jev::last_hidden() {
                        for value in &hidden {
                            hidden_bytes.extend_from_slice(&value.to_le_bytes());
                        }
                        hidden_index.push(json!({
                            "id": item["id"],
                            "label": item["label"],
                            "text": item["text"],
                            "voice": item["voice"],
                            "variant": item["variant"],
                        }));
                    }
                }
                records.push(json!({
                    "id": item["id"],
                    "label": item["label"],
                    "text": item["text"],
                    "voice": item["voice"],
                    "variant": item["variant"],
                    "tags": item["tags"],
                    "prediction": guess.label,
                    "probabilities": guess.probabilities,
                    "latency_ms": guess.latency_ms,
                    "wall_ms": wall_ms,
                    "cold": cold,
                }))
            }
            Err(error) => records.push(json!({
                "id": item["id"],
                "label": item["label"],
                "error": error,
                "wall_ms": wall_ms,
                "cold": cold,
            })),
        }
        cold = false;
    }
    std::fs::write(
        out,
        serde_json::to_string_pretty(&records).expect("serialize"),
    )
    .expect("write predictions");
    if let Some(path) = dump_hidden {
        std::fs::write(path, &hidden_bytes).expect("write hidden states");
        std::fs::write(
            path.with_extension("json"),
            serde_json::to_string_pretty(&hidden_index).expect("serialize hidden index"),
        )
        .expect("write hidden index");
        println!(
            "wrote {} hidden states to {}",
            hidden_index.len(),
            path.display()
        );
    }
    println!("wrote {} records to {}", records.len(), out.display());
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
