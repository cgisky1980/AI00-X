"""Compare the native Rust Jev trace against the PyTorch reference.

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/compare_trace.py \
      --ref .ai00-x-dev/jev/ref/noul-reference --trace .ai00-x-dev/jev/trace/noul-reference
"""
import argparse
import json
from pathlib import Path

import numpy as np


def read_floats(path, shape=None):
    values = np.fromfile(path, dtype=np.float32)
    return values.reshape(shape) if shape else values


def stats(name, expected, actual):
    expected = np.asarray(expected, dtype=np.float64).reshape(-1)
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    if expected.shape != actual.shape:
        print(f"{name}: SHAPE MISMATCH {expected.shape} vs {actual.shape}")
        return
    difference = np.abs(expected - actual)
    denominator = np.linalg.norm(expected) * np.linalg.norm(actual)
    cosine = float(np.dot(expected, actual) / denominator) if denominator else 1.0
    print(f"{name}: n={expected.size} max_abs={difference.max():.6g} "
          f"mean_abs={difference.mean():.6g} cosine={cosine:.8f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    args = parser.parse_args()

    reference = json.loads((args.ref / "meta.json").read_text())
    trace = json.loads((args.trace / "decision.json").read_text())
    ids = json.loads((args.trace / "ids.json").read_text())

    mel = read_floats(args.ref / "mel.bin", (reference["mel_frames"], 128))
    native_mel = read_floats(args.trace / "mel.bin", (trace.get("mel_frames", reference["mel_frames"]), 128))
    stats("mel", mel, native_mel)

    embeddings = read_floats(
        args.ref / "audio_embeddings.bin",
        (reference["audio_tokens"], 1024),
    )
    native_embeddings = read_floats(
        args.trace / "audio_embeddings.bin",
        (trace["audio_tokens"], 1024),
    )
    stats("audio_embeddings", embeddings, native_embeddings)

    expected_ids = json.loads((args.ref / "input_ids.json").read_text())
    begin = reference["feature_beg"][0]
    count = reference["token_count"][0]
    prefix = expected_ids[:begin]
    suffix = expected_ids[begin + count:]
    if prefix != ids["prefix"]:
        print(f"prefix ids: MISMATCH ref={prefix} native={ids['prefix']}")
    else:
        print(f"prefix ids: ok ({len(prefix)} tokens)")
    if suffix != ids["suffix"]:
        print(f"suffix ids: MISMATCH ref={suffix} native={ids['suffix']}")
    else:
        print(f"suffix ids: ok ({len(suffix)} tokens)")

    decision = np.load(args.ref / "decision.npz")
    choice = decision["choice_logits"].astype(np.float32)
    bias = decision["choice_bias"].astype(np.float32)
    raw = (choice - bias)[:5]
    stats("choice_logits(raw)", raw, np.asarray(trace["logits"], dtype=np.float32)[:5])
    stats("probabilities", decision["probabilities"][:5], np.asarray(trace["probabilities"], dtype=np.float32))


if __name__ == "__main__":
    main()
