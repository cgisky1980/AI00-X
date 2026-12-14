"""Screen new heads with the desktop hidden cache, without using the GPU.

uv run scripts/jev/preview_native.py --run <native-run> --heads <candidate>

This never creates installable evidence. A release still requires a fresh
check_native.py run on the exact package and dispatcher being released.
"""
import argparse
import json
import math
from pathlib import Path

from audit_route_features import digest
from check_native import LIMIT, corpus, runtime_sources
from evaluate_dispatch import check, lines, load_candidates, read, replay
from pack_release import require_pass
from semantic_features import FEATURE, HIDDEN_DIM, MODEL_SHA, VOCAB_SHA


def native_features(root, overrides):
    meta = read(root / "summary.json")
    check(meta["count"] == 930 and meta["failed"] == [] and meta["max_probability_error"] <= LIMIT,
          "incomplete or inconsistent desktop run")
    check(meta["model_sha256"] == MODEL_SHA and meta["vocab_sha256"] == VOCAB_SHA,
          "incompatible G1N backbone or vocabulary")
    for path, value in runtime_sources().items():
        if path.endswith(".rs"):
            check(value == meta["sources"][path], f"native code drift: {path}")
    for file, key in (("candidate.json", "manifest"), ("inputs.jsonl", "inputs"),
                      ("hidden.jsonl", "hidden"), ("native.jsonl", "results")):
        check(digest(root / file) == meta[key + "_sha256"], f"cache drift: {file}")
    candidate = read(root / "candidate.json")
    inputs, vectors, outputs = (lines(root / file) for file in ("inputs.jsonl", "hidden.jsonl", "native.jsonl"))
    check(len(inputs) == len(vectors) == len(outputs) == 930, "missing rows")
    features, offset = {}, 0
    for name in ("legacy", "jev"):
        features[name] = []
        for row in corpus(name):
            locale = row["effective_locale"]
            text = row["turns"][-1]["content"]
            req = dict(id=row["id"], text=text, locale=locale)
            check(inputs[offset] == outputs[offset]["input"] == req, f"out of order: {row['id']}")
            guess = outputs[offset]["guess"]
            # A locale without a semantic package runs the older single-sequence
            # kernel. Never score one of those vectors as a batch-kernel feature.
            enabled = ("semantic" if locale == "zh" else "fallback-semantic") in overrides
            check(guess.get("model_version") == (candidate["model_version"] if enabled else None)
                  and guess.get("feature_version") == (FEATURE if enabled else None),
                  f"locale or kernel changed: {row['id']}")
            hidden = vectors[offset]
            check(len(hidden) == HIDDEN_DIM and all(map(math.isfinite, hidden)), f"bad vector: {row['id']}")
            features[name].append(hidden)
            offset += 1
    return features


def preview(root, heads):
    overrides = load_candidates(heads)
    check("semantic" in overrides, "expected versioned semantic heads")
    vectors = native_features(root, overrides)
    reports = {}
    for name, features in vectors.items():
        reports[name], _ = replay(name, False, None, overrides, native_features=features)
        print(name, json.dumps({k: v for k, v in reports[name].items() if k != "groups"}, indent=2))
    baseline, _ = replay("legacy", True, None)
    require_pass(reports, baseline)
    print("Cached preview passed. A fresh native replay is required before packaging.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    preview(args.run, args.heads)
