"""Content-addressed G1N features. Labels never enter the prompt or the cache key."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess

from audit_route_features import CLIENT, EXTRACTOR, MODEL, VOCAB, digest, rows
from build_rwkv_intent_features import prompt
from multidim_scenarios import normalized

HERE = Path(__file__).resolve().parent
CACHE = CLIENT / ".ai00-x-dev/eval/jev-semantic"
MODEL_SHA = "576bde4ebe053a7a2a2e8979bf1295a4f477c73210c115f4a3da3e341ccfc785"
VOCAB_SHA = "d0240333485ed4e21265d76a1b053dd3837f56c6f86f3a11202c7452803a6ed0"
FEATURE = "spec-base-seedq"
LABELS = "qa search desktop navigate delegate projects tasks followup clarify cancel".split()


def write_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Cache drift: {path}")
    else:
        path.write_bytes(data)


def encode(items):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in items).encode()


def extract(texts, batch=16):
    if not texts or any(not t.strip() for t in texts):
        raise ValueError("Empty inputs")
    if digest(MODEL) != MODEL_SHA or digest(VOCAB) != VOCAB_SHA:
        raise ValueError("Expected M0 G1N INT8 backbone and vocabulary")
    inputs = encode(dict(text=prompt({"text": t}, FEATURE), tier=0) for t in texts)
    identity = dict(model_sha256=MODEL_SHA, vocab_sha256=VOCAB_SHA, batch=batch,
                    extractor_sha256=digest(EXTRACTOR), prompt_sha256=sha256(inputs).hexdigest(),
                    feature_version=FEATURE, max_tokens=512)
    key = sha256(encode([identity])).hexdigest()
    root = CACHE / key
    root.mkdir(parents=True, exist_ok=True)
    src, dest, manifest = root / "prompts.jsonl", root / "features.jsonl", root / "manifest.json"
    if dest.exists() and not src.exists():
        raise ValueError("Unverifiable features")
    write_once(src, inputs)
    if not manifest.exists():
        env = dict(os.environ, DATA=str(src), OUT=str(dest), MODEL_PATH=str(MODEL),
                   VOCAB_JSON=str(VOCAB), MAX_TOKENS="512", BATCH=str(batch))
        subprocess.run([str(EXTRACTOR)], cwd=CLIENT, env=env, check=True)
    identity.update(features_sha256=digest(dest), count=len(texts))
    features = sorted(rows(dest), key=lambda r: r["idx"])
    if len(features) != len(texts) or any(
        i != r["idx"] or r["tier"] != 0 or len(r["hidden"]) != 2560 or not all(map(math.isfinite, r["hidden"]))
        for i, r in enumerate(features)
    ):
        raise ValueError(f"Invalid features: {dest}")
    write_once(manifest, encode([identity]))
    return [r["hidden"] for r in features], identity


def reserved():
    """Only normalized input text is read to quarantine any accidental collisions."""
    return {normalized(r["turns"][-1]["content"])
            for path in (HERE / "benchmarks").glob("*.jsonl") for r in rows(path)}


def boundaries():
    for name in ("v3-boundaries", "v4-targeted"):
        for r in rows(HERE / f"data/island-intent-train-{name}.jsonl"):
            # V3 pairs identical turns with different task/material availability.
            # Host resolution owns the missing-context variant, not the text head.
            if name == "v3-boundaries" and r["label"] == "clarify":
                continue
            yield dict(text=r["text"], locale=r["locale"].split("-")[0], group=r["scenarioId"],
                       action="qa" if r["label"] == "vision" else r["label"])


def unique(samples, blocked):
    keep = {}
    for item in samples:
        key = normalized(item["text"])
        if key and key not in blocked:
            if item["action"] not in LABELS:
                raise ValueError(item["action"])
            if key in keep and keep[key]["action"] != item["action"]:
                raise ValueError(f"Conflicting targets for {item['text']}")
            keep.setdefault(key, item)
    return list(keep.values())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["boundaries", "fresh"])
    args = parser.parse_args()
    if args.source == "fresh":
        from zh_requests import examples
        data = examples()
    else:
        data = boundaries()
    selected = unique(data, reserved())
    print(args.source, len(selected), flush=True)
    print(extract([r["text"] for r in selected])[1])
