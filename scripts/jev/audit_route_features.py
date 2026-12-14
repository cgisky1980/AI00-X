"""Rebuild route features in isolation and verify label, prompt and cache identity."""
import argparse
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import subprocess

from build_rwkv_intent_features import prompt

HERE = Path(__file__).resolve().parent
CLIENT = HERE.parents[1]
DATA = HERE / "data/route"
from jev_backbone import (BACKBONE, HIDDEN_DIM, MODEL, MODEL_SHA, ROUTE_CACHE,
                          VOCAB, VOCAB_SHA)

CACHE = ROUTE_CACHE
BASELINE = CACHE / "manifest.json" if BACKBONE == "01b" else CACHE.parent / "manifest.json"
EXTRACTOR = CLIENT.parent / "rwkv-rsv/target/release/examples/extract_router_features.exe"
LABELS = ["chat", "tool", "action", "workbench"]
STEMS = ("route-train-v1", "route-eval-v1")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def expected(item):
    return dict(text=prompt({"text": item["text"]}, "spec-base-seedq"), tier=LABELS.index(item["label"]))


def audit(stem, source, cache, features=True):
    data = list(rows(source / f"{stem}.jsonl"))
    inputs = list(rows(cache / f"{stem}-prompts.jsonl"))
    if not data or len(data) != len(inputs) or len({x["id"] for x in data}) != len(data):
        raise ValueError(f"{stem}: rows={len(data)} prompts={len(inputs)} or duplicate IDs")
    for i, (item, p) in enumerate(zip(data, inputs)):
        if p != expected(item) or type(p["tier"]) is not int:
            raise ValueError(f"{stem}: prompt or label drift at {i}")
    if features:
        seen = set()
        for f in rows(cache / f"{stem}.features.jsonl"):
            i = f["idx"]
            if type(i) is not int or i in seen or not 0 <= i < len(data):
                raise ValueError(f"{stem}: invalid feature index {i}")
            if type(f["tier"]) is not int or f["tier"] != inputs[i]["tier"]:
                raise ValueError(f"{stem}: feature label drift at {i}")
            if len(f["hidden"]) != HIDDEN_DIM or not all(map(math.isfinite, f["hidden"])):
                raise ValueError(f"{stem}: invalid hidden at {i}")
            seen.add(i)
        if len(seen) != len(data):
            raise ValueError(f"{stem}: incomplete features")
    print(stem, len(data), "prompts + features" if features else "prompts only", flush=True)


def prepare(stem, source, cache, extract):
    cache.mkdir(parents=True, exist_ok=True)
    inputs = cache / f"{stem}-prompts.jsonl"
    features = cache / f"{stem}.features.jsonl"
    if not inputs.exists():
        with inputs.open("x", encoding="utf8", newline="\n") as f:
            for item in rows(source / f"{stem}.jsonl"):
                print(json.dumps(expected(item), ensure_ascii=False), file=f)
    audit(stem, source, cache, False)
    if not extract:
        return
    if features.exists():
        raise ValueError(f"Use a new cache for extraction: {features}")
    env = dict(os.environ, DATA=str(inputs), OUT=str(features), MODEL_PATH=str(MODEL),
               VOCAB_JSON=str(VOCAB), MAX_TOKENS="512", BATCH="16")
    subprocess.run([str(EXTRACTOR)], cwd=CLIENT, env=env, check=True)


def identity(source, cache):
    files = [MODEL, VOCAB, EXTRACTOR]
    for stem in STEMS:
        files.extend([source / f"{stem}.jsonl", cache / f"{stem}-prompts.jsonl"])
    return {p.name: digest(p) for p in files}


def verify(source, cache, create=False):
    hashes = identity(source, cache)
    if not create:
        baseline = json.loads(BASELINE.read_text(encoding="utf-8-sig"))
        # 3B 基线是 m0 的 {"files":[...]} 格式；0.1B 缓存清单是平铺的
        # name→sha256（模型/词表哈希在下方的完整比对里校验）。
        if "files" in baseline:
            for p in (MODEL, VOCAB):
                entry = next(f for f in baseline["files"] if f["path"] == p.relative_to(CLIENT).as_posix())
                if hashes[p.name] != entry["sha256"].lower():
                    raise ValueError(f"Unexpected backbone or vocab: {p.name}")
    for stem in STEMS:
        audit(stem, source, cache)
        features = cache / f"{stem}.features.jsonl"
        hashes[features.name] = digest(features)
    manifest = cache / "manifest.json"
    if create:
        with manifest.open("x", encoding="utf8") as f:
            json.dump(hashes, f, indent=2)
    elif hashes != json.loads(manifest.read_text(encoding="utf8")):
        raise ValueError("Route feature manifest mismatch")
    return hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=CACHE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-prompts", action="store_true")
    mode.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    cache = args.cache.resolve()
    if args.write_prompts or args.extract:
        for stem in STEMS:
            prepare(stem, args.root, cache, args.extract)
        if not args.extract:
            return
    verify(args.root, cache, args.extract)


if __name__ == "__main__":
    main()
