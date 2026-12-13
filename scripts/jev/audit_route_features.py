"""Audit route labels, prompts and frozen G1N feature rows before retraining."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def prompt_text(value: str) -> str:
    payload = value.split("\n\nUser: ", 1)[1].rsplit("\n\nAssistant:", 1)[0]
    return json.loads(payload)["text"]


def make_prompts(stem: str, root: Path) -> None:
    data = rows(root / f"{stem}.jsonl")
    out = root / f"{stem}-prompts.aligned.jsonl"
    prefix = "System: Classify the user's request for the desktop assistant. Use any supplied context."
    out.write_text("".join(json.dumps({"text": f"{prefix}\n\nUser: {json.dumps(item['text'], ensure_ascii=False)}\n\nAssistant: {{\"label\": \"", "tier": 0}, ensure_ascii=False) + "\n" for item in data), encoding="utf8")
    print(f"{stem}: wrote {len(data)} aligned prompts to {out.name}")


def audit(stem: str, root: Path) -> None:
    data = rows(root / f"{stem}.jsonl")
    prompts = rows(root / f"{stem}-prompts.jsonl")
    features = rows(root / f"{stem}.features.jsonl")
    if len(data) != len(prompts) or len(data) != len(features):
        raise ValueError(f"{stem}: rows={len(data)} prompts={len(prompts)} features={len(features)}")
    for index, (item, prompt, feature) in enumerate(zip(data, prompts, features)):
        if feature.get("idx") != index:
            raise ValueError(f"{stem}: feature idx {feature.get('idx')} at row {index}")
        if prompt_text(prompt["text"]) != item["text"]:
            raise ValueError(f"{stem}: prompt text mismatch at row {index} ({item['id']})")
        if not isinstance(feature.get("tier"), int):
            raise ValueError(f"{stem}: invalid feature tier at row {index}")
    print(f"{stem}: {len(data)} rows aligned")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "data" / "route")
    parser.add_argument("--write-prompts", action="store_true")
    args = parser.parse_args()
    if args.write_prompts:
        make_prompts("route-train-v1", args.root)
        make_prompts("route-eval-v1", args.root)
    audit("route-eval-v1", args.root)


if __name__ == "__main__":
    main()
