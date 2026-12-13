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
    args = parser.parse_args()
    audit("route-train-v1", args.root)
    audit("route-eval-v1", args.root)


if __name__ == "__main__":
    main()
