# -*- coding: utf-8 -*-
"""两级 JEV 路由数据：JEV-1（chat/tool/action/workbench）+ JEV-2（delegate/projects/tasks）。

用法：
  uv run --no-project python client/scripts/jev/build_route_heads_data.py

输入：
  - data/island-intent-train-v1.jsonl + v2（九类，zh/en/ja 各 808）
  - v9/mix/train-tool-v2.jsonl（工具 state 真实搜索/追问，抽取用户原话）
  - client/test/island-intent-eval-v1.jsonl（270 条九类评测）

输出（data/route/）：
  route-train-v1.jsonl / route-eval-v1.jsonl
  workbench-train-v1.jsonl / workbench-eval-v1.jsonl
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA / "route"
TOOL = Path(r"c:\work\ai00-x-dev\.ai00-x-dev\rwkv-build\state-tune\v9\mix\train-tool-v2.jsonl")
EVAL = Path(r"c:\work\ai00-x-dev\client\test\island-intent-eval-v1.jsonl")
MAP = {
    "qa": "chat", "vision": "chat",
    "clarify": "tool",
    "navigate": "action", "desktop": "action",
    "delegate": "workbench", "followup": "workbench", "projects": "workbench", "tasks": "workbench",
}
WORKBENCH = {"delegate", "projects", "tasks"}
SEED = 20261213


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def utterance(prefix: str) -> str:
    tail = prefix.split("\n</context>\n")[-1]
    return tail.split("\n\nAssistant:")[0].strip()


def main() -> int:
    rows = read(DATA / "island-intent-train-v1.jsonl") + read(DATA / "island-intent-train-v2-augmentation.jsonl")
    train = []
    for r in rows:
        label = MAP.get(r["label"])
        if not label:
            continue
        train.append({"id": r["id"], "text": r["text"], "label": label,
                      "old_label": r["label"],
                      "group": r.get("scenarioId", r["id"]), "locale": r.get("locale", ""),
                      "source": "intent-v1v2"})

    tool_rows = []
    for r in read(TOOL):
        target = r["segments"][1]["text"]
        payload = json.loads(target[len("```json\n"):-len("\n```")])
        text = utterance(r["segments"][0]["text"])
        if text:
            tool_rows.append({"text": text, "kind": payload["name"], "source": r["source"]})

    rng = random.Random(SEED)
    by_kind = {kind: [x for x in tool_rows if x["kind"] == kind] for kind in ("web_search", "ask_user")}
    for pool in by_kind.values():
        rng.shuffle(pool)
    eval_tool = by_kind["web_search"][:30] + by_kind["ask_user"][:30]
    rest = {kind: pool[30:] for kind, pool in by_kind.items()}
    train_tool = rest["web_search"][:400] + rest["ask_user"][:300]
    for i, item in enumerate(train_tool):
        train.append({"id": f"tool-train-{i:03d}", "text": item["text"], "label": "tool",
                      "old_label": "tool",
                      "group": f"tool-{item['source']}", "locale": "", "source": item["source"]})

    e = read(EVAL)
    eval_rows = []
    for r in e:
        label = MAP.get(r["kind"])
        if not label:
            continue
        eval_rows.append({"id": r["id"], "text": r["text"], "label": label,
                          "old_label": r["kind"],
                          "group": r["kind"], "locale": "", "source": "eval-270"})
    for i, item in enumerate(eval_tool):
        eval_rows.append({"id": f"tool-eval-{i:02d}", "text": item["text"], "label": "tool",
                          "old_label": "tool",
                          "group": f"tool-{item['kind']}", "locale": "", "source": "tool-holdout"})

    eval_texts = {r["text"] for r in eval_rows}
    train = [r for r in train if r["text"] not in eval_texts]
    seen = set()
    unique = []
    for r in train:
        key = (r["text"], r["label"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)
    train = unique
    rng.shuffle(train)
    rng.shuffle(eval_rows)

    OUT.mkdir(parents=True, exist_ok=True)
    out_train = OUT / "route-train-v1.jsonl"
    out_eval = OUT / "route-eval-v1.jsonl"
    out_train.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n", encoding="utf-8")
    out_eval.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")

    wb_train = [r for r in train if r["label"] == "workbench" and r["old_label"] in WORKBENCH]
    wb_eval = [r for r in eval_rows if r["label"] == "workbench" and r["old_label"] in WORKBENCH]
    (OUT / "workbench-train-v1.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in wb_train) + "\n", encoding="utf-8")
    (OUT / "workbench-eval-v1.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in wb_eval) + "\n", encoding="utf-8")

    def counts(rows):
        return dict(Counter(r["label"] for r in rows))

    print(json.dumps({
        "route_train": len(train), "route_train_labels": counts(train),
        "route_eval": len(eval_rows), "route_eval_labels": counts(eval_rows),
        "workbench_train": len(wb_train), "workbench_eval": len(wb_eval),
        "eval_tool": {k: len(v) for k, v in by_kind.items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
