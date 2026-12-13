# -*- coding: utf-8 -*-
"""两级 JEV 路由数据：JEV-1（chat/tool/action/workbench）+ JEV-2（delegate/projects/tasks）。

用法：
  uv run --no-project python client/scripts/jev/build_route_heads_data.py --clarify chat

`--clarify` 决定旧九类里 clarify（缺信息）归哪一类：
  chat / workbench / tool（tool 只收 web_search 检索样本，不再混入动作式追问）。

输入：
  - data/island-intent-train-v1.jsonl + v2（九类，zh/en/ja 各 808）
  - v9/mix/train-tool-v2.jsonl（工具 state 的 web_search 用户原话）
  - v9/mix/train-mix-v9-zh-v6.jsonl / en-v6（真实聊天轮，作为 chat 负样本）
  - client/test/island-intent-eval-v1.jsonl（270 条九类评测）

输出（data/route/）：
  route-train-v1.jsonl / route-eval-v1.jsonl
  workbench-train-v1.jsonl / workbench-eval-v1.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA / "route"
V9 = Path(r"c:\work\ai00-x-dev\.ai00-x-dev\rwkv-build\state-tune\v9\mix")
TOOL = V9 / "train-tool-v2.jsonl"
CHAT_V6 = [V9 / "train-mix-v9-zh-v6.jsonl", V9 / "train-mix-v9-en-v6.jsonl"]
EVAL = Path(r"c:\work\ai00-x-dev\client\test\island-intent-eval-v1.jsonl")
MAP = {
    "qa": "chat", "vision": "chat",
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


def label_of(old: str, clarify: str) -> str | None:
    if old == "clarify":
        return clarify
    return MAP.get(old)


def chat_rows_from_v6(rng: random.Random, limits: tuple[int, int]) -> list[dict]:
    out = []
    for path, limit in zip(CHAT_V6, limits):
        pool = []
        for r in read(path):
            prefix, target = r["segments"][0]["text"], r["segments"][1]["text"]
            if "```tool_back" in prefix or "<tool_call>" in target or "<ask_user" in target:
                continue
            text = utterance(prefix)
            if len(text) >= 2:
                pool.append(text)
        for text in rng.sample(pool, min(limit, len(pool))):
            out.append({"id": f"chatv6-{len(out):04d}", "text": text, "label": "chat",
                        "old_label": "qa", "group": path.stem, "locale": "",
                        "source": "chat-v6"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clarify", choices=["chat", "workbench", "tool"], default="chat")
    ap.add_argument("--chat-zh", type=int, default=800)
    ap.add_argument("--chat-en", type=int, default=400)
    args = ap.parse_args()
    rng = random.Random(SEED)

    rows = read(DATA / "island-intent-train-v1.jsonl") + read(DATA / "island-intent-train-v2-augmentation.jsonl")
    train = []
    for r in rows:
        label = label_of(r["label"], args.clarify)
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
        if payload["name"] != "web_search":
            continue
        text = utterance(r["segments"][0]["text"])
        if text:
            tool_rows.append({"text": text, "source": r["source"]})

    rng.shuffle(tool_rows)
    eval_tool = tool_rows[:60]
    train_tool = tool_rows[60:460]
    for i, item in enumerate(train_tool):
        train.append({"id": f"tool-train-{i:03d}", "text": item["text"], "label": "tool",
                      "old_label": "tool", "group": "tool-v8", "locale": "", "source": item["source"]})
    train += chat_rows_from_v6(rng, (args.chat_zh, args.chat_en))

    eval_rows = []
    for r in read(EVAL):
        label = label_of(r["kind"], args.clarify)
        if not label:
            continue
        eval_rows.append({"id": r["id"], "text": r["text"], "label": label,
                          "old_label": r["kind"], "group": r["kind"], "locale": "", "source": "eval-270"})
    for i, item in enumerate(eval_tool):
        eval_rows.append({"id": f"tool-eval-{i:02d}", "text": item["text"], "label": "tool",
                          "old_label": "tool", "group": "tool-search", "locale": "", "source": "tool-holdout"})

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
        "clarify": args.clarify,
        "route_train": len(train), "route_train_labels": counts(train),
        "route_eval": len(eval_rows), "route_eval_labels": counts(eval_rows),
        "workbench_train": len(wb_train), "workbench_eval": len(wb_eval),
        "tool_pool": len(tool_rows), "chat_v6": sum(1 for r in train if r["source"] == "chat-v6"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
