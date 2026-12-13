"""Build an isolated Chinese hard-negative route-head candidate.

The candidate is never copied to production. It uses the frozen G1N hidden
features and a small, deterministic Chinese boundary set to test whether the
current route training distribution is the limiting factor.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

from build_rwkv_intent_features import prompt
from train_route_heads import LABELS1, LABELS2, fit, load_features, load_rows

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "scripts" / "jev" / "data" / "route"
CACHE = ROOT / ".ai00-x-dev" / "eval" / "m0-a09d3298" / "route-aligned"
MODEL = ROOT / ".ai00-x-dev" / "models" / "rwkv" / "rwkv-3B-int8.st"
VOCAB = MODEL.with_name("vocab.json")
EXTRACTOR = ROOT.parent / "rwkv-rsv" / "target" / "release" / "examples" / "extract_router_features.exe"
OUT = ROOT / ".ai00-x-dev" / "models" / "jev" / "candidates" / "route-zh-hardneg-v1"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def examples() -> list[dict]:
    rows: list[dict] = []
    topics = "云贵植物园 城市水务展 社区食堂 旧书交换会 海岛生态课 手工纸艺馆 夜市摊位 乡村诊所".split()
    chat = [
        "请解释一下{t}的基本原理", "{t}这个说法具体是什么意思", "举个{t}相关的简单例子",
        "我只想了解{t}，不用替我执行", "为什么{t}会出现这种情况", "帮我把{t}翻译成英文",
        "从常识角度聊聊{t}", "{t}通常有哪些注意事项",
    ]
    search = [
        "查询{t}本月开放时间", "查一下{t}的联系电话", "搜一搜{t}最近的公告",
        "看看{t}今天还有没有名额", "帮我查{t}的最新票价", "搜索{t}现在的预约情况",
        "查询{t}附近的公交线路", "帮我找{t}官网的通知",
    ]
    delegate = [
        "从零制定一份{t}执行方案", "请新建任务整理{t}的调研报告",
        "制作一份{t}预算明细表", "帮我起草{t}的宣传手册",
        "独立做一套{t}培训课件", "把{t}整理成可交付的文档",
    ]
    followup = [
        "把刚才的{t}方案再补一节风险", "继续完善之前的{t}报告",
        "在现有{t}文稿上增加一个例子", "把上次的{t}清单改成表格",
        "沿用当前{t}计划，调整交付日期", "原来的{t}结尾再精简一些",
    ]
    projects = ["列出我现有的{t}项目", "查看{t}项目的当前状态", "有哪些{t}项目还在进行"]
    tasks = ["显示{t}项目下的任务", "查询{t}相关的未完成任务", "看看{t}任务目前排到哪了"]
    for label, patterns in (("chat", chat), ("tool", search), ("workbench", delegate),
                            ("workbench", followup), ("workbench", projects), ("workbench", tasks)):
        for topic in topics:
            for pattern in patterns:
                text = pattern.format(t=topic)
                old = {"chat": "qa", "tool": "tool", "workbench": "delegate"}[label]
                if pattern in followup:
                    old = "followup"
                elif pattern in projects:
                    old = "projects"
                elif pattern in tasks:
                    old = "tasks"
                rows.append({"id": f"hardneg-{len(rows):04d}", "text": text, "label": label,
                             "old_label": old, "locale": "zh-CN", "group": f"hardneg-{old}"})
    return rows


def main() -> None:
    train_rows = load_rows(DATA / "route-train-v1.jsonl")
    extra = examples()
    source = OUT / "hardneg.jsonl"
    prompts = OUT / "hardneg-prompts.jsonl"
    features = OUT / "hardneg.features.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in extra), encoding="utf8")
    prompts.write_text("".join(json.dumps({"text": prompt({"text": r["text"]}, "spec-base-seedq"),
                                               "tier": LABELS1.index(r["label"])}) + "\n" for r in extra), encoding="utf8")
    env = dict(os.environ, DATA=str(prompts), OUT=str(features), MODEL_PATH=str(MODEL),
               VOCAB_JSON=str(VOCAB), MAX_TOKENS="512", BATCH="16")
    subprocess.run([str(EXTRACTOR)], cwd=ROOT, env=env, check=True)
    xtr, _ = load_features(CACHE / "route-train-v1.features.jsonl", len(train_rows))
    xextra, _ = load_features(OUT / "hardneg.features.jsonl", len(extra))
    rows = train_rows + extra
    x = torch.cat((xtr, xextra))
    y = torch.tensor([LABELS1.index(r["label"]) for r in rows])
    route = fit(x, y, LABELS1)
    mask = torch.tensor([r["label"] == "workbench" and r["old_label"] in LABELS2 for r in rows])
    wb_rows = [r for r in rows if r["label"] == "workbench" and r["old_label"] in LABELS2]
    wb = fit(x[mask], torch.tensor([LABELS2.index(r["old_label"]) for r in wb_rows]), LABELS2)
    files = {}
    for name, head in (("route", route), ("workbench", wb)):
        path = OUT / f"island-{name}-head.json"
        path.write_text(json.dumps(head, allow_nan=False), encoding="utf8")
        files[path.name] = digest(path)
    (OUT / "manifest.json").write_text(json.dumps({"files": files, "locale": "baseline",
        "enabled": False, "source": "hardneg-v1", "model_sha256": digest(MODEL),
        "vocab_sha256": digest(VOCAB), "train_count": len(rows)}, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"extra": len(extra), "train": len(rows), "workbench": len(wb_rows), "out": str(OUT)}))


if __name__ == "__main__":
    main()
