"""从 chat-polish 回放数据抽高质量助手回复，生成 8 类情绪训练/评测集。

只选「较好」的回复：
- 带且只带一种原生情绪标签（neutral/happy/concerned/curious/calm）；
- 去掉工具调用与标签后长度 6–100 字；
- 无复读片段（同一 6+ 字片段出现 3 次以上）、无 URL、无残留括号标签；
- 去重后按类分层切 85/15，稀有类不足时由合成集补足（见特征构建脚本）。

标签映射：calm/neutral→neutral、happy→happy、curious→curious、
concerned→concerned；关键词覆盖：抱歉/没能→sad、我查一下/稍等→thinking、
没想到/居然→surprised、太棒了/终于→excited。

用法：
  uv run --no-project python client/scripts/jev/build_island_emotion_real.py
"""

import json
import random
import re
from collections import defaultdict
from pathlib import Path

LABELS = ("neutral", "happy", "excited", "curious", "thinking", "concerned", "sad", "surprised")
BASE = {"calm": "neutral", "neutral": "neutral", "happy": "happy", "curious": "curious", "concerned": "concerned"}
OVERRIDES = (
    (re.compile(r"抱歉|对不起|没能|失败|无法|遗憾|没找到|不可用"), "sad"),
    (re.compile(r"我查一下|我看一下|稍等|查查"), "thinking"),
    (re.compile(r"没想到|居然|咦|奇怪"), "surprised"),
    (re.compile(r"太棒了|太好了|恭喜|终于|绝了"), "excited"),
)
TAG_RE = re.compile(r"\[(neutral|happy|concerned|curious|calm)\]")
TOOL_RE = re.compile(r"<tool_call\b[\s\S]*?(?:</tool_call>|$)")
URL_RE = re.compile(r"https?://|www\.")
REPEAT_RE = re.compile(r"(.{6,20}?)\1{2,}")
MAX_PER_CLASS = 300
SOURCES = (
    "chat-polish-v1-train.jsonl",
    "chat-polish-v6-train.jsonl",
    "chat-polish-v6b-train.jsonl",
    "chat-polish-v6c-train.jsonl",
)


def clean(text: str) -> str:
    text = TOOL_RE.sub("", text)
    text = TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def label_of(text: str, tag: str) -> str:
    for pattern, label in OVERRIDES:
        if pattern.search(text):
            return label
    return BASE[tag]


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    state = root / ".ai00-x-dev/rwkv-build/state-tune"
    buckets: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    stats = defaultdict(int)
    for name in SOURCES:
        path = state / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            for segment in json.loads(line).get("segments", []):
                if not segment.get("train"):
                    continue
                tags = TAG_RE.findall(segment["text"])
                if not tags or len(set(tags)) != 1:
                    stats["tag"] += 1
                    continue
                text = clean(segment["text"])
                if not (6 <= len(text) <= 100):
                    stats["length"] += 1
                    continue
                if URL_RE.search(text) or "[" in text or "]" in text:
                    stats["residue"] += 1
                    continue
                if REPEAT_RE.search(text):
                    stats["repeat"] += 1
                    continue
                if text in seen:
                    stats["dupe"] += 1
                    continue
                seen.add(text)
                buckets[label_of(text, tags[0])].append(text)

    rng = random.Random(42)
    train_rows, eval_rows = [], []
    for label in LABELS:
        texts = buckets.get(label, [])
        rng.shuffle(texts)
        texts = texts[:MAX_PER_CLASS]
        cut = round(len(texts) * 0.15) if len(texts) >= 20 else 0
        for index, text in enumerate(texts[cut:], start=1):
            train_rows.append({"id": f"real-{label}-{index:03d}", "label": label, "text": text, "source": "real"})
        for index, text in enumerate(texts[:cut], start=1):
            eval_rows.append({"id": f"real-eval-{label}-{index:03d}", "label": label, "text": text, "source": "real"})

    out = Path(__file__).resolve().parent / "data"
    for split, rows in (("train", train_rows), ("eval", eval_rows)):
        path = out / f"island-emotion-real-{split}-v1.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        counts = {label: sum(1 for row in rows if row["label"] == label) for label in LABELS}
        print(split, len(rows), counts)
    print("filtered:", dict(stats))


if __name__ == "__main__":
    main()
