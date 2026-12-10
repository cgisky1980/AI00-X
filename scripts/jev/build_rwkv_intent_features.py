"""Build RWKV hidden-state extractor inputs for island-intent (Jev comparison).

Emits JSONL rows ``{"text": prompt, "tier": class_index}`` consumed by
``rwkv-rsv/examples/extract_router_features.rs``, plus ``labels.json`` sidecars
that keep the row order -> (id, expected label, scenario group) mapping.

Prompts include the first-round ad-hoc variants (``base``/``zh``/``labels``/
``bare``/``zh-cue``, kept as historical controls) and RWKV G1/G1x
spec-compliant variants (``spec-*``, validated with ``rwkv-pf``): plain chat,
instruction mode, and seeded generation points. The default set is ``spec-*``;
``spec-base-seedq`` is the current best prompt.

Usage (repo root):
  uv run --no-project rwkv-router/training/.venv/Scripts/python.exe \
      client/scripts/jev/build_rwkv_intent_features.py \
      --out client/.ai00-x-dev/jev/rwkv-intent
"""

import argparse
import json
from pathlib import Path

LABELS = ("qa", "desktop", "navigate", "delegate", "followup", "projects", "tasks", "clarify")
CONTEXT_KEYS = ("materials", "history", "linkedTaskIds", "projects", "tasks", "workbenches")
PROMPTS = {
    "base": {
        "prefix": "System: Classify the user's request for the desktop assistant. Use any supplied context.\nUser: ",
        "suffix": "\nAssistant:",
    },
    "zh": {
        "prefix": "系统：判断桌面助手的请求类型，结合原文、附件、历史和候选项目任务。\n用户：",
        "suffix": "\n助手：",
    },
    "labels": {
        "prefix": (
            "系统：判断桌面助手的请求类型。八类定义：qa 问答，desktop 桌面操作，"
            "navigate 只访问网址，delegate 新建委托，followup 继续已有委托，"
            "projects 查询项目，tasks 查询任务，clarify 需要澄清。"
            "结合原文、附件、历史和候选项目任务。\n用户："
        ),
        "suffix": "\n助手：",
    },
    "bare": {"prefix": "", "suffix": ""},
    "zh-cue": {
        "prefix": "系统：判断桌面助手的请求类型，结合原文、附件、历史和候选项目任务。\n用户：",
        "suffix": "\n助手：类型：",
    },
    "bare-cue": {"prefix": "", "suffix": "\n类型："},
    "labels-cue": {
        "prefix": (
            "系统：判断桌面助手的请求类型。八类定义：qa 问答，desktop 桌面操作，"
            "navigate 只访问网址，delegate 新建委托，followup 继续已有委托，"
            "projects 查询项目，tasks 查询任务，clarify 需要澄清。"
            "结合原文、附件、历史和候选项目任务。\n用户："
        ),
        "suffix": "\n助手：类型：",
    },
    # ---- RWKV G1/G1x 官方规范（rwkv-prompt-format）变体 ----
    "spec-base": {
        "prefix": (
            "System: Classify the user's request for the desktop assistant. "
            "Use any supplied context.\n\nUser: "
        ),
        "suffix": "\n\nAssistant:",
    },
    "spec-zh": {
        "prefix": "System: 判断桌面助手的请求类型，结合原文、附件、历史和候选项目任务。\n\nUser: ",
        "suffix": "\n\nAssistant:",
    },
    "spec-labels": {
        "prefix": (
            "System: 判断桌面助手的请求类型。八类定义：qa 问答，desktop 桌面操作，"
            "navigate 只访问网址，delegate 新建委托，followup 继续已有委托，"
            "projects 查询项目，tasks 查询任务，clarify 需要澄清。"
            "结合原文、附件、历史和候选项目任务。\n\nUser: "
        ),
        "suffix": "\n\nAssistant:",
    },
    "spec-bare": {"prefix": "User: ", "suffix": "\n\nAssistant:"},
    "spec-instruction": {
        "prefix": (
            "System: 判断桌面助手的请求类型，结合原文、附件、历史和候选项目任务。\n\n"
            "Instruction: 从 qa、desktop、navigate、delegate、followup、projects、tasks、clarify "
            "八类中选择一个。\n\nInput: "
        ),
        "suffix": "\n\nResponse:",
    },
    "spec-seed": {"prefix": "User: ", "suffix": '\n\nAssistant: {"label": '},
    "spec-base-seed": {
        "prefix": (
            "System: Classify the user's request for the desktop assistant. "
            "Use any supplied context.\n\nUser: "
        ),
        "suffix": '\n\nAssistant: {"label": ',
    },
    "spec-base-seedq": {
        "prefix": (
            "System: Classify the user's request for the desktop assistant. "
            "Use any supplied context.\n\nUser: "
        ),
        "suffix": '\n\nAssistant: {"label": "',
    },
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt(row, name):
    context = {key: row[key] for key in CONTEXT_KEYS if key in row}
    payload = json.dumps({"text": row["text"], **context}, ensure_ascii=False, separators=(",", ":"))
    return PROMPTS[name]["prefix"] + payload + PROMPTS[name]["suffix"]


def emit(rows, label_key, out_dir, name, prompt_name):
    features = []
    for row in rows:
        features.append({"text": prompt(row, prompt_name), "tier": LABELS.index(row[label_key])})
    features_path = out_dir / f"{name}-{prompt_name}.jsonl"
    features_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in features), encoding="utf-8"
    )
    print(f"{name}-{prompt_name}: {len(features)} rows -> {features_path}")


def emit_labels(rows, label_key, out_dir, name):
    labels = []
    for row in rows:
        label = row[label_key]
        group = row.get("scenarioId") or row.get("sourceId") or row["id"]
        labels.append({"id": row["id"], "label": label, "group": group})
    labels_path = out_dir / f"{name}.labels.json"
    labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", default="spec-base,spec-zh,spec-labels,spec-bare,spec-instruction,spec-seed")
    args = parser.parse_args()

    client = Path(__file__).resolve().parents[2]
    data = client / "scripts" / "jev" / "data"
    v1 = read_jsonl(data / "island-intent-train-v1.jsonl")
    v2 = read_jsonl(data / "island-intent-train-v2-augmentation.jsonl")
    v3 = read_jsonl(data / "island-intent-train-v3-boundaries.jsonl")
    v4 = read_jsonl(data / "island-intent-train-v4-targeted.jsonl")
    evaluation = read_jsonl(client / "test" / "island-intent-eval-v1.jsonl")
    external = read_jsonl(client / "test" / "island-intent-eval-en-ja-v1.jsonl")

    args.out.mkdir(parents=True, exist_ok=True)
    datasets = [
        ("train-v1", v1, "label"),
        ("train-v1v2", v1 + v2, "label"),
        ("train-v1v2v3v4", v1 + v2 + v3 + v4, "label"),
        ("eval-v1", evaluation, "kind"),
        ("eval-en-ja", external, "kind"),
    ]
    for name, rows, label_key in datasets:
        rows = [row for row in rows if row[label_key] != "vision"]
        emit_labels(rows, label_key, args.out, name)
        for prompt_name in args.prompts.split(","):
            emit(rows, label_key, args.out, name, prompt_name.strip())


if __name__ == "__main__":
    main()
