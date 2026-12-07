"""Evaluate the JEV five-class intent prompt against the TTS dataset via the dev service.

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/evaluate_service.py \
      --manifest .ai00-x-dev/jev/eval/manifest.json --variants clean --mode null \
      --output .ai00-x-dev/jev/eval/predict-null-clean.json
"""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

LABELS = ["直接问答", "新建委托", "跟进委托", "桌面操作", "需澄清"]
EN_QUESTION = ("The user speaks one sentence to a desktop AI assistant. "
               "Classify the interaction intent of the utterance.")
ZH_QUESTION = "用户对着桌面 AI 助手说了一句话，请判断这句话属于哪一类交互意图。"
EN_DESCRIPTIONS = {
    "直接问答": "Ask a question, explanation, opinion, or status; do not create or change a task.",
    "新建委托": "Create a new task such as research, writing, analysis, generation, or a deliverable.",
    "跟进委托": "Supplement, modify, stop, reassign, or query an existing task.",
    "桌面操作": "Control playback, a window, an application, volume, or a device.",
    "需澄清": "The target or request is unclear and needs a follow-up question.",
}
ZH_DESCRIPTIONS = {
    "直接问答": "询问知识、事实、解释、建议或状态，不需要创建或修改任务",
    "新建委托": "要求新建一项任务，例如调研、写作、分析、生成、整理或准备交付物",
    "跟进委托": "补充、修改、停止、改派或查询已有任务的进展",
    "桌面操作": "控制播放、窗口、应用、音量或设备",
    "需澄清": "目标或请求不明确，需要先追问确认",
}
SHORT_DESCRIPTIONS = {
    "直接问答": "回答问题",
    "新建委托": "新建任务",
    "跟进委托": "修改已有任务",
    "桌面操作": "控制电脑",
    "需澄清": "目标不明确",
}


def prompt_for(mode):
    if mode == "null":
        return ZH_QUESTION, {label: None for label in LABELS}
    if mode == "desc-zh":
        return ZH_QUESTION, ZH_DESCRIPTIONS
    if mode == "desc-en":
        return EN_QUESTION, EN_DESCRIPTIONS
    if mode == "short-zh":
        return ZH_QUESTION, SHORT_DESCRIPTIONS
    raise ValueError(f"unknown mode {mode}")


def infer(port, path, question, criteria):
    raw = Path(path).read_bytes()
    payload = {
        "task": "choice",
        "question": question,
        "question_id": "island_intent",
        "criteria": criteria,
        "audio_b64": base64.b64encode(raw).decode("ascii"),
        "filename": Path(path).name,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/infer",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["answer"], (time.perf_counter() - started) * 1000


def metrics(records):
    confusion = {truth: {pred: 0 for pred in LABELS} for truth in LABELS}
    for record in records:
        if record.get("error"):
            continue
        confusion[record["label"]][record["prediction"]] += 1
    total = sum(sum(row.values()) for row in confusion.values())
    f1s = []
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
    accuracy = sum(confusion[label][label] for label in LABELS) / total if total else 0.0
    return {
        "total": total,
        "accuracy": accuracy,
        "macro_f1": sum(f1s) / len(f1s),
        "per_class": {
            label: {
                "support": sum(confusion[label].values()),
                "precision": (confusion[label][label] / sum(confusion[o][label] for o in LABELS))
                if sum(confusion[o][label] for o in LABELS) else 0.0,
                "recall": (confusion[label][label] / sum(confusion[label].values()))
                if sum(confusion[label].values()) else 0.0,
                "f1": f1s[index],
            }
            for index, label in enumerate(LABELS)
        },
        "confusion": confusion,
        "clarify_ratio": sum(r["prediction"] == "需澄清" for r in records if not r.get("error")) / total
        if total else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--mode", default="null")
    parser.add_argument("--variants", default="clean")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    variants = set(args.variants.split(","))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = [item for item in manifest if item.get("variant") in variants]
    if args.limit:
        items = items[: args.limit]
    question, criteria = prompt_for(args.mode)
    records = []
    for index, item in enumerate(items):
        try:
            answer, latency = infer(args.port, item["path"], question, criteria)
            records.append({
                **item,
                "prediction": answer["choice"],
                "probabilities": answer["probabilities"],
                "latency_ms": latency,
            })
        except Exception as error:  # noqa: BLE001
            records.append({**item, "error": f"{type(error).__name__}: {error}"})
        if (index + 1) % 20 == 0:
            print(f"[{index + 1}/{len(items)}]", flush=True)
    result = {"mode": args.mode, "variants": sorted(variants), "metrics": metrics(records),
              "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {key: result["metrics"][key] for key in ("total", "accuracy", "macro_f1", "clarify_ratio")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(result["metrics"]["confusion"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
