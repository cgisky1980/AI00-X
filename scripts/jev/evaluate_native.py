"""Evaluate native Jev batch predictions on the held-out TTS intent set.

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/evaluate_native.py \
      --predictions .ai00-x-dev/jev/eval2/predictions-native.json \
      --output .ai00-x-dev/jev/eval2/report-native.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

LABELS = ["直接问答", "新建委托", "跟进委托", "桌面操作", "需澄清"]
ADVERSARIAL = {
    "adv-neg-stop", "adv-neg-assign", "adv-neg-open", "adv-int-stop", "adv-int-change",
    "adv-int-conflict", "adv-stop-speech", "adv-status", "adv-query-stop", "adv-reassign",
}
TEST_BASES = {
    *{f"{prefix}-{index:02d}" for prefix in
      ("qa", "delegate", "followup", "desktop", "clarify") for index in range(17, 21)},
    "adv-neg-stop", "adv-neg-assign", "adv-int-conflict", "adv-query-stop", "adv-reassign",
}
BASE_RE = re.compile(r"^(.*?)-(huihui|kangkang|yaoyao)(-n(10|5))?$")


def base_of(item_id):
    match = BASE_RE.match(item_id)
    return match.group(1) if match else item_id


def metrics(records):
    confusion = {truth: {pred: 0 for pred in LABELS} for truth in LABELS}
    for record in records:
        confusion[record["label"]][record["prediction"]] += 1
    total = len(records)
    f1s = []
    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[label] = {"support": tp + fn, "precision": precision, "recall": recall, "f1": f1}
    return {
        "total": total,
        "accuracy": sum(r["label"] == r["prediction"] for r in records) / total if total else 0.0,
        "macro_f1": sum(f1s) / len(f1s),
        "per_class": per_class,
        "confusion": confusion,
    }


def percentiles(values):
    if not values:
        return {"p50": None, "p95": None}
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    records = json.loads(args.predictions.read_text(encoding="utf-8"))
    records = [record for record in records if "prediction" in record]
    held = [r for r in records if base_of(r["id"]) in TEST_BASES]
    standard = [r for r in held if base_of(r["id"]) not in ADVERSARIAL]
    adversarial = [r for r in held if base_of(r["id"]) in ADVERSARIAL]
    clean = [r for r in standard if r["variant"] == "clean"]
    noisy = [r for r in standard if r["variant"] != "clean"]
    hot = [r["latency_ms"] for r in records if not r.get("cold")]
    cold = next((r["wall_ms"] for r in records if r.get("cold")), None)
    report = {
        "model": "native-audio + q8-qwen35 + trained-intent-head",
        "cold_wall_ms": cold,
        "hot_latency_ms": percentiles(hot),
        "years": "TTS zh-CN, 3 voices, clean + Gaussian 10/5 dB",
        "held_out_bases": sorted(TEST_BASES),
        "standard": metrics(standard),
        "clean": metrics(clean),
        "noisy": metrics(noisy),
        "adversarial": metrics(adversarial),
        "adversarial_items": [
            {"id": r["id"], "label": r["label"], "prediction": r["prediction"],
             "text": r["text"], "tags": r.get("tags", [])}
            for r in adversarial
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    for key in ("standard", "clean", "noisy", "adversarial"):
        value = report[key]
        print(f"{key}: n={value['total']} acc={value['accuracy']:.4f} "
              f"macro_f1={value['macro_f1']:.4f}")
    print(json.dumps({"cold_wall_ms": cold, "hot": report["hot_latency_ms"]}, ensure_ascii=False))
    print(json.dumps(report["standard"]["confusion"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
