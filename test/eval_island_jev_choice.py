"""Evaluate the released Jev choice head on text without changing its weights."""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer


CRITERIA = {
    "qa": "回答问题、解释、翻译或总结已有文字",
    "vision": "查看用户已提供的图像并回答其中内容",
    "desktop": "实际操作桌面、应用或网页，包含访问网站后仍需操作的请求",
    "navigate": "只在浏览器中访问一个明确的网站或网址",
    "delegate": "新建委托，产出可交付作品",
    "followup": "继续或修改一个可以定位的已有委托",
    "projects": "查询项目列表、数量或项目信息",
    "tasks": "查询任务、待办或委托的状态和清单",
    "clarify": "目标、必要附件或引用缺失或有歧义，需要追问",
}
CONTEXT_KEYS = ("materials", "history", "linkedTaskIds", "projects", "tasks", "workbenches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jev-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("island-intent-eval-v1.jsonl"))
    args = parser.parse_args()

    sys.path.insert(0, str(args.jev_root / "src"))
    from qwen_audio_jev.hf.modeling_jev import JevForAudioDecision

    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines()]
    checkpoint = args.jev_root / "checkpoints" / "Qwen-Audio-3.1-Jev-Tiny"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = JevForAudioDecision.from_pretrained(
        checkpoint, dtype=torch.float32, device_map={"": device}, local_files_only=True
    )
    labels = list(CRITERIA)
    decision_id = tokenizer.convert_tokens_to_ids("<decide>")
    records = []
    with torch.inference_mode():
        for index, row in enumerate(rows):
            # Rotate candidate positions independently of the expected label.
            offset = (index + index // len(labels)) % len(labels)
            order = labels[offset:] + labels[:offset]
            request = {
                "state": {},
                "model": "qwen-audio-jev",
                "questions": {"q1": {
                    "type": "choice",
                    "instructions": "根据请求和已提供的上下文，选择灵动岛的路由类型。",
                    "criteria": {label: CRITERIA[label] for label in order},
                }},
            }
            system = "You are a decision model. Base each answer on the supplied request."
            system += "\n\n" + json.dumps(request, ensure_ascii=False, separators=(",", ":"))
            context = {key: row[key] for key in CONTEXT_KEYS if key in row}
            for mode, data in (("text", {}), ("context", context)):
                payload = json.dumps({"text": row["text"], **data}, ensure_ascii=False)
                prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{payload}<decide>"
                started = time.perf_counter()
                ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                if ids[0, -1].item() != decision_id or (ids == decision_id).sum().item() != 1:
                    raise ValueError(f"Invalid decision position in {row['id']}")
                hidden = model._decoder(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
                logits = model.jev_decision_head.choice(hidden)[0, :len(order)]
                probabilities = logits.softmax(-1).tolist()
                confidence = max(probabilities)
                records.append({
                    "id": row["id"], "mode": mode, "expected": row["kind"],
                    "predicted": order[probabilities.index(confidence)],
                    "confidence": confidence, "ms": (time.perf_counter() - started) * 1000,
                })
            if (index + 1) % 30 == 0:
                print(f"{index + 1}/{len(rows)}", flush=True)

    report = {"device": device, "checkpoint": checkpoint.name, "modes": {}, "records": records}
    for mode in ("text", "context"):
        subset = [row for row in records if row["mode"] == mode]
        confusion = Counter((row["expected"], row["predicted"]) for row in subset)
        per_class = {}
        for label in labels:
            actual = sum(confusion[label, candidate] for candidate in labels)
            predicted = sum(confusion[candidate, label] for candidate in labels)
            correct = confusion[label, label]
            per_class[label] = {
                "correct": correct, "count": actual,
                "f1": 2 * correct / (actual + predicted) if actual + predicted else 0,
            }
        accepted = [row for row in subset if row["confidence"] >= 0.7]
        report["modes"][mode] = {
            "accuracy": sum(confusion[label, label] for label in labels) / len(subset),
            "macro_f1": sum(entry["f1"] for entry in per_class.values()) / len(labels),
            "per_class": per_class,
            "confusion": {label: {other: confusion[label, other] for other in labels} for label in labels},
            "accepted_at_0_7": len(accepted),
            "accepted_correct_at_0_7": sum(row["expected"] == row["predicted"] for row in accepted),
        }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
