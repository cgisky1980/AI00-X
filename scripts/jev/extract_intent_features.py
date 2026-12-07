"""Extract frozen Jev decision states for the TTS intent dataset.

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/extract_intent_features.py \
      --manifest .ai00-x-dev/jev/eval/manifest.json --variants clean \
      --output .ai00-x-dev/jev/eval/features-clean.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

JEV_ROOT = Path(r"C:\work\ajev\Qwen-Audio-Jev")
sys.path.insert(0, str(JEV_ROOT / "src"))

from qwen_audio_jev.hf import JevForAudioDecision  # noqa: E402
from qwen_audio_jev.hf.processing_jev import JevProcessor  # noqa: E402
from qwen_audio_jev.protocol import normalize_request  # noqa: E402

LABELS = ["直接问答", "新建委托", "跟进委托", "桌面操作", "需澄清"]
QUESTION = "用户对着桌面 AI 助手说了一句话，请判断这句话属于哪一类交互意图。"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--variants", default="clean")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    variants = set(args.variants.split(","))
    items = [item for item in json.loads(args.manifest.read_text(encoding="utf-8"))
             if item.get("variant") in variants]

    print("[extract] loading processor/model ...", flush=True)
    processor = JevProcessor.from_pretrained(JEV_ROOT / "checkpoints" / "Qwen-Audio-3.1-Jev-Tiny",
                                             max_length=8192)
    model = JevForAudioDecision.from_pretrained(
        str(JEV_ROOT / "checkpoints" / "Qwen-Audio-3.1-Jev-Tiny"),
        dtype=torch.float32, device_map={"": "cuda:0"}, local_files_only=True)
    criteria = {label: None for label in LABELS}

    states, labels, voices, texts, ids = [], [], [], [], []
    with torch.inference_mode():
        for index, item in enumerate(items):
            request = normalize_request({
                "task": "choice",
                "question": QUESTION,
                "question_id": "q1",
                "criteria": criteria,
                "audio": [item["path"]],
            })
            features = processor(request)
            output = model(**features.to("cuda:0"))
            states.append(output.decision_state[0].float().cpu().numpy())
            labels.append(LABELS.index(item["label"]))
            voices.append(item["voice"])
            texts.append(item["text"])
            ids.append(item["id"])
            if (index + 1) % 20 == 0:
                print(f"[extract] {index + 1}/{len(items)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, X=np.stack(states), y=np.array(labels),
             voice=np.array(voices), text=np.array(texts), id=np.array(ids))
    print(json.dumps({"samples": len(states), "output": str(args.output)}))


if __name__ == "__main__":
    main()
