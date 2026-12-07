"""Convert the probe's native hidden dump into a features npz for training.

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/make_native_features.py \
      --hidden .ai00-x-dev/jev/eval2/native-hidden.bin \
      --index .ai00-x-dev/jev/eval2/native-hidden.json \
      --output .ai00-x-dev/jev/eval2/features-native.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

LABELS = ["直接问答", "新建委托", "跟进委托", "桌面操作", "需澄清"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dim", type=int, default=1024)
    args = parser.parse_args()
    index = json.loads(args.index.read_text(encoding="utf-8"))
    values = np.fromfile(args.hidden, dtype=np.float32)
    if values.size != len(index) * args.dim:
        raise ValueError(f"hidden size {values.size} != {len(index)} x {args.dim}")
    X = values.reshape(len(index), args.dim)
    y = np.array([LABELS.index(item["label"]) for item in index], dtype=np.int64)
    np.savez(args.output, X=X, y=y,
             id=np.array([item["id"] for item in index]),
             voice=np.array([item["voice"] for item in index]))
    print(json.dumps({"samples": len(index), "dim": args.dim, "output": str(args.output)}))


if __name__ == "__main__":
    main()
