"""从 OS-Atlas train 行的候选裁剪特征导出视觉 JEV 运行时记忆库（names/display/crops/sources）。

供 visual_jev_runtime.py --memory 使用；只取 split=='train' 行避免验证集泄漏。
用法（在 client/ 下）：
  uv run --no-project --with numpy scripts/jev/vision_probe/build_runtime_memory.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas_all_csplit.json \
    --crops .ai00-x-dev/eval/vision-probe/jev/crops_osatlas_all_2560.npz \
    --out .ai00-x-dev/eval/vision-probe/jev/runtime_memory_osatlas.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np


def norm_l2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def display_text(row: dict) -> str:
    if row.get("target_text"):
        return str(row["target_text"]).strip()
    m = re.search(r"「(.+?)」", row.get("instruction", ""))
    return (m.group(1) if m else row.get("instruction", "")).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    crops = norm_l2(np.load(args.crops)["cand_crop"])
    if crops.shape[0] != len(rows):
        raise ValueError(f"crops rows {crops.shape[0]} != rows {len(rows)}")
    names, displays, feats = [], [], []
    seen: dict[str, set] = {}
    for i, r in enumerate(rows):
        if r.get("split") != "train":
            continue
        disp = display_text(r)
        key = disp.strip().lower().replace("_", " ")
        if not key:
            continue
        v = crops[i, int(r["target_idx"])].astype(np.float16)
        sig = v.tobytes()
        if sig in seen.get(key, set()):
            continue
        seen.setdefault(key, set()).add(sig)
        names.append(key)
        displays.append(disp)
        feats.append(v)
    arr = np.stack(feats, axis=0) if feats else np.zeros((0, crops.shape[-1]), dtype=np.float16)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, names=np.array(names, dtype=str), display=np.array(displays, dtype=str),
             crops=arr, sources=np.array(["osatlas_train"] * len(names), dtype=str))
    summary = {"rows": len(rows), "train_rows": sum(1 for r in rows if r.get("split") == "train"),
               "exemplars": len(names), "unique_names": len(set(names)), "dim": int(arr.shape[-1])}
    args.out.with_suffix(".meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
