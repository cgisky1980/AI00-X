"""Step 1 视觉 JEV 探针：现网文字 JEV 0.1B int8（router-0.1B-int8）抽唯一指令文本 hidden。

复用 ``semantic_features.extract``（与生产同一 int8 提取器 / spec-base-seedq 提示词 / 缓存），
输出 <out>/rwkv_text.npz：keys (M,), hidden (M,768) fp16。

用法（在 client/ 下）：
  $env:JEV_BACKBONE = "01b"
  uv run --no-project --with torch --with numpy --with pyarrow scripts/jev/vision_probe/probe_rwkv_text.py \
    --data .ai00-x-dev/eval/vision-probe/spot --out .ai00-x-dev/eval/vision-probe/feats
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

JEVA_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JEVA_DIR))
os.environ.setdefault("JEV_BACKBONE", "01b")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    rows = [json.loads(l) for l in (args.data / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    keys, seen = [], set()
    for row in rows:
        for text in (row["instruction"], row.get("zh")):
            if text and text not in seen:
                seen.add(text)
                keys.append(text)

    from semantic_features import extract  # noqa: E402

    hidden, identity = extract(keys, batch=args.batch)
    matrix = np.asarray(hidden, dtype=np.float32)
    if matrix.shape[0] != len(keys):
        raise SystemExit(f"unexpected hidden shape {matrix.shape}")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "rwkv_text.npz", keys=np.array(keys), hidden=matrix.astype(np.float16))
    meta = {
        "backbone": "router-0.1B-int8.st (JEV_BACKBONE=01b)",
        "feature": identity.get("feature_version"),
        "model_sha256": identity.get("model_sha256"),
        "texts": len(keys),
        "hidden": int(matrix.shape[1]),
    }
    (args.out / "rwkv_text_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
