"""JEV 候选裁剪特征：对每个候选 bbox 外扩 15% 裁图 → SigLIP2 vision tower pooler 向量 (768)。

解决 12×12 视觉 token 池化对小控件（bbox<1 个网格单元）无分辨率的问题。
输出 npz：cand_crop(N,8,768) f16 + meta。
用法（在 client/ 下）：
  uv run --no-project --with torch --with torchvision --with transformers --with safetensors \
    --with pillow --with numpy scripts/jev/vision_probe/extract_jev_crops.py \
    --data-json .../jev/data_jev.json --vision-dir .../weights/siglip2-base-patch16-384 \
    --out .../jev/crops_siglip.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
CLIENT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HERE))

from extract_siglip_features import CROP_MARGIN, load_tower  # noqa: E402


def crop_with_margin(img: Image.Image, box: list[float], margin: float, min_px: int = 8) -> Image.Image:
    W, H = img.size
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    px0, py0 = max(0.0, x0 - bw * margin) * W, max(0.0, y0 - bh * margin) * H
    px1, py1 = min(1.0, x1 + bw * margin) * W, min(1.0, y1 + bh * margin) * H
    if min(px1 - px0, py1 - py0) < min_px:  # 极小控件：以中心扩成最小窗口，而不是回退整图
        cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
        hw, hh = max((px1 - px0) / 2, min_px / 2), max((py1 - py0) / 2, min_px / 2)
        px0, px1 = max(0.0, cx - hw), min(float(W), cx + hw)
        py0, py1 = max(0.0, cy - hh), min(float(H), cy + hh)
    return img.crop((int(round(px0)), int(round(py0)), int(round(px1)), int(round(py1))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows-per-batch", type=int, default=8)
    parser.add_argument("--crop-batch", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--margin", type=float, default=CROP_MARGIN)
    parser.add_argument("--max-side", type=int, default=1600)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tower, processor, dtype = load_tower(args.vision_dir, device)
    tower = tower.to(device=device, dtype=torch.float16).eval()
    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[: args.limit]
    N = len(rows)
    chunks = []
    t0 = time.perf_counter()
    for off in range(0, N, args.rows_per_batch):
        chunk = rows[off:off + args.rows_per_batch]
        crops = []
        for r in chunk:
            with Image.open(CLIENT / r["image"]) as im:
                img = im.convert("RGB")
                img.thumbnail((args.max_side, args.max_side))
            for c in r["candidates"]:
                crops.append(crop_with_margin(img, c["bbox"], args.margin))
        outs = []
        for coff in range(0, len(crops), args.crop_batch):
            sub = crops[coff:coff + args.crop_batch]
            pixel = processor(images=sub, return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
            with torch.inference_mode():
                out = tower(pixel_values=pixel)
                pooled = out.pooler_output.float().cpu().numpy()
            outs.append(pooled)
        arr = np.concatenate(outs, axis=0).astype(np.float16)
        chunks.append(arr.reshape(len(chunk), 8, -1))
        done = min(N, off + len(chunk))
        if done % 240 < args.rows_per_batch or done == N:
            el = time.perf_counter() - t0
            print(f"crops {done}/{N} elapsed={el:.0f}s ({done / max(el, 1e-6):.1f} rows/s)", flush=True)

    feats = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 8, 0), dtype=np.float16)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, cand_crop=feats)
    meta = {"rows": N, "dim": int(feats.shape[-1]), "crop_margin": args.margin,
            "max_side": args.max_side, "model_dir": str(args.vision_dir),
            "seconds": round(time.perf_counter() - t0, 1)}
    (args.out.with_suffix(".meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
