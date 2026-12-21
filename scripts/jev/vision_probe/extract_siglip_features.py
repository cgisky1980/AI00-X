"""Step 1 视觉 JEV 探针：小视觉塔 SigLIP2-Base（冻结）抽候选区域特征。

对每个样本的 K=8 个候选框：
  - crop：按 bbox 外扩 15% 上下文裁图 → SigLIP2 vision tower → MAP 池化向量 (D)
  - 另存全图池化向量 (D) 与候选归一化坐标 (cx, cy, w, h)
输出 <out>/siglip_feats.npz：ids, cand (N,K,2D+4) fp16, meta json

用法（在 client/ 下）：
  uv run --no-project --with torch --with torchvision --with transformers --with pillow --with numpy \
    --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cu128 \
    scripts/jev/vision_probe/extract_siglip_features.py \
    --data .ai00-x-dev/eval/vision-probe/spot --out .ai00-x-dev/eval/vision-probe/feats \
    --model-dir .ai00-x-dev/eval/vision-probe/weights/siglip2-base-patch16-384
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

MAX_SIDE = 1600
CROP_MARGIN = 0.15


def load_tower(model_dir: Path, device: str):
    import json

    import torch
    from transformers import AutoImageProcessor, SiglipVisionConfig, SiglipVisionModel

    # HF 仓库 config.json 为 siglip 旧格式（顶层 model_type=siglip，视觉参数在 vision_config 内）；
    # 按 vision_config 动态构造，兼容 base-patch16-384(hidden768) 与 so400m-patch14-384(hidden1152)。
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    vc = dict(raw.get("vision_config", {}))
    vc.pop("model_type", None)
    vc.setdefault("image_size", 384)
    config = SiglipVisionConfig(**vc)
    model = SiglipVisionModel.from_pretrained(str(model_dir), config=config)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = model.to(device=device, dtype=dtype).eval()
    processor = AutoImageProcessor.from_pretrained(str(model_dir))
    return model, processor, dtype


def crop_box(image: Image.Image, box: list[float]) -> Image.Image:
    W, H = image.size
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    ex0 = max(0.0, x0 - bw * CROP_MARGIN)
    ey0 = max(0.0, y0 - bh * CROP_MARGIN)
    ex1 = min(1.0, x1 + bw * CROP_MARGIN)
    ey1 = min(1.0, y1 + bh * CROP_MARGIN)
    return image.crop((int(round(ex0 * W)), int(round(ey0 * H)), int(round(ex1 * W)), int(round(ey1 * H))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import torch

    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(l) for l in (args.data / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    image_index: dict[str, Path] = {}
    for path in (args.data / "images").rglob("*"):
        if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            image_index.setdefault(path.name, path)
    model, processor, dtype = load_tower(args.model_dir, device)
    print(f"device={device} dtype={dtype} rows={len(rows)}", flush=True)

    def embed(images: list[Image.Image]) -> np.ndarray:
        outs = []
        for off in range(0, len(images), args.batch):
            chunk = images[off:off + args.batch]
            pixel = processor(images=chunk, return_tensors="pt")["pixel_values"].to(device, dtype=dtype)
            out = model(pixel_values=pixel)
            pooled = out.pooler_output
            outs.append(pooled.float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    ids, all_feats = [], []
    timings = []
    started = time.perf_counter()
    dim = 0
    for idx, row in enumerate(rows):
        with Image.open(image_index[Path(row["img_filename"]).name]) as raw:
            img = raw.convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
        t0 = time.perf_counter()
        global_vec = embed([img])[0]
        crops = [crop_box(img, box) for box in row["candidates"]]
        crop_vecs = embed(crops)
        timings.append(time.perf_counter() - t0)
        dim = crop_vecs.shape[1]
        coords = np.array([[ (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1] ] for b in row["candidates"]], dtype=np.float32)
        feats = np.concatenate([crop_vecs, np.repeat(global_vec[None, :], len(crops), axis=0), coords], axis=1)
        ids.append(row["id"])
        all_feats.append(feats.astype(np.float16))
        if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
            print(f"rows {idx + 1}/{len(rows)} elapsed={time.perf_counter() - started:.0f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    arr = np.stack(all_feats)
    np.savez(args.out / "siglip_feats.npz", ids=np.array(ids), cand=arr)
    meta = {
        "model": "google/siglip2-base-patch16-384",
        "device": device,
        "rows": len(rows),
        "k": int(arr.shape[1]),
        "dim": int(arr.shape[2]),
        "vision_dim": int(dim),
        "crop_margin": CROP_MARGIN,
        "ms_per_row": round(1000 * sum(timings) / max(1, len(timings)), 1),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (args.out / "siglip_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
