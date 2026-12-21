"""对 OS-Atlas 桌面截图跑全图 OCR（RapidOCR，CPU），输出归一化文本框与文字。

输出 JSON：{image_rel: [{box:[x0,y0,x1,y1] 归一化, text:str, score:float}, ...]}
用法（在 client/ 下）：
  uv run --no-project --with rapidocr-onnxruntime --with pillow --with numpy scripts/jev/vision_probe/extract_ocr.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas.json \
    --out .ai00-x-dev/eval/vision-probe/jev/ocr_osatlas.json --workers 3
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

CLIENT = Path(__file__).resolve().parents[3]
_OCR = None


def init_worker():
    global _OCR
    from rapidocr_onnxruntime import RapidOCR
    threads = int(os.environ.get("OCR_INTRA_THREADS", "8"))
    _OCR = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1, use_cls=False)


def run_one(item: tuple[str, str, int]):
    image_rel, abs_path, max_side = item
    from PIL import Image
    with Image.open(abs_path) as im:
        im = im.convert("RGB")
        if max_side:
            im.thumbnail((max_side, max_side))
        W, H = im.size
        res, _ = _OCR(im)
    out = []
    for box, txt, score in (res or []):
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        x0, y0, x1, y1 = min(xs) / W, min(ys) / H, max(xs) / W, max(ys) / H
        out.append({"box": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
                    "text": str(txt), "score": round(float(score), 4)})
    return image_rel, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-side", type=int, default=1280, help="OCR 前缩放最长边（0=原分辨率）")
    parser.add_argument("--threads", type=int, default=8, help="每个进程内 onnxruntime 线程数")
    args = parser.parse_args()
    os.environ["OCR_INTRA_THREADS"] = str(args.threads)

    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    images = sorted({r["image"] for r in rows})
    if args.limit:
        images = images[: args.limit]
    existing = {}
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    todo = [(im, str((CLIENT / im).resolve()), args.max_side) for im in images if im not in existing]
    print(f"images total={len(images)} cached={len(existing)} todo={len(todo)} workers={args.workers} max_side={args.max_side}", flush=True)
    t0 = time.perf_counter()
    if todo:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        done = 0
        with ctx.Pool(processes=args.workers, initializer=init_worker) as pool:
            for im_rel, boxes in pool.imap_unordered(run_one, todo, chunksize=2):
                existing[im_rel] = boxes
                done += 1
                if done % 20 == 0 or done == len(todo):
                    el = time.perf_counter() - t0
                    print(f"ocr {done}/{len(todo)} elapsed={el:.0f}s ({done / max(el, 1e-6):.2f} img/s)", flush=True)
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    args.out.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
    print(f"saved {args.out} images={len(existing)}", flush=True)


if __name__ == "__main__":
    main()
