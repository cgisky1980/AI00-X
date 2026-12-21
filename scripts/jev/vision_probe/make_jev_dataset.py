"""构造判别式视觉 JEV 候选选择数据集（一图 + 中文指令 + K 个候选框 + 正确候选）。

来源：
  1) ScreenParse 原始分片（open/screenparse_000000.parquet）：
     每张网页截图挑 1~3 个可交互且文本唯一的元素作目标，从同屏真实元素里抽 K=8 候选（含目标），
     指令为中文「请点击「{目标文本}」」等；候选含 bbox/text/label（文本字段可留作对照，评测时可遮蔽文本只给 bbox）。
  2) Part B 真实 UIA 候选集（uia/rows.jsonl，250 行 / 9 快照）：
     直接沿用原候选列表与 split（train/test→val），保持与旧探针 top1@8 口径可比。

输出 <out>/data_jev.json：[{id, source, image(相对 client), instruction, candidates:[{bbox:[x0,y0,x1,y1] 归一化, text, label}],
                          target_idx, target_text, target_label, split, ...}] + summary.json
用法（在 client/ 下）：
  uv run --no-project --with pyarrow --with pillow scripts/jev/vision_probe/make_jev_dataset.py \
      --open-dir .ai00-x-dev/eval/vision-probe/open --uia-dir .ai00-x-dev/eval/vision-probe/uia \
      --out .ai00-x-dev/eval/vision-probe/jev --k 8 --targets-per-image 3
"""
from __future__ import annotations

import argparse
from hashlib import sha1
import io
import json
import random
from pathlib import Path
import re

from PIL import Image
import pyarrow.parquet as pq

CLIENT = Path(__file__).resolve().parents[3]
ACTIONABLE = {"Button", "Link", "Tab", "Menu", "Search Field", "Text Input", "Header", "Heading"}
GENERIC = {"home", "menu", "logo", "search", ""}
Q_GROUND = [
    "请点击「{text}」",
    "找到并点击页面上的「{text}」",
    "请点击界面中显示「{text}」的元素",
]


def clean(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def rel_client(path: Path) -> str:
    return path.resolve().relative_to(CLIENT.resolve()).as_posix()


def split_of(key: str, val_ratio: float) -> str:
    return "val" if (int(sha1(key.encode()).hexdigest()[:8], 16) % 1000) < int(val_ratio * 1000) else "train"


def iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, aa + bb - inter)


def save_image_bytes(data: bytes, out_path: Path, max_side: int = 1280, quality: int = 88) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 0.999:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        im.save(out_path, "JPEG", quality=quality)


def build_screenparse(open_dir: Path, out_dir: Path, k: int, targets_per_image: int, seed: int):
    src = open_dir / "screenparse_000000.parquet"
    pf = pq.ParquetFile(src)
    cols = ["id", "image", "width", "height", "bboxes", "labels", "texts", "interactable"]
    img_dir = out_dir.parent / "open" / "dataset" / "images" / "screenparse"
    rows_out = []
    stats = {"images": 0, "no_pool": 0, "samples": 0}
    for batch in pf.iter_batches(batch_size=8, columns=cols):
        d = batch.to_pydict()
        for i in range(batch.num_rows):
            rid = str(d["id"][i])
            img_bytes = d["image"][i]["bytes"] if d["image"][i] else None
            if not img_bytes:
                continue
            W, H = float(d["width"][i]), float(d["height"][i])
            if W <= 0 or H <= 0:
                continue
            rid_safe = rid[:64].replace("/", "_")
            img_path = img_dir / f"{sha1(rid_safe.encode()).hexdigest()[:12]}.jpg"
            save_image_bytes(img_bytes, img_path)
            stats["images"] += 1
            raw = []
            for box, lab, txt, inter in zip(d["bboxes"][i], d["labels"][i], d["texts"][i], d["interactable"][i]):
                if not box or len(box) != 4:
                    continue
                x, y, w, h = map(float, box)
                if w <= 2 or h <= 2 or x < -2 or y < -2 or x + w > W + 2 or y + h > H + 2:
                    continue
                x0, y0 = max(0.0, x / W), max(0.0, y / H)
                x1, y1 = min(1.0, (x + w) / W), min(1.0, (y + h) / H)
                if x1 - x0 <= 1e-3 or y1 - y0 <= 1e-3:
                    continue
                area = (x1 - x0) * (y1 - y0)
                if area < 0.00012 or area > 0.5:
                    continue
                raw.append({
                    "bbox": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
                    "text": clean(txt),
                    "label": clean(lab),
                    "interactable": bool(inter),
                    "area": area,
                })
            # 去重（IoU>0.6 或同文本）
            kept = []
            seen_txt = set()
            for c in raw:
                if c["text"] and c["text"].lower() in seen_txt:
                    continue
                if any(iou(c["bbox"], o["bbox"]) > 0.6 for o in kept):
                    continue
                kept.append(c)
                if c["text"]:
                    seen_txt.add(c["text"].lower())
            if len(kept) < k:
                stats["no_pool"] += 1
                continue
            # 每个文本出现次数（目标文本需唯一）
            text_counts = {}
            for c in kept:
                if c["text"]:
                    text_counts[c["text"].lower()] = text_counts.get(c["text"].lower(), 0) + 1
            targets = [
                c for c in kept
                if c["interactable"] and 2 <= len(c["text"]) <= 28
                and text_counts.get(c["text"].lower(), 0) == 1
                and c["text"].lower() not in GENERIC
            ]
            if not targets:
                continue
            rng_img = random.Random(f"{seed}:{rid}")
            rng_img.shuffle(targets)
            targets = targets[:targets_per_image]
            for ti, target in enumerate(targets):
                others = [c for c in kept if c is not target]
                # 优先抽同屏其他真实元素；保证文本不重复
                rng_img.shuffle(others)
                chosen, used_txt = [target], {target["text"].lower()}
                for c in others:
                    if len(chosen) >= k:
                        break
                    if c["text"] and c["text"].lower() in used_txt:
                        continue
                    chosen.append(c)
                    if c["text"]:
                        used_txt.add(c["text"].lower())
                if len(chosen) < k:
                    continue
                order = list(range(k))
                rng_img.shuffle(order)
                candidates = [chosen[j] for j in order]
                target_idx = next(j for j, c in enumerate(candidates) if c is target)
                inst = Q_GROUND[rng_img.randrange(len(Q_GROUND))].format(text=target["text"])
                rows_out.append({
                    "id": f"sp-{sha1(rid.encode()).hexdigest()[:10]}-t{ti}",
                    "source": "screenparse",
                    "image": rel_client(img_path),
                    "instruction": inst,
                    "candidates": [
                        {"bbox": c["bbox"], "text": c["text"], "label": c["label"]}
                        for c in candidates
                    ],
                    "target_idx": target_idx,
                    "target_text": target["text"],
                    "target_label": target["label"],
                    "split": split_of(rid, 0.10),
                    "width": int(W),
                    "height": int(H),
                })
                stats["samples"] += 1
    return rows_out, stats


def build_uia(uia_dir: Path) -> tuple[list[dict], dict]:
    src = uia_dir / "rows.jsonl"
    rows_out = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        img = uia_dir / "images" / r["img_filename"]
        if not img.exists():
            continue
        split = "train" if str(r.get("split")) == "train" else "val"
        candidates = []
        for box in r["candidates"]:
            candidates.append({"bbox": [round(float(v), 4) for v in box], "text": "", "label": ""})
        rows_out.append({
            "id": r["id"],
            "source": "uia",
            "image": rel_client(img),
            "instruction": r["instruction"],
            "candidates": candidates,
            "target_idx": int(r["gt_index"]),
            "target_text": r.get("ctrl_name", ""),
            "target_label": r.get("data_type", ""),
            "data_source": r.get("data_source", ""),
            "split": split,
            "target_area": r.get("target_area"),
        })
    return rows_out, {"samples": len(rows_out)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--open-dir", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/open")
    parser.add_argument("--uia-dir", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/uia")
    parser.add_argument("--out", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/jev")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--targets-per-image", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sp_rows, sp_stats = build_screenparse(args.open_dir, args.out, args.k, args.targets_per_image, args.seed)
    uia_rows, uia_stats = build_uia(args.uia_dir)
    rows = sp_rows + uia_rows
    random.Random(args.seed).shuffle(rows)
    (args.out / "data_jev.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    summary = {"total": len(rows), "sources": {}, "stats": {"screenparse": sp_stats, "uia": uia_stats}}
    for r in rows:
        s = summary["sources"].setdefault(r["source"], {"train": 0, "val": 0})
        s[r["split"]] += 1
    summary["k_values"] = sorted({len(r["candidates"]) for r in rows})
    summary["splits"] = {sp: sum(1 for r in rows if r["split"] == sp) for sp in ("train", "val")}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
