"""Step 1 视觉 JEV 探针：把 ScreenSpot-v2 转成 K 候选选择任务（1 真值 + K-1 干扰）。

输出 rows.jsonl，每行一个样本：
  {id, img_filename, subset, instruction, zh?, gt_bbox, candidates, gt_index,
   data_type, data_source, split, target_area}

用法（在 client/ 下）：
  uv run --with pillow --with numpy scripts/jev/vision_probe/make_dataset.py \
      --spot-dir .ai00-x-dev/eval/vision-probe/spot --k 8 --translate-zh 150
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import urllib.request

from PIL import Image

CLIENT = Path(__file__).resolve().parents[3]
DEFAULT_SPOT = CLIENT / ".ai00-x-dev" / "eval" / "vision-probe" / "spot"
SPLIT_HOLDOUT_RATIO = 0.20
GT_IOU_MAX = 0.30

SUBSETS = (("desktop", "screenspot_desktop_v2.json"), ("web", "screenspot_web_v2.json"))


def iou(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def clamp_box(box: list[float]) -> list[float]:
    return [max(0.0, min(1.0, v)) for v in box]


def jitter_box(rng: random.Random, gt: list[float]) -> list[float]:
    x0, y0, x1, y1 = gt
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for _ in range(40):
        dx = rng.uniform(-0.55, 0.55) * w
        dy = rng.uniform(-0.55, 0.55) * h
        scale = rng.uniform(0.75, 1.25)
        nw, nh = w * scale, h * scale
        ncx, ncy = cx + dx, cy + dy
        box = clamp_box([ncx - nw / 2, ncy - nh / 2, ncx + nw / 2, ncy + nh / 2])
        overlap = iou(box, gt)
        if 0.02 < overlap <= 0.60:
            return box
    return random_box(rng, gt, 1.0, 1.0)


def random_box(rng: random.Random, gt: list[float], scale_lo: float, scale_hi: float) -> list[float]:
    w, h = (gt[2] - gt[0]), (gt[3] - gt[1])
    for _ in range(60):
        s = rng.uniform(scale_lo, scale_hi)
        nw, nh = min(1.0, max(0.005, w * s)), min(1.0, max(0.005, h * s))
        x0 = rng.uniform(0.0, 1.0 - nw)
        y0 = rng.uniform(0.0, 1.0 - nh)
        box = [x0, y0, x0 + nw, y0 + nh]
        if iou(box, gt) <= GT_IOU_MAX:
            return box
    # 极端画面（GT 面积接近整图）退化为远离 GT 的小框
    x0 = 0.0 if gt[2] > 0.5 else max(0.0, 1.0 - 0.06)
    y0 = 0.0 if gt[3] > 0.5 else max(0.0, 1.0 - 0.06)
    return [x0, y0, x0 + 0.05, y0 + 0.05]


def build_candidates(rng: random.Random, gt: list[float], k: int) -> tuple[list[list[float]], int]:
    """1 GT + 2 近邻微移 + 其余同/异尺度随机框；真值位置随机。"""
    candidates = [gt]
    if k > 1:
        candidates.append(jitter_box(rng, gt))
    if k > 2:
        candidates.append(jitter_box(rng, gt))
    # 同尺度与异尺度随机框交错补齐
    idx = 0
    while len(candidates) < k:
        if idx % 2 == 0:
            box = random_box(rng, gt, 0.7, 1.3)
        else:
            scale_lo, scale_hi = (1.8, 3.0) if rng.random() < 0.5 else (0.35, 0.55)
            box = random_box(rng, gt, scale_lo, scale_hi)
        idx += 1
        # 候选之间也不要高度重合
        if any(iou(box, other) > 0.6 for other in candidates):
            continue
        candidates.append(box)
    order = list(range(len(candidates)))
    rng.shuffle(order)
    shuffled = [candidates[i] for i in order]
    gt_index = order.index(0)
    return shuffled, gt_index


def index_images(images_dir: Path) -> dict[str, Path]:
    if not images_dir.is_dir():
        return {}
    found: dict[str, Path] = {}
    for path in images_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            found.setdefault(path.name, path)
    return found


def assign_splits(rows: list[dict], seed: int) -> list[str]:
    """按 data_source 分组留出约 20% 样本作未见来源测试。"""
    totals: dict[str, int] = {}
    for row in rows:
        totals[row["data_source"]] = totals.get(row["data_source"], 0) + 1
    ranked = sorted(totals, key=lambda src: sha256(f"{seed}:{src}".encode()).hexdigest())
    total = len(rows)
    holdout: set[str] = set()
    picked = 0
    for src in ranked:
        if picked >= total * SPLIT_HOLDOUT_RATIO:
            break
        holdout.add(src)
        picked += totals[src]
    if picked > total * 0.35 or len(holdout) == len(totals):
        # 退化：按图片名哈希分组兜底
        holdout = set()
        for row in rows:
            bucket = int(sha256(f"{seed}:{row['img_filename']}".encode()).hexdigest()[:8], 16) % 5
            row["split"] = "test" if bucket == 0 else "train"
        return sorted({row["split"] for row in rows})
    for row in rows:
        row["split"] = "test" if row["data_source"] in holdout else "train"
    return sorted(holdout)


def _gateway_token() -> str:
    token = os.environ.get("AI00_S_INTERNAL_TOKEN", "").strip()
    if token:
        return token
    source = CLIENT / "src/crates/core/src/infrastructure/ai/client_factory.rs"
    try:
        match = re.search(
            r"DEFAULT_AI00_S_INTERNAL_TOKEN\s*:\s*&str\s*=\s*\"([^\"]+)\"",
            source.read_text(encoding="utf-8"),
        )
        if match:
            return match.group(1)
    except OSError:
        pass
    return ""


def _read_chat_content(response) -> str:
    raw = response.read().decode("utf-8", "replace")
    content_type = (response.headers.get("Content-Type") or "").lower()
    stripped = raw.lstrip()
    if "text/event-stream" not in content_type and stripped.startswith("{"):
        body = json.loads(raw)
        return str(body["choices"][0]["message"]["content"])
    parts: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        if isinstance(chunk.get("text"), str):
            parts.append(chunk["text"])
            continue
        if isinstance(chunk.get("content"), str):
            parts.append(chunk["content"])
            continue
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0] if isinstance(choices[0], dict) else {}
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            piece = delta.get("content") or message.get("content")
            if isinstance(piece, str):
                parts.append(piece)
    return "".join(parts)


def gateway_models(base: str, token: str) -> list[str]:
    candidates: list[str] = []
    try:
        request = urllib.request.Request(f"{base}/models", headers={"X-Ai00-Internal-Token": token})
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read().decode("utf-8", "replace"))
        ids = [str(item.get("id", "")) for item in body.get("data", []) if isinstance(item, dict)]
        for preferred in ("ai00s:qwen4-35b-a3b",):
            if preferred in ids:
                candidates.append(preferred)
        candidates.extend(item for item in ids if item.startswith("ai00s:") and item not in candidates)
        if "ai00-api" in ids:
            candidates.append("ai00-api")
    except Exception:
        pass
    if not candidates:
        candidates = ["ai00-api"]
    return candidates[:3]


def translate_chunk(base: str, token: str, model: str, texts: list[str]) -> list[str] | None:
    prompt = (
        "把下面这些电脑界面操作指令逐条翻译成自然、口语化的简体中文，保持操作对象和软件名不变。"
        "只输出一个 JSON 字符串数组，长度与输入一致，不要解释。\n"
        + json.dumps(texts, ensure_ascii=False)
    )
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "stream": False,
        "max_tokens": max(800, len(texts) * 60),
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "X-Ai00-Internal-Token": token},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        content = _read_chat_content(response)
    start, end = content.find("["), content.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list) or len(parsed) != len(texts):
        return None
    return [str(item).strip() for item in parsed]


def add_translations(rows: list[dict], count: int, seed: int) -> int:
    if count <= 0:
        return 0
    token = _gateway_token()
    if not token:
        print("translate-zh skipped: no gateway token", flush=True)
        return 0
    base = "http://127.0.0.1:2100/ai00-internal/llm/v1"
    models = gateway_models(base, token)
    rng = random.Random(seed)
    desktop = [r for r in rows if r["subset"] == "desktop"]
    web = [r for r in rows if r["subset"] == "web"]
    rng.shuffle(desktop)
    rng.shuffle(web)
    want_desktop = min(len(desktop), count // 2)
    picked = desktop[:want_desktop] + web[:count - want_desktop]
    if len(picked) < count:
        picked += desktop[want_desktop:want_desktop + (count - len(picked))]
    done = 0
    for offset in range(0, len(picked), 20):
        chunk = picked[offset:offset + 20]
        texts = [row["instruction"] for row in chunk]
        translated = None
        for model in models:
            for _ in range(2):
                try:
                    translated = translate_chunk(base, token, model, texts)
                except Exception as error:
                    print(f"translate-zh error ({model}): {type(error).__name__}: {str(error)[:120]}", flush=True)
                    translated = None
                if translated is not None:
                    break
            if translated is not None:
                break
        if translated is None:
            print(f"translate-zh chunk@{offset} failed; skipped {len(chunk)}", flush=True)
            continue
        for row, text in zip(chunk, translated):
            if text:
                row["zh"] = text
                done += 1
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spot-dir", type=Path, default=DEFAULT_SPOT)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--translate-zh", type=int, default=0)
    args = parser.parse_args()
    spot = args.spot_dir
    images = index_images(spot / "images")
    rows: list[dict] = []
    skipped = 0
    for subset, filename in SUBSETS:
        path = spot / filename
        if not path.is_file():
            print(f"missing annotation: {path}", flush=True)
            continue
        items = json.loads(path.read_text(encoding="utf-8"))
        for idx, item in enumerate(items):
            name = str(item["img_filename"])
            image_path = images.get(name)
            if image_path is None:
                skipped += 1
                continue
            with Image.open(image_path) as img:
                width, height = img.size
            x, y, w, h = [float(v) for v in item["bbox"]]
            gt = clamp_box([x / width, y / height, (x + w) / width, (y + h) / height])
            if gt[2] - gt[0] <= 1e-4 or gt[3] - gt[1] <= 1e-4:
                skipped += 1
                continue
            sample_id = f"{subset}:{idx:04d}"
            rng = random.Random(int(sha256(f"{args.seed}:{sample_id}".encode()).hexdigest()[:16], 16))
            candidates, gt_index = build_candidates(rng, gt, args.k)
            rows.append({
                "id": sample_id,
                "img_filename": name,
                "subset": subset,
                "instruction": str(item["instruction"]).strip(),
                "gt_bbox": [round(v, 5) for v in gt],
                "candidates": [[round(v, 5) for v in box] for box in candidates],
                "gt_index": gt_index,
                "data_type": str(item.get("data_type", "")),
                "data_source": str(item.get("data_source", "")),
                "target_area": round((gt[2] - gt[0]) * (gt[3] - gt[1]), 6),
            })
    holdout = assign_splits(rows, args.seed)
    translated = add_translations(rows, args.translate_zh, args.seed)
    out_path = spot / "rows.jsonl"
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {
        "rows": len(rows),
        "skipped": skipped,
        "k": args.k,
        "seed": args.seed,
        "holdout_sources": holdout,
        "train": sum(1 for r in rows if r["split"] == "train"),
        "test": sum(1 for r in rows if r["split"] == "test"),
        "zh": translated,
        "subsets": sorted({r["subset"] for r in rows}),
    }
    (spot / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
