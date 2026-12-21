"""OCR 文本匹配特征/评测：候选框内 OCR 文字与指令目标文本的相似度能否选出正确候选。

输入：
  - data json（含 instruction/target_text/candidates bbox/split）
  - ocr json（extract_ocr.py 输出：{image: [{box:[x0,y0,x1,y1], text, score}]}）
对每个候选：收集与候选框相交（框中心在内或交叠占 OCR 框面积 >= overlap）的 OCR 文本；
与目标文本（target_text 或指令中「...」）计算匹配分数：
  exact/substring=1；否则 difflib.SequenceMatcher(a,b).ratio() 与词重叠 f1 的较大者。
输出评测 json + 可选保存逐候选 OCR 分数 npz（供融合头使用）。
用法（在 client/ 下）：
  uv run --no-project --with numpy scripts/jev/vision_probe/eval_ocr_features.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas.json \
    --ocr .ai00-x-dev/eval/vision-probe/jev/ocr_osatlas.json \
    --out .ai00-x-dev/eval/vision-probe/jev/ocr_eval_osatlas.json \
    --save-scores .ai00-x-dev/eval/vision-probe/jev/ocr_scores_osatlas.npz
"""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

import numpy as np


def norm_text(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[\s_]+", " ", s)
    s = re.sub(r"[^\w\u4e00-\u9fff ]+", "", s)
    return s.strip()


def text_sim(a: str, b: str) -> float:
    a, b = norm_text(a), norm_text(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.9
    seq = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    if ta and tb:
        inter = len(ta & tb)
        f1 = 2 * inter / (len(ta) + len(tb))
    else:
        f1 = 0.0
    return max(seq, f1)


def metrics(logits: np.ndarray, target: np.ndarray) -> dict:
    n = logits.shape[0]
    pred = logits.argmax(axis=1)
    top1 = float((pred == target).mean())
    p_true = logits[np.arange(n), target][:, None]
    greater = (logits > p_true).sum(axis=1)
    equal_other = (logits == p_true).sum(axis=1) - 1
    ranks = 1.0 + greater + 0.5 * equal_other
    return {"n": int(n), "top1": round(top1, 4), "mrr": round(float((1.0 / ranks).mean()), 4),
            "mean_rank": round(float(ranks.mean()), 3)}


def candidate_ocr_text(bbox, boxes, pad=0.0) -> tuple[list[str], float]:
    """返回与候选框相交（中心在内或交叠>=0.5）的 OCR 文本列表与最大置信度。"""
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    ex0, ey0, ex1, ey1 = x0 - bw * pad, y0 - bh * pad, x1 + bw * pad, y1 + bh * pad
    parts, conf = [], 0.0
    for b in boxes:
        ox0, oy0, ox1, oy1 = b["box"]
        cx, cy = (ox0 + ox1) / 2, (oy0 + oy1) / 2
        inside = ex0 <= cx <= ex1 and ey0 <= cy <= ey1
        iw = max(0.0, min(ex1, ox1) - max(ex0, ox0))
        ih = max(0.0, min(ey1, oy1) - max(ey0, oy0))
        oa = max(1e-9, (ox1 - ox0) * (oy1 - oy0))
        if inside or (iw * ih) / oa >= 0.5:
            parts.append(b["text"])
            conf = max(conf, float(b.get("score", 0.0)))
    return parts, conf


def ocr_parts_score(target: str, parts: list[str]) -> float:
    if not parts:
        return 0.0
    sims = [text_sim(target, p) for p in parts]
    sims.append(text_sim(target, " ".join(parts)))
    return float(max(sims))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--ocr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pad", type=float, default=0.0)
    parser.add_argument("--save-scores", type=Path, default=None)
    parser.add_argument("--save-texts", type=Path, default=None)
    args = parser.parse_args()

    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    ocr = json.loads(args.ocr.read_text(encoding="utf-8"))
    scores = np.zeros((len(rows), 8), dtype=np.float32)
    coverage = np.zeros(len(rows), dtype=np.float32)
    cand_texts = []
    for i, r in enumerate(rows):
        boxes = ocr.get(r["image"], [])
        tgt = r.get("target_text") or ""
        if not tgt:
            m = re.search(r"「(.+?)」", r["instruction"])
            tgt = m.group(1) if m else r["instruction"]
        row_texts = []
        for j, c in enumerate(r["candidates"]):
            parts, conf = candidate_ocr_text(c["bbox"], boxes, pad=args.pad)
            row_texts.append(" ".join(parts))
            scores[i, j] = ocr_parts_score(tgt, parts)
        cand_texts.append(row_texts)
        coverage[i] = float(scores[i].max() > 0.5)
    if args.save_scores:
        np.savez(args.save_scores, ocr_score=scores, coverage=coverage)
    if args.save_texts:
        args.save_texts.write_text(json.dumps(cand_texts, ensure_ascii=False), encoding="utf-8")

    target = np.array([r["target_idx"] for r in rows])
    split = np.array([r["split"] for r in rows])
    # 名称是否在 train 出现（用于 seen/unseen 拆分）
    tr_names = {norm_text(r.get("target_text", "")) for r in rows if r["split"] == "train"}
    is_seen = np.array([norm_text(r.get("target_text", "")) in tr_names for r in rows])
    result = {"rows": len(rows), "coverage_any": round(float(coverage.mean()), 4)}
    masks = {
        "val": split == "val",
        "train": split == "train",
        "val_seen": (split == "val") & is_seen,
        "val_unseen": (split == "val") & ~is_seen,
    }
    result["splits"] = {}
    for name, m in masks.items():
        if m.any():
            result["splits"][name] = metrics(scores[m], target[m])
            result["splits"][name]["coverage_target_ocr"] = round(float((scores[m, :][np.arange(m.sum()), target[m]] > 0.5).mean()), 4)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
