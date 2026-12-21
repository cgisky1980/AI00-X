"""视觉样例记忆（Visual Exemplar Memory）评测：按控件名称检索训练集裁剪特征，与当前候选做视觉匹配。

方法：
  - 记忆库：train 行中目标控件名（target_text 归一化）→ 该目标候选裁剪向量（L2 norm，按向量去重）；
  - 推理：val 行查询目标名；若名称在记忆库中 → 候选分数 = 与该项目例的最大（或 top-k 平均）余弦相似度；
          若名称未见过 → 回退 SigLIP2 图文相似度（textsim sim_quoted）。
  - 指标：整体 / 训练集出现过的名称（seen）/ 未出现名称（unseen）的 top1@8、MRR（并列平均秩）；
          并做「错误名称样例」对照与名称/近重复统计。
用法（在 client/ 下）：
  uv run --no-project --with numpy scripts/jev/vision_probe/eval_visual_memory.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas.json \
    --crops .ai00-x-dev/eval/vision-probe/jev/crops_osatlas.npz \
    --textsim .ai00-x-dev/eval/vision-probe/jev/textsim_osatlas.npz \
    --out .ai00-x-dev/eval/vision-probe/jev/memory_eval_osatlas.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np


def norm_rows(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def metrics(logits: np.ndarray, target: np.ndarray) -> dict:
    """tie-aware top1/MRR/mean_rank（并列按平均秩）。"""
    n, k = logits.shape
    pred = logits.argmax(axis=1)
    top1 = float((pred == target).mean())
    p_true = logits[np.arange(n), target][:, None]
    greater = (logits > p_true).sum(axis=1)
    equal_other = (logits == p_true).sum(axis=1) - 1
    ranks = 1.0 + greater + 0.5 * equal_other
    return {"n": int(n), "top1": round(top1, 4), "mrr": round(float((1.0 / ranks).mean()), 4),
            "mean_rank": round(float(ranks.mean()), 3)}


def key_of(row: dict) -> str:
    name = row.get("target_text") or ""
    return str(name).strip().lower()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--textsim", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--topk", type=int, default=1, help="记忆相似度取 top-k 平均（1=max）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fuse-text-weight", type=float, default=0.0,
                        help=">0 时 seen 名称用 mem + w*textsim 融合（未见过名称仍用 textsim）")
    parser.add_argument("--save-scores", type=Path, default=None, help="保存每个候选的 memory/text 分数 npz")
    args = parser.parse_args()

    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    crops = norm_rows(np.load(args.crops)["cand_crop"])
    sim_q = np.load(args.textsim)["sim_quoted"].astype(np.float32)
    target = np.array([r["target_idx"] for r in rows])
    split = np.array([r["split"] for r in rows])
    names = np.array([key_of(r) for r in rows])

    # 构建 train 记忆库（按向量去重）
    bank: dict[str, list[np.ndarray]] = defaultdict(list)
    seen_vec: dict[str, set] = defaultdict(set)
    for i in np.nonzero(split == "train")[0]:
        v = crops[i, target[i]]
        k = names[i]
        sig = v.tobytes()
        if sig in seen_vec[k]:
            continue
        seen_vec[k].add(sig)
        bank[k].append(v)
    bank_np = {k: np.stack(v) for k, v in bank.items()}
    print(f"train rows={int((split == 'train').sum())} names={len(bank_np)} "
          f"exemplars_total={sum(len(v) for v in bank_np.values())} "
          f"exemplars_per_name median={int(np.median([len(v) for v in bank_np.values()]))} max={max(len(v) for v in bank_np.values())}",
          flush=True)

    val_idx = np.nonzero(split == "val")[0]
    mem_scores = np.full((len(rows), 8), np.nan, dtype=np.float32)
    seen_mask_row = np.zeros(len(rows), dtype=bool)
    for i in val_idx:
        k = names[i]
        if k not in bank_np:
            continue
        seen_mask_row[i] = True
        # 候选 (8,D) vs 记忆 (M,D)
        s = crops[i] @ bank_np[k].T  # (8,M)
        if args.topk <= 1:
            mem_scores[i] = s.max(axis=1)
        else:
            kk = min(args.topk, s.shape[1])
            part = np.sort(s, axis=1)[:, -kk:]
            mem_scores[i] = part.mean(axis=1)

    # 组合分数：seen 用 mem（可选 +w*textsim），unseen 用 textsim
    combo = sim_q.copy()
    use_mem = np.array([m and seen_mask_row[i] for i, m in enumerate(np.isfinite(mem_scores[:, 0]))])
    if args.fuse_text_weight != 0:
        combo[use_mem] = mem_scores[use_mem] + args.fuse_text_weight * sim_q[use_mem]
    else:
        combo[use_mem] = mem_scores[use_mem]

    val = split == "val"
    seen_val = val & seen_mask_row
    unseen_val = val & ~seen_mask_row
    result = {
        "method": "visual_exemplar_memory", "topk": args.topk,
        "fuse_text_weight": args.fuse_text_weight,
        "memory_names": len(bank_np),
        "exemplars_total": int(sum(len(v) for v in bank_np.values())),
        "val_rows": int(val.sum()), "val_seen": int(seen_val.sum()), "val_unseen": int(unseen_val.sum()),
        "baseline_textsim": {
            "all": metrics(sim_q[val], target[val]),
            "seen": metrics(sim_q[seen_val], target[seen_val]) if seen_val.any() else None,
            "unseen": metrics(sim_q[unseen_val], target[unseen_val]) if unseen_val.any() else None,
        },
        "memory_combo": {
            "all": metrics(combo[val], target[val]),
            "seen": metrics(combo[seen_val], target[seen_val]) if seen_val.any() else None,
            "unseen": metrics(combo[unseen_val], target[unseen_val]) if unseen_val.any() else None,
        },
    }

    # 对照：把 seen 行换成随机错误名称的记忆样例
    rng = random.Random(args.seed)
    all_names = sorted(bank_np)
    wrong = sim_q.copy()
    wrong_top1 = []
    for i in val_idx:
        if not seen_mask_row[i]:
            continue
        k = names[i]
        choices = [x for x in all_names if x != k]
        wk = rng.choice(choices)
        s = crops[i] @ bank_np[wk].T
        wrong[i] = s.max(axis=1)
    result["wrong_name_control"] = {"seen": metrics(wrong[seen_val], target[seen_val])}

    if args.save_scores:
        np.savez(args.save_scores, mem_scores=mem_scores, textsim=sim_q, target=target,
                 split=split, seen=seen_mask_row, names=names)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
