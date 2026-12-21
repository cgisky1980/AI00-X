"""按截图近重复聚类重切 train/val（cluster 不跨集合），防止近重复截图泄漏。

用法（在 client/ 下）：
  uv run --no-project --with pillow --with numpy scripts/jev/vision_probe/make_cluster_split.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas.json \
    --out-data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas_csplit.json \
    --out-splits .ai00-x-dev/eval/vision-probe/jev/osatlas_cluster_splits.json \
    --val-ratio 0.2 --seed 42
说明：图片级 dHash(9x8) 汉明距离 <= max-dhash 且 32x32 灰度去均值余弦 >= min-cos 视为近重复并连通；
另按更宽松的粗聚类(灰度余弦 >= coarse-cos)记录 coarse_cluster（可近似视为同一界面模板/应用族）。
切分按 strict cluster 分组，按 sha256(seed:cluster许) 排序取前若干 cluster 使 val 行数占比约 val-ratio。
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLIENT = Path(__file__).resolve().parents[3]


def thumb_vec(path: Path, size: int = 32) -> np.ndarray:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)
    a = a - a.mean()
    return (a / max(float(np.linalg.norm(a)), 1e-6)).flatten()


def dhash(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR))
    return (a[:, 1:] > a[:, :-1]).flatten()


def union_find_components(n: int, edges) -> list[list[int]]:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        ra, rb = find(i), find(j)
        if ra != rb:
            parent[rb] = ra
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--out-data-json", type=Path, required=True)
    parser.add_argument("--out-splits", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-dhash", type=int, default=4)
    parser.add_argument("--min-cos", type=float, default=0.85)
    parser.add_argument("--coarse-cos", type=float, default=0.93)
    parser.add_argument("--group-by", choices=("cluster", "coarse"), default="cluster",
                        help="按近重复 cluster 或更宽松的 coarse cluster（近似应用族）分组切分")
    args = parser.parse_args()

    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    imgs = sorted({r["image"] for r in rows})
    paths = [CLIENT / im for im in imgs]
    thumbs = np.stack([thumb_vec(p) for p in paths])
    hashes = np.stack([dhash(p) for p in paths])
    n = len(imgs)
    sim = thumbs @ thumbs.T
    dist = (hashes[:, None, :] != hashes[None, :, :]).sum(-1)

    edges_strict = [(i, j) for i in range(n) for j in range(i + 1, n)
                    if int(dist[i, j]) <= args.max_dhash and float(sim[i, j]) >= args.min_cos]
    comps = union_find_components(n, edges_strict)
    comps.sort(key=lambda c: (-len(c), min(imgs[i] for i in c)))
    comp_id = {}
    for ci, members in enumerate(comps):
        for i in members:
            comp_id[imgs[i]] = ci

    edges_coarse = [(i, j) for i in range(n) for j in range(i + 1, n) if float(sim[i, j]) >= args.coarse_cos]
    coarse = union_find_components(n, edges_coarse)
    coarse.sort(key=lambda c: (-len(c), min(imgs[i] for i in c)))
    coarse_id = {}
    for ci, members in enumerate(coarse):
        for i in members:
            coarse_id[imgs[i]] = ci

    n_groups = len(coarse) if args.group_by == "coarse" else len(comps)
    group_of_img = coarse_id if args.group_by == "coarse" else comp_id
    group_list = coarse if args.group_by == "coarse" else comps

    # 每组行数
    rows_per_group = defaultdict(int)
    for r in rows:
        rows_per_group[group_of_img[r["image"]]] += 1
    # 按 hash 排序组，贪心选 val 组（行数占比 ≈ val-ratio）
    order = sorted(range(n_groups), key=lambda gi: sha256(f"{args.seed}:{gi}".encode()).hexdigest())
    target_val = int(round(len(rows) * args.val_ratio))
    val_groups, val_rows = set(), 0
    for gi in order:
        if val_rows >= target_val:
            break
        val_groups.add(gi)
        val_rows += rows_per_group[gi]
    cluster_split = {gi: ("val" if gi in val_groups else "train") for gi in range(n_groups)}

    out_rows = []
    for r in rows:
        rr = dict(r)
        rr["split"] = cluster_split[group_of_img[r["image"]]]
        out_rows.append(rr)
    args.out_data_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_data_json.write_text(json.dumps(out_rows, ensure_ascii=False), encoding="utf-8")

    splits = {
        "seed": args.seed, "val_ratio": args.val_ratio,
        "max_dhash": args.max_dhash, "min_cos": args.min_cos, "coarse_cos": args.coarse_cos,
        "images": {
            im: {"cluster": comp_id[im], "coarse_cluster": coarse_id[im],
                 "split": cluster_split[group_of_img[im]]}
            for im in imgs
        },
    }
    args.out_splits.write_text(json.dumps(splits, ensure_ascii=False, indent=1), encoding="utf-8")

    tr = [r for r in out_rows if r["split"] == "train"]
    va = [r for r in out_rows if r["split"] == "val"]
    tr_names = {str(r.get("target_text", "")).strip().lower() for r in tr}
    va_seen = sum(1 for r in va if str(r.get("target_text", "")).strip().lower() in tr_names)
    summary = {
        "images": len(imgs), "clusters": len(comps), "coarse_clusters": len(coarse),
        "cluster_sizes_top10": [len(c) for c in comps[:10]],
        "train_rows": len(tr), "val_rows": len(va),
        "train_images": len({r["image"] for r in tr}), "val_images": len({r["image"] for r in va}),
        "group_by": args.group_by, "val_groups": len(val_groups),
        "train_names": len(tr_names),
        "val_seen_rows": va_seen, "val_unseen_rows": len(va) - va_seen,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
