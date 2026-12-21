"""扩充 UIA 桌面分支配对数据：只对 train 快照（不含 val/test 快照）的所有可交互控件生成更多候选行。

原 rows.jsonl 每个快照只取 MAX_TARGETS=14 个目标 ×2 变体 = 28 行；explorer/mspaint 等快照有 100+ 控件被浪费。
本脚本保持原 val/test 快照与 rows 原样不动，仅为 train 快照生成最多 --max-targets 个目标 × --variants 个变体
（不同指令模板/干扰项采样），输出 JEV 格式（可直接喂 extract_jev_feats / extract_jev_crops）。

用法（在 client/ 下）：
  uv run --no-project --with pillow --with numpy scripts/jev/vision_probe/augment_uia_train.py \
    --uia-dir .ai00-x-dev/eval/vision-probe/uia_clean \
    --raw-dir .ai00-x-dev/eval/vision-probe/uia/raw3 \
    --out .ai00-x-dev/eval/vision-probe/jev/data_jev_uia_clean.json \
    --max-targets 40 --variants 3 --seed 42
（--raw-dir 默认 <uia-dir>/raw2 以兼容旧数据；干净采集用 raw3）
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
CLIENT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HERE))

from make_uia_dataset import TEMPLATES, filter_candidates  # noqa: E402


def rel_client(path: Path) -> str:
    return path.resolve().relative_to(CLIENT.resolve()).as_posix()


def uia_row_to_jev(r: dict, img_rel: str, split: str) -> dict:
    return {
        "id": r["id"],
        "source": "uia",
        "image": img_rel,
        "instruction": r["instruction"],
        "candidates": [{"bbox": [round(float(v), 4) for v in box], "text": "", "label": ""}
                       for box in r["candidates"]],
        "target_idx": int(r["gt_index"]),
        "target_text": r.get("ctrl_name", ""),
        "target_label": r.get("data_type", ""),
        "data_source": r.get("data_source", ""),
        "split": split,
        "target_area": r.get("target_area"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uia-dir", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/uia")
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="原始快照目录（含 snapshots/*.json+png），默认 <uia-dir>/raw2")
    parser.add_argument("--out", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/jev/data_jev_uia_aug.json")
    parser.add_argument("--max-targets", type=int, default=40)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    orig = [json.loads(l) for l in (args.uia_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_imgs = {r["img_filename"] for r in orig if str(r.get("split")) != "train"}
    rows_out = []
    for r in orig:
        img_rel = rel_client(args.uia_dir / "images" / r["img_filename"])
        split = "train" if str(r.get("split")) == "train" else "val"
        rows_out.append(uia_row_to_jev(r, img_rel, split))
    orig_train = sum(1 for r in rows_out if r["split"] == "train")

    added = 0
    per_snap = {}
    raw_dir = args.raw_dir or (args.uia_dir / "raw2")
    for snap_path in sorted((raw_dir / "snapshots").glob("*.json")):
        info = json.loads(snap_path.read_text(encoding="utf-8"))
        snap_id = info["snap_id"]
        img_name = f"{snap_id}.png"
        if img_name in test_imgs:
            continue  # 绝不使用 val/test 快照
        pool = filter_candidates(info["elements"])
        if len(pool) < args.k:
            continue
        targets = sorted(pool, key=lambda e: sha256(f"{args.seed}:aug:{snap_id}:{e['name']}".encode()).hexdigest())
        targets = targets[: args.max_targets]
        img_rel = rel_client(args.uia_dir / "images" / img_name)
        n_before = added
        for ti, target in enumerate(targets):
            others = [e for e in pool if e["name"] != target["name"] and e is not target]
            if len(others) < args.k - 1:
                others = [e for e in pool if e is not target]
            for variant in range(args.variants):
                rng = random.Random(int(sha256(f"{args.seed}:aug:{snap_id}:{ti}:{variant}".encode()).hexdigest()[:16], 16))
                distractors = rng.sample(others, min(args.k - 1, len(others)))
                cands = [(target, True)] + [(d, False) for d in distractors]
                rng.shuffle(cands)
                candidates = [{"bbox": [round(float(v), 4) for v in c[0]["bbox"]], "text": "", "label": ""} for c in cands]
                gt_index = next(i for i, c in enumerate(cands) if c[1])
                templates = TEMPLATES[target["control_type"]]
                instruction = templates[rng.randrange(len(templates))].format(n=target["name"])
                rows_out.append({
                    "id": f"aug-{snap_id}#{ti:02d}-v{variant}",
                    "source": "uia",
                    "image": img_rel,
                    "instruction": instruction,
                    "candidates": candidates,
                    "target_idx": gt_index,
                    "target_text": target["name"],
                    "target_label": target["control_type"],
                    "data_source": info.get("app", ""),
                    "split": "train",
                    "target_area": round((target["bbox"][2] - target["bbox"][0]) * (target["bbox"][3] - target["bbox"][1]), 6),
                })
                added += 1
        per_snap[snap_id] = added - n_before
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows_out, ensure_ascii=False), encoding="utf-8")
    summary = {"total": len(rows_out), "orig_train": orig_train, "aug_train": added,
               "train": sum(1 for r in rows_out if r["split"] == "train"),
               "val": sum(1 for r in rows_out if r["split"] == "val"),
               "aug_per_snapshot": per_snap}
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
