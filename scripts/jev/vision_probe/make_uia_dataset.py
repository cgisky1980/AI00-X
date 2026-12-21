"""Part B：UIA 真实候选集 → 视觉 JEV 候选选择数据集（K=8 选 1）。

从 collect_uia_snapshots.py 的 snapshots/*.json+png 生成：
  <out>/images/<snap_id>.png
  <out>/rows.jsonl   {id, img_filename, subset:'uia', instruction, candidates(8), gt_index,
                      data_type(控件类型), data_source(app), split, target_area, ctrl_name}
切分按快照分组（同屏不跨 train/test），留出约 30% 快照作未见屏幕测试。

用法（在 client/ 下）：
  uv run --no-project --with pillow --with numpy scripts/jev/vision_probe/make_uia_dataset.py \
    --raw .ai00-x-dev/eval/vision-probe/uia/raw --out .ai00-x-dev/eval/vision-probe/uia
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil

TEMPLATES = {
    "Button": ["点击「{n}」", "点一下「{n}」按钮", "帮我点「{n}」"],
    "SplitButton": ["点击「{n}」", "点一下「{n}」按钮"],
    "Hyperlink": ["点击「{n}」链接", "打开「{n}」"],
    "CheckBox": ["勾选「{n}」", "选中「{n}」复选框", "把「{n}」勾上"],
    "RadioButton": ["选择「{n}」", "选中「{n}」单选项"],
    "TabItem": ["切换到「{n}」标签页", "打开「{n}」标签"],
    "ListItem": ["点开「{n}」这一项", "选择列表里的「{n}」"],
    "DataItem": ["选择「{n}」", "点开「{n}」"],
    "MenuItem": ["点击菜单里的「{n}」", "选择菜单项「{n}」"],
    "Edit": ["点一下「{n}」输入框", "定位到「{n}」输入框"],
    "ComboBox": ["展开「{n}」下拉框", "点开「{n}」下拉列表"],
    "TreeItem": ["展开「{n}」", "点开树形列表里的「{n}」"],
    "ToggleButton": ["切换「{n}」开关", "点一下「{n}」"],
    "Slider": ["调整「{n}」滑块", "拖动「{n}」滑块"],
}
TYPE_PRIORITY = ["Button", "Hyperlink", "CheckBox", "RadioButton", "TabItem", "ListItem", "DataItem",
                 "MenuItem", "ComboBox", "Edit", "TreeItem", "SplitButton", "ToggleButton", "Slider"]
GENERIC_NAMES = {"最小化", "最大化", "还原", "关闭", "关闭窗口", "打开导航", "返回"}
MAX_TARGETS = 14


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, aa + bb - inter)


def filter_candidates(elements: list[dict]) -> list[dict]:
    pool = []
    for el in elements:
        name = el["name"].strip()
        ctype = el["control_type"]
        if ctype not in TEMPLATES:
            continue
        if not el.get("enabled", True):
            continue
        if name in GENERIC_NAMES or len(name) < 2 or len(name) > 24:
            continue
        if any(ch in name for ch in "\t\r\n"):
            continue
        bbox = el["bbox"]
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        if area < 0.00025 or area > 0.16:
            continue
        pool.append(el)
    # 去重：同位置重叠 >0.65 保留类型优先级更高的
    pool.sort(key=lambda e: (TYPE_PRIORITY.index(e["control_type"]), -(e["bbox"][2] - e["bbox"][0]) * (e["bbox"][3] - e["bbox"][1])))
    kept = []
    for el in pool:
        if any(iou(el["bbox"], k["bbox"]) > 0.65 for k in kept):
            continue
        kept.append(el)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    snaps = sorted((args.raw / "snapshots").glob("*.json"))
    images_out = args.out / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    # 先算每个快照可产出的目标数与潜在 item 数，用于按快照分组切分
    snapshot_info = []
    for path in snaps:
        info = json.loads(path.read_text(encoding="utf-8"))
        pool = filter_candidates(info["elements"])
        if len(pool) < args.k:
            print(f"skip {info['snap_id']}: pool {len(pool)} < {args.k}", flush=True)
            continue
        targets = sorted(pool, key=lambda e: sha256(f"{args.seed}:{info['snap_id']}:{e['name']}".encode()).hexdigest())[:MAX_TARGETS]
        snapshot_info.append((info, pool, targets))
    # 按快照分组留出 ~30%（按 hash 排序累加）
    ordered = sorted(snapshot_info, key=lambda t: sha256(f"{args.seed}:{t[0]['snap_id']}".encode()).hexdigest())
    total_items = sum(2 * len(t[2]) for t in ordered)
    holdout, acc = set(), 0
    for info, pool, targets in ordered:
        holdout.add(info["snap_id"])
        acc += 2 * len(targets)
        if acc >= total_items * 0.30:
            break
    if len(holdout) == len(ordered):
        holdout = {ordered[0][0]["snap_id"]}

    rows = []
    for info, pool, targets in snapshot_info:
        snap_id = info["snap_id"]
        shutil.copyfile(args.raw / "snapshots" / f"{snap_id}.png", images_out / f"{snap_id}.png")
        split = "test" if snap_id in holdout else "train"
        for ti, target in enumerate(targets):
            others = [e for e in pool if e["name"] != target["name"] and e is not target]
            if len(others) < args.k - 1:
                others = [e for e in pool if e is not target]
            for variant in range(2):
                rng = random.Random(int(sha256(f"{args.seed}:{snap_id}:{ti}:{variant}".encode()).hexdigest()[:16], 16))
                distractors = rng.sample(others, min(args.k - 1, len(others)))
                cands = [(target, True)] + [(d, False) for d in distractors]
                rng.shuffle(cands)
                candidates = [c[0]["bbox"] for c in cands]
                gt_index = next(i for i, c in enumerate(cands) if c[1])
                templates = TEMPLATES[target["control_type"]]
                template = templates[rng.randrange(len(templates))]
                name = target["name"]
                instruction = template.format(n=name)
                rows.append({
                    "id": f"{snap_id}#{ti:02d}-v{variant}",
                    "img_filename": f"{snap_id}.png",
                    "subset": "uia",
                    "instruction": instruction,
                    "candidates": candidates,
                    "gt_index": gt_index,
                    "data_type": target["control_type"],
                    "data_source": info["app"],
                    "split": split,
                    "target_area": round((target["bbox"][2] - target["bbox"][0]) * (target["bbox"][3] - target["bbox"][1]), 6),
                    "ctrl_name": name,
                })
    (args.out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {
        "snapshots": len(snapshot_info),
        "holdout_snapshots": sorted(holdout),
        "rows": len(rows),
        "train": sum(1 for r in rows if r["split"] == "train"),
        "test": sum(1 for r in rows if r["split"] == "test"),
        "apps": sorted({r["data_source"] for r in rows}),
        "control_types": sorted({r["data_type"] for r in rows}),
    }
    (args.out / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
