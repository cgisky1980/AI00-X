"""OS-Atlas 开源桌面（Linux desktop_domain）→ 视觉 JEV 候选选择数据集（K=8 选 1）。

替代自采 UIA 快照：用开源 OS-Atlas 桌面截图的真实控件（a11y 树 instruction + bbox + data_type）
在每张截图内构造候选选择行（目标 + 7 个同屏真实干扰项），按截图切分 train/val（同屏不跨集）。

数据来源：open/osatlas_linux_splited.json（9671 条分片，按 img_filename 合并回每张截图的控件池）
         + open/osatlas/images/<img_filename>（从 linux_images.zip 解出）。
输出 schema 与 data_jev_uia_clean.json 一致（source='uia'，可直接喂 extract_jev_feats/crops、
train_jev_head --sources uia）。

用法（在 client/ 下）：
  uv run --no-project --with pillow --with numpy scripts/jev/vision_probe/make_osatlas_dataset.py \
    --meta .ai00-x-dev/eval/vision-probe/open/osatlas_linux_splited.json \
    --images-dir .ai00-x-dev/eval/vision-probe/open/osatlas/images \
    --out .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas.json \
    --max-images 400 --max-targets 4 --variants 2 --seed 42
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re

CLIENT = Path(__file__).resolve().parents[3]


def base_key(filename: str) -> str:
    """同一截图的 _subN 子图与原图共享 base key，切分时按 base key 防泄漏。"""
    stem = filename.rsplit(".", 1)[0]
    return re.sub(r"_sub\d+$", "", stem)

TEMPLATES_BY_TYPE = {
    "push-button": ["点击「{n}」", "点一下「{n}」按钮", "帮我点「{n}」"],
    "toggle-button": ["切换「{n}」开关", "点一下「{n}」"],
    "link": ["点击「{n}」链接", "打开「{n}」"],
    "check-box": ["勾选「{n}」", "选中「{n}」复选框", "把「{n}」勾上"],
    "radio-button": ["选择「{n}」", "选中「{n}」单选项"],
    "page-tab": ["切换到「{n}」标签页", "打开「{n}」标签"],
    "list-item": ["点开「{n}」这一项", "选择列表里的「{n}」"],
    "tree-item": ["展开「{n}」", "点开树形列表里的「{n}」"],
    "menu": ["点击菜单里的「{n}」", "选择菜单项「{n}」"],
    "menu-item": ["点击菜单里的「{n}」", "选择菜单项「{n}」"],
    "check-menu-item": ["勾选菜单项「{n}」", "点击菜单里的「{n}」"],
    "radio-menu-item": ["选择菜单项「{n}」", "点击菜单里的「{n}」"],
    "combo-box": ["展开「{n}」下拉框", "点开「{n}」下拉列表"],
    "table-cell": ["点击「{n}」", "点一下「{n}」", "找到并点击「{n}」"],
}
TEMPLATES_DEFAULT = ["点击「{n}」", "点一下「{n}」", "找到并点击「{n}」"]
GENERIC_NAMES = {"system", "close", "minimize", "maximize", "menu", "more options", "..."}
MAX_NAME_LEN = 40


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, aa + bb - inter)


def filter_pool(elements: list[dict]) -> list[dict]:
    """合并同图多分片元素 → 去重、过滤无效/太小/太大/泛化名/重名控件。"""
    by_text = defaultdict(list)
    seen_box = []
    for el in elements:
        name = str(el.get("instruction") or "").strip()
        ctype = str(el.get("data_type") or "")
        box = el.get("bbox")
        if not name or len(name) < 2 or len(name) > MAX_NAME_LEN or "\n" in name:
            continue
        if name.lower() in GENERIC_NAMES:
            continue
        if not box or len(box) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.001):
            continue
        if x0 < 0 or y0 < 0 or x1 > 1.001 or y1 > 1.001:
            continue
        area = (x1 - x0) * (y1 - y0)
        if area < 0.0002 or area > 0.16:
            continue
        # 同位置重叠去重（保留先出现的）
        nbox = [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
        if any(iou(nbox, b) > 0.6 for b in seen_box):
            continue
        seen_box.append(nbox)
        by_text[name].append({"name": name, "control_type": ctype, "bbox": [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]})
    # 同名控件只保留一个，且同名不能作为目标（难以唯一定位），这里直接丢弃重复名
    return [items[0] for items in by_text.values() if len(items) == 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/open/osatlas_linux_splited.json")
    parser.add_argument("--images-dir", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/open/osatlas/images")
    parser.add_argument("--out", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas.json")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--max-images", type=int, default=400, help="最多用多少张通过过滤的截图（0=全部）")
    parser.add_argument("--max-targets", type=int, default=4, help="每张截图最多取几个目标控件")
    parser.add_argument("--variants", type=int, default=2, help="每个目标生成几个干扰项/模板变体")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-image-check", action="store_true", help="仅生成行与 .images.txt 清单，不解压前用")
    args = parser.parse_args()

    entries = json.loads(args.meta.read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    for entry in entries:
        grouped[entry["img_filename"]].extend(entry.get("elements", []))

    # 过滤出控件池>=k 且图片存在、有足够元素的截图
    eligible = []
    for fn in sorted(grouped):
        if not args.no_image_check and not (args.images_dir / fn).exists():
            continue
        pool = filter_pool(grouped[fn])
        if len(pool) < args.k:
            continue
        eligible.append((fn, pool))
    print(f"eligible images: {len(eligible)} / {len(grouped)}", flush=True)
    # 按 hash 排序后截取 max-images（确定性），再按图片 hash 切分 train/val
    eligible.sort(key=lambda t: sha256(f"{args.seed}:{t[0]}".encode()).hexdigest())
    if args.max_images:
        eligible = eligible[: args.max_images]
    rows = []
    per_image = {}
    split_of_image = {}
    for fn, pool in eligible:
        img_rel = (args.images_dir / fn).resolve().relative_to(CLIENT.resolve()).as_posix()
        bk = base_key(fn)
        split = "val" if (int(sha256(bk.encode()).hexdigest()[:8], 16) % 1000) < int(args.val_ratio * 1000) else "train"
        split_of_image[fn] = split
        targets = sorted(pool, key=lambda e: sha256(f"{args.seed}:t:{fn}:{e['name']}".encode()).hexdigest())[: args.max_targets]
        n_before = len(rows)
        for ti, target in enumerate(targets):
            others = [e for e in pool if e is not target]
            if len(others) < args.k - 1:
                others = [e for e in pool if e is not target]
            for variant in range(args.variants):
                rng = random.Random(int(sha256(f"{args.seed}:{fn}:{ti}:{variant}".encode()).hexdigest()[:16], 16))
                distractors = rng.sample(others, min(args.k - 1, len(others)))
                cands = [(target, True)] + [(d, False) for d in distractors]
                rng.shuffle(cands)
                candidates = [{"bbox": [round(float(v), 4) for v in c[0]["bbox"]], "text": "", "label": ""} for c in cands]
                gt_index = next(i for i, c in enumerate(cands) if c[1])
                templates = TEMPLATES_BY_TYPE.get(target["control_type"], TEMPLATES_DEFAULT)
                instruction = templates[rng.randrange(len(templates))].format(n=target["name"])
                rows.append({
                    "id": f"oa-{fn.rsplit('.', 1)[0]}#{ti:02d}-v{variant}",
                    "source": "uia",
                    "image": img_rel,
                    "instruction": instruction,
                    "candidates": candidates,
                    "target_idx": gt_index,
                    "target_text": target["name"],
                    "target_label": target["control_type"],
                    "data_source": "osatlas_linux",
                    "split": split,
                    "target_area": round((target["bbox"][2] - target["bbox"][0]) * (target["bbox"][3] - target["bbox"][1]), 6),
                    "ctrl_name": target["name"],
                })
        per_image[fn] = len(rows) - n_before
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    summary = {
        "total": len(rows),
        "train": sum(1 for r in rows if r["split"] == "train"),
        "val": sum(1 for r in rows if r["split"] == "val"),
        "images": len(eligible),
        "train_images": sum(1 for fn in per_image if split_of_image[fn] == "train"),
        "val_images": sum(1 for fn in per_image if split_of_image[fn] == "val"),
        "k_values": sorted({len(r["candidates"]) for r in rows}),
        "control_types": sorted({r["target_label"] for r in rows}),
        "rows_per_image": {"min": min(per_image.values()), "max": max(per_image.values())} if per_image else {},
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    # 列出需要的图片名，供解压脚本使用
    need = sorted({Path(r["image"]).name for r in rows})
    args.out.with_suffix(".images.txt").write_text("\n".join(need) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
