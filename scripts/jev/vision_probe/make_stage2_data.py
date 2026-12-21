"""阶段二数据：中文 + UI 指令微调（图像 + 中文问题 → 回答）。

组成（全部官方模板兼容）：
  1. ui_ground_spot  ScreenSpot-v2 771 条：中文问题要求定位指令目标 → 回答归一化中心坐标
  2. ui_ground_uia   UIA 快照 raw2 中的真实控件：中文问题「找到「控件名」→ 坐标」
  3. ui_meta_uia     窗口标题 / 应用 / 按钮列表等中文元数据问答
  4. flickr8k_en     600 条英文图注问答（防遗忘保留）

输出 <out>/data.json：[{image(相对 client), question, answer, task, split}]
用法（在 client/ 下）：
  uv run --no-project --with pillow --with numpy --with pyarrow scripts/jev/vision_probe/make_stage2_data.py \
    --out .ai00-x-dev/eval/vision-probe/stage2
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import random

from PIL import Image

HERE = Path(__file__).resolve().parent
CLIENT = Path(__file__).resolve().parents[3]
VP = CLIENT / ".ai00-x-dev" / "eval" / "vision-probe"

GROUND_Q_UI = [
    "在截图中找到「{name}」，它的中心位置在哪里？请输出归一化坐标 (x, y)，x 和 y 取 0 到 1。",
    "请指出「{name}」在画面中的位置，用 (x, y) 归一化坐标回答。",
    "如果要点击「{name}」，应该点击什么位置？请用归一化坐标 (x, y) 回答。",
]
GROUND_Q_SPOT = [
    "在截图中找到目标：{text}。请输出它中心的归一化坐标 (x, y)，x 和 y 取 0 到 1。",
    "请定位画面中「{text}」对应的元素，用 (x, y) 归一化坐标回答。",
]
APP_ZH = {"chrome": "Chrome 浏览器", "explorer": "文件资源管理器", "calc": "计算器",
          "settings": "设置", "mspaint": "画图", "notepad": "记事本", "other": "其它应用"}
ACTIONABLE = {"Button", "SplitButton", "Hyperlink", "CheckBox", "RadioButton", "TabItem", "ListItem",
              "DataItem", "MenuItem", "ComboBox", "Edit", "TreeItem", "ToggleButton", "Slider"}
GENERIC = {"最小化", "最大化", "还原", "关闭", "关闭窗口", "打开导航", "返回"}


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, aa + bb - inter)


def center_str(box):
    return f"({(box[0] + box[2]) / 2:.2f}, {(box[1] + box[3]) / 2:.2f})"


def pick(rng, seq):
    return seq[rng.randrange(len(seq))]


def load_uia_snapshots():
    raw = VP / "uia" / "raw2" / "snapshots"
    out = []
    for path in sorted(raw.glob("*.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        info["_png"] = VP / "uia" / "raw2" / "snapshots" / f"{info['snap_id']}.png"
        out.append(info)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=VP / "stage2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--flickr-n", type=int, default=600)
    args = parser.parse_args()
    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []

    # 1) ScreenSpot grounding QA（中文问句 + 原指令/中文翻译）
    spot_rows = [json.loads(l) for l in (VP / "spot/rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in spot_rows:
        text = r.get("zh") or r["instruction"]
        q = pick(rng, GROUND_Q_SPOT).format(text=text)
        rows.append({
            "image": f".ai00-x-dev/eval/vision-probe/spot/images/screenspotv2_image/{r['img_filename']}",
            "question": q, "answer": center_str(r["gt_bbox"]), "task": "ui_ground_spot",
        })

    # 2) UIA 控件 grounding + 3) 窗口元数据问答
    for snap in load_uia_snapshots():
        img_rel = f".ai00-x-dev/eval/vision-probe/uia/raw2/snapshots/{snap['snap_id']}.png"
        app = snap["app"]
        title = snap["window_title"]
        rows.append({"image": img_rel, "question": "这个窗口的标题是什么？", "answer": title, "task": "ui_meta_uia"})
        rows.append({"image": img_rel, "question": "这是哪个应用的界面？", "answer": APP_ZH.get(app, app), "task": "ui_meta_uia"})
        pool = []
        for el in snap["elements"]:
            name = el["name"].strip()
            ctype = el["control_type"]
            if ctype not in ACTIONABLE or not el.get("enabled", True):
                continue
            if name in GENERIC or len(name) < 2 or len(name) > 24:
                continue
            box = el["bbox"]
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area < 0.00025 or area > 0.16:
                continue
            pool.append(el)
        pool.sort(key=lambda e: (-(e["bbox"][2] - e["bbox"][0]) * (e["bbox"][3] - e["bbox"][1])))
        kept = []
        names = set()
        for el in pool:
            if el["name"] in names:
                continue
            if any(iou(el["bbox"], k["bbox"]) > 0.65 for k in kept):
                continue
            kept.append(el)
            names.add(el["name"])
        buttons = [e["name"] for e in kept if e["control_type"] in ("Button", "SplitButton")][:4]
        if buttons:
            rows.append({"image": img_rel, "question": "窗口上有哪些按钮？请列出按钮名称。",
                         "answer": "、".join(buttons), "task": "ui_meta_uia"})
        items = [e["name"] for e in kept if e["control_type"] in ("ListItem", "DataItem")][:6]
        if len(items) >= 2:
            rows.append({"image": img_rel, "question": "列表或列表区域里能看到哪些项目？",
                         "answer": "、".join(items), "task": "ui_meta_uia"})
        for el in kept[:16]:
            q = pick(rng, GROUND_Q_UI).format(name=el["name"])
            rows.append({"image": img_rel, "question": q, "answer": center_str(el["bbox"]), "task": "ui_ground_uia"})

    # 4) Flickr8k 英文图注 QA（保留英文/通用图到文能力）
    import pyarrow.parquet as pq
    table = pq.read_table(VP / "align/flickr8k/train-0.parquet",
                          columns=["image", "caption_0", "caption_1", "caption_2", "caption_3", "caption_4"])
    n = min(args.flickr_n, table.num_rows)
    for i in range(n):
        raw = table["image"][i].as_py()["bytes"]
        name = f"f8k_{i:04d}.jpg"
        with Image.open(io.BytesIO(raw)) as img:
            img.convert("RGB").save(out / "images" / name, quality=90)
        cap = str(table[f"caption_{rng.randrange(5)}"][i].as_py()).strip()
        q = pick(rng, ["Describe the image.", "What is happening in this image?", "What can you see in the picture?"])
        rows.append({"image": f".ai00-x-dev/eval/vision-probe/stage2/images/{name}",
                     "question": q, "answer": cap, "task": "flickr8k_en"})

    # 按任务分组切 train/val（~12% val）
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for task, items in by_task.items():
        idx = list(range(len(items)))
        rng.shuffle(idx)
        n_val = max(2, int(len(items) * 0.12))
        for j, k in enumerate(idx):
            items[k]["split"] = "val" if j < n_val else "train"
    rng.shuffle(rows)
    (out / "data.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    tasks = {}
    for r in rows:
        t = tasks.setdefault(r["task"], {"train": 0, "val": 0})
        t[r["split"]] += 1
    summary = {"total": len(rows), "tasks": tasks}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
