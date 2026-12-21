"""把拉取的开源 CUA / GUI 数据切片转成阶段二统一格式。

来源（都放在 .ai00-x-dev/eval/vision-probe/open/）：
  1) ScreenParse 1 个 parquet 分片（网页截图 + 密集 UI 元素标注）→ 中文 grounding QA
  2) ScreenQA 1 个 parquet 分片（RICO 移动端屏幕 VQA）→ 英文屏幕问答（保留屏幕内容理解）
  3) CMGUI episode_annotation_test.jsonl + 远端按需取 screenshot_test.zip 图片 → 中文移动端任务点击坐标 QA
  4) OS-Atlas desktop_domain/linux_splited.json + 远端按需取 linux_images.zip 图片 → 中文 Linux 桌面 grounding QA

输出 <out>/data.json：[{image(相对 client), question, answer, task, split}] + <out>/images/...
用法（在 client/ 下）：
  uv run --no-project --with pyarrow --with pillow --with remotezip scripts/jev/vision_probe/make_open_data.py \
      --open-dir .ai00-x-dev/eval/vision-probe/open --out .ai00-x-dev/eval/vision-probe/open/dataset
"""
from __future__ import annotations

import argparse
from hashlib import sha1, sha256
import io
import json
import os
from pathlib import Path
import random
import re

from PIL import Image
import pyarrow.parquet as pq

CLIENT = Path(__file__).resolve().parents[3]
PROXY_DEFAULT = "http://127.0.0.1:7897"
HF = "https://huggingface.co/datasets/"
CMGUI_ZIP = HF + "alibabagroup/CMGUI/resolve/main/screenshot_zip/screenshot_test.zip"
OSATLAS_ZIP = HF + "OS-Copilot/OS-Atlas-data/resolve/main/desktop_domain/linux_images.zip"

Q_GROUND = [
    "在截图中找到「{text}」，输出它的中心归一化坐标 (x, y)，x 和 y 取 0 到 1。",
    "请定位截图中的「{text}」，用 (x, y) 归一化坐标回答。",
    "如果要点击「{text}」，应该点击什么位置？请给出归一化坐标 (x, y)。",
]
Q_CMGUI = [
    "任务：{instr}\n当前步骤需要点击界面上的什么位置？请用归一化坐标 (x, y) 回答，x 和 y 取 0 到 1。",
    "在任务「{instr}」的当前界面中，请给出这一步要点击的位置，用 (x, y) 归一化坐标回答。",
]


def pick(rng, seq):
    return seq[rng.randrange(len(seq))]


def split_of(key: str, val_ratio: float) -> str:
    return "val" if (int(sha1(key.encode()).hexdigest()[:8], 16) % 1000) < int(val_ratio * 1000) else "train"


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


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


def rel_client(path: Path) -> str:
    return path.resolve().relative_to(CLIENT.resolve()).as_posix()


def add_screenparse(open_dir: Path, out_dir: Path, rng: random.Random, cap: int) -> list[dict]:
    src = open_dir / "screenparse_000000.parquet"
    if not src.exists():
        return []
    pf = pq.ParquetFile(src)
    cols = ["id", "image", "width", "height", "bboxes", "labels", "texts", "interactable"]
    img_dir = out_dir / "images" / "screenparse"
    rows_out = []
    for batch in pf.iter_batches(batch_size=8, columns=cols):
        d = batch.to_pydict()
        for i in range(batch.num_rows):
            rid = str(d["id"][i])[:64].replace("/", "_")
            img_bytes = d["image"][i]["bytes"] if d["image"][i] else None
            if not img_bytes:
                continue
            img_path = img_dir / f"{sha1(rid.encode()).hexdigest()[:12]}.jpg"
            save_image_bytes(img_bytes, img_path)
            W, H = float(d["width"][i]), float(d["height"][i])
            bboxes, labels, texts = d["bboxes"][i], d["labels"][i], d["texts"][i]
            inter = d["interactable"][i]
            seen, picked = set(), 0
            for j, (box, lab, txt) in enumerate(zip(bboxes, labels, texts)):
                txt = clean(txt or "")
                if not txt or len(txt) < 2 or len(txt) > 36 or txt in seen:
                    continue
                if not (inter[j] or lab in ("Button", "Link", "Tab", "Menu", "Search Field", "Text Input")):
                    continue
                if len(box) != 4:
                    continue
                x, y, w, h = map(float, box)
                if w <= 1 or h <= 1 or x < -2 or y < -2 or x + w > W + 2 or y + h > H + 2:
                    continue
                cx, cy = (x + w / 2) / W, (y + h / 2) / H
                if not (0 <= cx <= 1 and 0 <= cy <= 1):
                    continue
                seen.add(txt)
                rows_out.append({
                    "image": rel_client(img_path),
                    "question": pick(rng, Q_GROUND).format(text=txt),
                    "answer": f"({cx:.2f}, {cy:.2f})",
                    "task": "open_screenparse_ground",
                    "split": split_of(rid, 0.08),
                })
                picked += 1
                if picked >= 8 or len(rows_out) >= cap:
                    break
            if len(rows_out) >= cap:
                break
        if len(rows_out) >= cap:
            break
    return rows_out


def add_screenqa(open_dir: Path, out_dir: Path, cap: int) -> list[dict]:
    src = open_dir / "screenqa_train00000.parquet"
    if not src.exists():
        return []
    pf = pq.ParquetFile(src)
    img_dir = out_dir / "images" / "screenqa"
    rows_out, seen_q = [], set()
    img_cache = {}
    for batch in pf.iter_batches(batch_size=32, columns=["screen_id", "question", "ground_truth", "file_name", "image"]):
        d = batch.to_pydict()
        for i in range(batch.num_rows):
            if len(rows_out) >= cap:
                break
            q = clean(d["question"][i] or "")
            gt = d["ground_truth"][i] or []
            ans = clean(gt[0].get("full_answer", "")) if gt else ""
            if not q or not ans or len(ans) > 180 or (q, ans) in seen_q:
                continue
            if "no answer" in ans.lower() or ans.lower() in ("none", "n/a"):
                continue
            fname = d["file_name"][i] or f"screen_{d['screen_id'][i]}.jpg"
            key = fname
            if key not in img_cache:
                img_bytes = d["image"][i]["bytes"] if d["image"][i] else None
                if not img_bytes:
                    continue
                p = img_dir / f"{sha1(key.encode()).hexdigest()[:12]}.jpg"
                save_image_bytes(img_bytes, p)
                img_cache[key] = rel_client(p)
            seen_q.add((q, ans))
            rows_out.append({
                "image": img_cache[key],
                "question": q,
                "answer": ans,
                "task": "open_screenqa_en",
                "split": split_of(key, 0.10),
            })
        if len(rows_out) >= cap:
            break
    return rows_out


def fetch_remote_zip(url: str, names: set[str], out_map: dict[str, Path], progress_label: str) -> dict[str, Path]:
    from remotezip import RemoteZip
    wanted = {n.lower(): n for n in names}
    found = {}
    if not wanted:
        return found
    with RemoteZip(url) as z:
        for info in z.infolist():
            base = info.filename.rsplit("/", 1)[-1].lower()
            if base in wanted and info.file_size > 0:
                orig = wanted[base]
                out_path = out_map[orig]
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info.filename) as f:
                    out_path.write_bytes(f.read())
                found[orig] = out_path
                if len(found) % 25 == 0 or len(found) == len(wanted):
                    print(f"[{progress_label}] fetched {len(found)}/{len(wanted)}", flush=True)
    return found


def add_cmgui(open_dir: Path, out_dir: Path, rng: random.Random, max_images: int, use_remote: bool) -> list[dict]:
    src = open_dir / "cmgui_test.jsonl"
    if not src.exists():
        return []
    episodes = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(episodes)
    img_dir = out_dir / "images" / "cmgui"
    selected_steps, need_names = [], set()
    for ep in episodes:
        ep_steps = []
        for st in ep.get("step_data", []):
            if st.get("action") != "CLICK":
                continue
            tc = st.get("touch_coord") or [-1, -1]
            fn = st.get("screenshot") or ""
            if not fn or tc[0] < 0 or tc[1] < 0:
                continue
            W, H = float(st.get("screenshot_width") or 0), float(st.get("screenshot_height") or 0)
            if W <= 0 or H <= 0:
                continue
            x, y = tc[0] / W, tc[1] / H
            if not (0 <= x <= 1 and 0 <= y <= 1):
                continue
            ep_steps.append((ep, st, fn, x, y))
        cand = need_names | {s[2] for s in ep_steps}
        if len(cand) > max_images and selected_steps:
            continue
        need_names |= {s[2] for s in ep_steps}
        selected_steps.extend(ep_steps)
        if len(need_names) >= max_images:
            break
    if not selected_steps:
        return []
    out_map = {fn: img_dir / fn for fn in need_names}
    have = {fn: p for fn, p in out_map.items() if p.exists()}
    missing = {fn: p for fn, p in out_map.items() if not p.exists()}
    if missing and use_remote:
        try:
            have.update(fetch_remote_zip(CMGUI_ZIP, set(missing), missing, "cmgui"))
        except Exception as e:  # noqa: BLE001
            print(f"[cmgui] remote zip failed: {e}", flush=True)
    rows_out = []
    for ep, st, fn, x, y in selected_steps:
        if fn not in have:
            continue
        instr = clean(ep.get("instruction", ""))
        if not instr:
            continue
        rows_out.append({
            "image": rel_client(have[fn]),
            "question": pick(rng, Q_CMGUI).format(instr=instr),
            "answer": f"({x:.2f}, {y:.2f})",
            "task": "open_cmgui_click",
            "split": split_of(f"cmgui:{ep.get('episode_id')}", 0.12),
        })
    return rows_out


def add_osatlas_linux(open_dir: Path, out_dir: Path, rng: random.Random, max_images: int, use_remote: bool) -> list[dict]:
    src = open_dir / "osatlas_linux_splited.json"
    if not src.exists():
        return []
    entries = json.loads(src.read_text(encoding="utf-8"))
    rng.shuffle(entries)
    img_dir = out_dir / "images" / "osatlas_linux"
    picked = []
    need = set()
    for entry in entries:
        elems = []
        for el in entry.get("elements", []):
            text = clean(el.get("instruction", ""))
            box = el.get("bbox")
            if not text or len(text) < 2 or len(text) > 40 or not box or len(box) != 4:
                continue
            x0, y0, x1, y1 = map(float, box)
            if x1 <= x0 or y1 <= y0 or x0 < 0 or y0 < 0 or x1 > 1.001 or y1 > 1.001:
                continue
            elems.append((text, box))
        if not elems:
            continue
        fn = entry.get("img_filename", "")
        if fn in need:
            continue
        picked.append((fn, elems))
        need.add(fn)
        if len(need) >= max_images:
            break
    out_map = {fn: img_dir / fn for fn in need}
    have = {fn: p for fn, p in out_map.items() if p.exists()}
    missing = {fn: p for fn, p in out_map.items() if not p.exists()}
    if missing and use_remote:
        try:
            have.update(fetch_remote_zip(OSATLAS_ZIP, set(missing), missing, "osatlas"))
        except Exception as e:  # noqa: BLE001
            print(f"[osatlas] remote zip failed: {e}", flush=True)
    rows_out = []
    for fn, elems in picked:
        if fn not in have:
            continue
        seen = set()
        for text, (x0, y0, x1, y1) in elems:
            if text in seen:
                continue
            seen.add(text)
            rows_out.append({
                "image": rel_client(have[fn]),
                "question": pick(rng, Q_GROUND).format(text=text),
                "answer": f"({(x0 + x1) / 2:.2f}, {(y0 + y1) / 2:.2f})",
                "task": "open_osatlas_linux_ground",
                "split": split_of(fn, 0.08),
            })
            if len(seen) >= 5:
                break
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--open-dir", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/open")
    parser.add_argument("--out", type=Path, default=CLIENT / ".ai00-x-dev/eval/vision-probe/open/dataset")
    parser.add_argument("--proxy", default=PROXY_DEFAULT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--screenparse-cap", type=int, default=9000)
    parser.add_argument("--screenqa-cap", type=int, default=1600)
    parser.add_argument("--cmgui-images", type=int, default=220)
    parser.add_argument("--osatlas-images", type=int, default=180)
    parser.add_argument("--no-remote", action="store_true")
    args = parser.parse_args()
    if args.proxy:
        os.environ.setdefault("HTTP_PROXY", args.proxy)
        os.environ.setdefault("HTTPS_PROXY", args.proxy)
    rng = random.Random(args.seed)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {
        "screenparse": add_screenparse(args.open_dir, out_dir, rng, args.screenparse_cap),
        "screenqa": add_screenqa(args.open_dir, out_dir, args.screenqa_cap),
        "cmgui": add_cmgui(args.open_dir, out_dir, rng, args.cmgui_images, not args.no_remote),
        "osatlas": add_osatlas_linux(args.open_dir, out_dir, rng, args.osatlas_images, not args.no_remote),
    }
    rows = [r for v in parts.values() for r in v]
    rng.shuffle(rows)
    (out_dir / "data.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {"total": len(rows), "tasks": {}}
    for r in rows:
        t = summary["tasks"].setdefault(r["task"], {"train": 0, "val": 0})
        t[r["split"]] += 1
    summary["images"] = sum(1 for _ in (out_dir / "images").rglob("*.jpg")) if (out_dir / "images").exists() else 0
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
