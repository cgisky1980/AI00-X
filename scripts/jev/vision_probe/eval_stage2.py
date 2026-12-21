"""阶段二/消融评测：在 val 上按任务抽样，贪心生成并算 grounding 坐标误差 / QA 命中。

支持 checkpoint：projector_type(mlp/linear/affine/none) + NoRA(nora_rank>0) + rwkv_partial。
用法（在 client/ 下）：
  uv run --no-project --with torch --with torchvision --with transformers --with safetensors \
    --with pillow --with numpy --with pyarrow scripts/jev/vision_probe/eval_stage2.py \
    --data-json .../combined_with_open.json --vision-dir .../siglip2-base-patch16-384 \
    --rwkv-ckpt .../rwkv7-g1d-0.1b-20260129-ctx8192.pth --vocab .../rwkv_vocab_v20230424.txt \
    --checkpoint .../ablation/nora_mlp/stage2_final.pt --out .../ablation/nora_mlp/eval_ground.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import sys

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
CLIENT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HERE))

from rwkv_x070 import RWKV7, VocabTrie  # noqa: E402
from train_align import IMAGE_TOKEN_ID, clean_txt, precompute_vis  # noqa: E402
from train_stage2 import build_qa_examples, greedy_answer  # noqa: E402
from adapters import load_nora, make_projector  # noqa: E402

COORD_RE = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")
COORD_ANS_RE = re.compile(r"^\(\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?\s*\)$")


def parse_coord(text):
    m = COORD_RE.search(text)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def norm_text(s: str) -> str:
    return re.sub(r"[\s\W_]+", " ", s.lower()).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--rwkv-ckpt", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid-out", type=int, default=0, help="0=从 checkpoint 读取")
    parser.add_argument("--per-task", type=int, default=32, help="每个 grounding 任务最多评测条数")
    parser.add_argument("--qa-per-task", type=int, default=8, help="每个非坐标 QA 任务最多评测条数")
    parser.add_argument("--max-new", type=int, default=14)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    from extract_siglip_features import load_tower

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tower, processor, _ = load_tower(args.vision_dir, device)
    tower = tower.to(device=device, dtype=torch.float16).eval()
    rwkv = RWKV7().to(device=device, dtype=torch.float32)
    rwkv.load_checkpoint(args.rwkv_ckpt, verbose=False)
    rwkv.freeze()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    grid_out = args.grid_out or int(ck.get("grid_out", 8))
    named = dict(rwkv.named_parameters())
    for k, v in ck.get("rwkv_partial", {}).items():
        if k in named:
            named[k].data.copy_(v.to(device=named[k].device, dtype=named[k].dtype))
    manager = load_nora(rwkv, ck, device)
    projector = make_projector(ck.get("projector_type", "mlp")).to(device)
    projector.load_state_dict(ck["projector"])
    projector.eval()
    rwkv.eval()

    tok = VocabTrie(args.vocab)
    data = [x for x in json.loads(args.data_json.read_text(encoding="utf-8")) if x["split"] == "val"]
    rng = random.Random(args.seed)
    by_task: dict[str, list[dict]] = {}
    for x in data:
        by_task.setdefault(x["task"], []).append(x)
    selected = []
    for task in sorted(by_task):
        pool = by_task[task]
        rng.shuffle(pool)
        is_ground = bool(COORD_ANS_RE.match(str(pool[0]["answer"]).strip()))
        selected.extend(pool[: args.per_task if is_ground else args.qa_per_task])

    paths = {}
    for ex in selected:
        if ex["image"] not in paths:
            paths[ex["image"]] = len(paths)
    images = []
    for rel in paths:
        with Image.open(CLIENT / rel) as im:
            images.append(im.convert("RGB"))
    vis_all = precompute_vis(images, processor, tower, device, grid_out, batch=32)
    prompts, _ = build_qa_examples(selected, tok)
    del images

    results = {"checkpoint": str(args.checkpoint), "projector_type": ck.get("projector_type", "mlp"),
               "nora_rank": int(ck.get("nora_rank", 0) or 0), "grid_out": grid_out,
               "vis_tokens": grid_out * grid_out, "tasks": {}}
    prefix_ids = tok.encode("User: <img>")
    per_task: dict[str, list[dict]] = {}
    for ex in selected:
        vis_one = vis_all[paths[ex["image"]]:paths[ex["image"]] + 1].to(device=device, dtype=torch.float32)
        mid = tok.encode(f"</img>\n{clean_txt(ex['question'])}\n\nAssistant:")
        pid = prefix_ids + [IMAGE_TOKEN_ID] + mid
        gen = greedy_answer(rwkv, projector, vis_one, pid, tok, max_new=args.max_new)
        per_task.setdefault(ex["task"], []).append({
            "question": ex["question"], "answer": ex["answer"], "generated": gen,
        })

    overall = {"n": 0, "dists": [], "hits": {0.05: 0, 0.10: 0, 0.15: 0}, "unparsed": 0}
    for task, items in per_task.items():
        entry = {"n": len(items)}
        is_ground = bool(COORD_ANS_RE.match(str(items[0]["answer"]).strip()))
        if is_ground:
            dists = []
            hits = {0.05: 0, 0.10: 0, 0.15: 0}
            unparsed = 0
            for it in items:
                gt = parse_coord(it["answer"])
                pr = parse_coord(it["generated"])
                if gt is None or pr is None:
                    unparsed += 1
                    continue
                d = math.hypot(pr[0] - gt[0], pr[1] - gt[1])
                dists.append(d)
                for th in hits:
                    if d <= th:
                        hits[th] += 1
            entry["unparsed"] = unparsed
            if dists:
                entry["mean_dist"] = round(sum(dists) / len(dists), 3)
                entry["acc@0.05"] = round(hits[0.05] / len(items), 3)
                entry["acc@0.10"] = round(hits[0.10] / len(items), 3)
                entry["acc@0.15"] = round(hits[0.15] / len(items), 3)
            overall["n"] += len(items)
            overall["dists"].extend(dists)
            overall["unparsed"] += unparsed
            for th in hits:
                overall["hits"][th] += hits[th]
        else:
            entry["exact"] = round(sum(1 for it in items if norm_text(it["generated"]) == norm_text(it["answer"])) / len(items), 3)
        entry["samples"] = items[:4]
        results["tasks"][task] = entry

    if overall["n"]:
        n = overall["n"]
        results["ground_overall"] = {
            "n": n,
            "unparsed": overall["unparsed"],
            "mean_dist": round(sum(overall["dists"]) / max(1, len(overall["dists"])), 3),
            "acc@0.05": round(overall["hits"][0.05] / n, 3),
            "acc@0.10": round(overall["hits"][0.10] / n, 3),
            "acc@0.15": round(overall["hits"][0.15] / n, 3),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = {k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in results["tasks"].items()}
    if "ground_overall" in results:
        brief["ground_overall"] = results["ground_overall"]
    print(json.dumps(brief, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
