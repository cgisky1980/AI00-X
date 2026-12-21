"""评估 0.1B 候选列表 SFT 的候选选择准确率（教师强制首位数字 token 预测 + 可选贪心生成校验）。

答案首位为单 token（" 1"→284 … " 8"→291），在 prompt 末尾（Assistant: 之后）取 argmax 与目标数字 token 比较；
同时输出平均 NLL/首位 token 准确率，并按 seen/unseen 名称拆分（seen = 目标名在 train 出现）。
用法（在 client/ 下）：
  uv run --no-project --with torch --with torchvision --with transformers --with safetensors \
    --with pillow --with numpy scripts/jev/vision_probe/eval_jev_sft.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/sft_jev_candidate.json \
    --vision-dir .ai00-x-dev/eval/vision-probe/weights/siglip2-base-patch16-384 \
    --rwkv-ckpt .ai00-x-dev/eval/vision-probe/weights/rwkv7-g1d-0.1b-20260129-ctx8192.pth \
    --vocab .ai00-x-dev/eval/vision-probe/vendor_tok/rwkv_vocab_v20230424.txt \
    --checkpoint .ai00-x-dev/eval/vision-probe/jev/sft_candidate/stage2_final.pt \
    --out .ai00-x-dev/eval/vision-probe/jev/sft_candidate/eval_val.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
CLIENT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HERE))

from rwkv_x070 import RWKV7, VocabTrie  # noqa: E402
from train_align import IMAGE_TOKEN_ID, clean_txt, embed_with_image, make_batch, precompute_vis  # noqa: E402
from train_stage2 import build_qa_examples  # noqa: E402
from adapters import load_nora, make_projector  # noqa: E402


def name_key(row: dict) -> str:
    if row.get("target_text"):
        return str(row["target_text"]).strip().lower().replace("_", " ")
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--rwkv-ckpt", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--task", default="", help="只看某个 task（可选，如 jev_candidate_osatlas）")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="只评前 N 条（0=全部）")
    parser.add_argument("--greedy", type=int, default=0, help="额外用贪心生成校验前 N 条（0=不跑）")
    parser.add_argument("--seen-from-data-json", type=Path, default=None,
                        help="按该数据（或自身 train 拆分）统计 seen name 拆分")
    args = parser.parse_args()

    from extract_siglip_features import load_tower

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tower, processor, _ = load_tower(args.vision_dir, device)
    tower = tower.to(device=device, dtype=torch.float16).eval()
    rwkv = RWKV7().to(device=device, dtype=torch.float32)
    rwkv.load_checkpoint(args.rwkv_ckpt, verbose=False)
    rwkv.freeze()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    grid_out = int(ck.get("grid_out", 12))
    named = dict(rwkv.named_parameters())
    for k, v in ck.get("rwkv_partial", {}).items():
        if k in named:
            named[k].data.copy_(v.to(device=named[k].device, dtype=named[k].dtype))
    load_nora(rwkv, ck, device)
    projector = make_projector(ck.get("projector_type", "mlp")).to(device)
    projector.load_state_dict(ck["projector"])
    projector.eval()
    rwkv.eval()
    tok = VocabTrie(args.vocab)

    all_rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    train_names = {name_key(r) for r in all_rows if r["split"] == "train" and name_key(r)}
    rows = [r for r in all_rows if r["split"] == args.split and (not args.task or r.get("task") == args.task)]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no rows matched split/task")
    print(f"eval rows={len(rows)} split={args.split} task={args.task or 'all'} grid={grid_out}", flush=True)

    paths, path_idx = [], {}
    for r in rows:
        if r["image"] not in path_idx:
            path_idx[r["image"]] = len(paths)
            paths.append(r["image"])
    pil_imgs = []
    for rel in paths:
        with Image.open(CLIENT / rel) as im:
            pil_imgs.append(im.convert("RGB"))
    t0 = time.perf_counter()
    vis_all = precompute_vis(pil_imgs, processor, tower, device, grid_out, batch=32)
    print(f"vision cache: {len(paths)} imgs sec={time.perf_counter() - t0:.0f}", flush=True)
    del pil_imgs

    exs = [{"question": clean_txt(r["question"]), "answer": r["answer"]} for r in rows]
    prompts, answers = build_qa_examples(exs, tok)
    img_idx = [path_idx[r["image"]] for r in rows]
    digit_ids = {str(d): tok.encode(f" {d}")[0] for d in range(1, 9)}
    gold_ids = torch.tensor([digit_ids[r["answer"]] for r in rows], dtype=torch.long)

    preds, losses, correct = [], [], []
    with torch.no_grad():
        for start in range(0, len(rows), args.batch):
            idx = list(range(start, min(start + args.batch, len(rows))))
            vis = vis_all[torch.tensor([img_idx[i] for i in idx], dtype=torch.long)].to(device=device, dtype=torch.float32)
            input_ids, label_ids = make_batch(idx, prompts, answers, rwkv)
            input_ids, label_ids = input_ids.to(device), label_ids.to(device)
            vis_emb = projector(vis)
            x, labels_full = embed_with_image(rwkv, input_ids, label_ids, vis_emb)
            v_first = torch.zeros_like(x)
            for block in rwkv.blocks:
                x, v_first = block(x, v_first)
            hidden = rwkv.ln_out(x)
            # 每行真实 prompt 末位位置：labels_full 从 -100 变有效的前一位（image 展开 144 列）
            valid = (labels_full != -100).long()
            first_valid = valid.argmax(dim=1)  # answer 首个 token 的位置
            last_prompt_pos = first_valid - 1
            logits = rwkv.head(hidden[torch.arange(len(idx), device=device), last_prompt_pos]).float()
            gold = gold_ids[idx].to(device)
            loss = torch.nn.functional.cross_entropy(logits, gold, reduction="sum")
            losses.append(float(loss))
            pred = logits.argmax(dim=-1).cpu()
            preds.extend(pred.tolist())
            correct.extend((pred == gold.cpu()).tolist())

    n = len(rows)
    avg_loss = sum(losses) / max(1, n)
    # 拆分 seen / unseen（名称）
    seen_mask = torch.tensor([name_key(r) in train_names for r in rows])
    correct_t = torch.tensor(correct)
    res = {
        "checkpoint": str(args.checkpoint), "rows": n,
        "top1": round(float(correct_t.float().mean()), 4),
        "loss": round(avg_loss, 4), "ppl": round(math.exp(min(avg_loss, 20)), 2),
        "seen_rows": int(seen_mask.sum()), "unseen_rows": int((~seen_mask).sum()),
        "seen_top1": round(float(correct_t[seen_mask].float().mean()), 4) if seen_mask.any() else None,
        "unseen_top1": round(float(correct_t[~seen_mask].float().mean()), 4) if (~seen_mask).any() else None,
        "by_task": {t: round(float(correct_t[[i for i, r in enumerate(rows) if r.get("task") == t]].float().mean()), 4)
                    for t in sorted({r.get("task", "") for r in rows})},
    }
    if args.greedy:
        g = rows[: args.greedy]
        gen_hits = 0
        from train_stage2 import greedy_answer
        prefix = tok.encode("User: <img>")
        for i, r in enumerate(g):
            prompt_ids = prefix + [IMAGE_TOKEN_ID] + tok.encode("</img>\n" + clean_txt(r["question"]) + "\n\nAssistant:")
            vis_one = vis_all[torch.tensor([path_idx[r["image"]]], dtype=torch.long)].to(device=device, dtype=torch.float32)
            gen = greedy_answer(rwkv, projector, vis_one, prompt_ids, tok, max_new=8)
            if gen.strip() == r["answer"]:
                gen_hits += 1
        res["greedy"] = {"n": len(g), "exact": round(gen_hits / max(1, len(g)), 4)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
