"""阶段二：中文 + UI 指令微调（从阶段一对齐的 projector 继续，冻结视觉塔）。

可训练：projector + 可选最后 N 个 RWKV block 与 ln_out（--unfreeze-last N）。
数据：stage2/data.json（图像 + 中文/UI 问题 → 回答；官方模板 + <img> 包裹 + \\n\\nUser: 终止）。
用法（在 client/ 下）：
  uv run --no-project --with torch --with torchvision --with transformers --with safetensors \
    --with pillow --with numpy --with pyarrow --default-index https://pypi.org/simple \
    --index https://download.pytorch.org/whl/cu128 scripts/jev/vision_probe/train_stage2.py \
    --out-dir .ai00-x-dev/eval/vision-probe/stage2/run1 --resume-projector \
      .ai00-x-dev/eval/vision-probe/align/align_v2/projector_final.pt --unfreeze-last 2 \
    --max-steps 350 --batch 24 --lr 5e-4 --benchmark 2
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
CLIENT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HERE))

from rwkv_x070 import RWKV7, VocabTrie  # noqa: E402
from train_align import (IMAGE_TOKEN_ID, clean_txt, embed_with_image,  # noqa: E402
                         make_batch, precompute_vis, vision_tokens_batch)
from adapters import NoRAManager, load_nora, make_projector  # noqa: E402


def build_qa_examples(examples, tok: VocabTrie):
    prefix = tok.encode("User: <img>")
    prompts, answers = [], []
    for ex in examples:
        mid = tok.encode(f"</img>\n{clean_txt(ex['question'])}\n\nAssistant:")
        ans = tok.encode(f" {clean_txt(ex['answer'])}\n\nUser:")
        prompts.append(prefix + [IMAGE_TOKEN_ID] + mid)
        answers.append(ans)
    return prompts, answers


def forward_loss(rwkv, projector, input_ids, label_ids, vis_feats):
    vis_emb = projector(vis_feats)
    x, labels_full = embed_with_image(rwkv, input_ids, label_ids, vis_emb)
    v_first = torch.zeros_like(x)
    for block in rwkv.blocks:
        x, v_first = block(x, v_first)
    logits = rwkv.head(rwkv.ln_out(x)[:, :-1, :]).float()
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels_full[:, 1:].reshape(-1), ignore_index=-100)


@torch.no_grad()
def eval_loss(rwkv, projector, prompts, answers, get_vis, img_idx, batch=16):
    rwkv.eval()
    total_loss, total_tok = 0.0, 0
    for start in range(0, len(prompts), batch):
        idx = list(range(start, min(start + batch, len(prompts))))
        vis = get_vis([img_idx[i] for i in idx])
        input_ids, label_ids = make_batch(idx, prompts, answers, rwkv)
        device = next(projector.parameters()).device
        input_ids, label_ids = input_ids.to(device), label_ids.to(device)
        vis_emb = projector(vis)
        x, labels_full = embed_with_image(rwkv, input_ids, label_ids, vis_emb)
        v_first = torch.zeros_like(x)
        for block in rwkv.blocks:
            x, v_first = block(x, v_first)
        logits = rwkv.head(rwkv.ln_out(x)[:, :-1, :]).float()
        labels = labels_full[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                                 ignore_index=-100, reduction="sum")
        total_loss += float(loss)
        total_tok += int((labels != -100).sum())
    rwkv.train()
    avg = total_loss / max(1, total_tok)
    return round(avg, 4), round(math.exp(min(avg, 20)), 2)


@torch.no_grad()
def greedy_answer(rwkv, projector, vis_one, prompt_ids, tok, max_new=32):
    device = vis_one.device
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None, :]
    emb = rwkv.emb(ids)
    pos = int((ids[0] == IMAGE_TOKEN_ID).nonzero()[0].item())
    seq = torch.cat([emb[:, :pos], projector(vis_one), emb[:, pos + 1:]], dim=1)
    generated = []
    text = ""
    for _ in range(max_new):
        x = seq
        v_first = torch.zeros_like(x)
        for block in rwkv.blocks:
            x, v_first = block(x, v_first)
        logits = rwkv.head(rwkv.ln_out(x[:, -1:, :])).float()[0, -1]
        nxt = int(logits.argmax())
        if nxt == 0:
            break
        generated.append(nxt)
        text = tok.decode(generated)
        if "\n\nUser:" in text:
            text = text.split("\n\nUser:")[0]
            break
        seq = torch.cat([seq, rwkv.emb(torch.tensor([[nxt]], dtype=torch.long, device=device))], dim=1)
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--rwkv-ckpt", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--resume-projector", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None,
                        help="阶段二存档（含 projector + rwkv_partial），优先于 --resume-projector")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--projector-type", choices=["mlp", "linear", "affine", "none"], default="mlp",
                        help="视觉投影器档位；mlp=阶段一 768→1024→768，linear=768→768，affine=LayerNorm，none=直接视觉 token")
    parser.add_argument("--nora-rank", type=int, default=0,
                        help="NoRA rank（0=关闭）；挂在 12 层 6 个投影目标上，A 用 unit-column 初始化、B 置零")
    parser.add_argument("--nora-lr", type=float, default=None, help="NoRA 参数学习率（默认同 --lr）")
    parser.add_argument("--nora-seed", type=int, default=1234)
    parser.add_argument("--grid-out", type=int, default=8)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max-steps", type=int, default=350)
    parser.add_argument("--unfreeze-last", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=150)
    parser.add_argument("--vision-mode", choices=["auto", "cache", "dynamic"], default="auto",
                        help="auto: 唯一图片数≤阈值且缓存≤4GB 时预计算，否则按 batch 现算视觉塔")
    parser.add_argument("--vision-cache-max", type=int, default=1200)
    parser.add_argument("--benchmark", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    from extract_siglip_features import load_tower

    tower, processor, _ = load_tower(args.vision_dir, device)
    tower = tower.to(device=device, dtype=torch.float16).eval()
    for p in tower.parameters():
        p.requires_grad_(False)

    rwkv = RWKV7().to(device=device, dtype=torch.float32)
    rwkv.load_checkpoint(args.rwkv_ckpt, verbose=False)
    rwkv.freeze()
    unfrozen = []
    if args.unfreeze_last > 0:
        for i in range(max(0, len(rwkv.blocks) - args.unfreeze_last), len(rwkv.blocks)):
            for name, p in rwkv.blocks[i].named_parameters():
                p.requires_grad_(True)
                unfrozen.append((f"blocks.{i}.{name}", p))
        for name, p in rwkv.ln_out.named_parameters():
            p.requires_grad_(True)
            unfrozen.append((f"ln_out.{name}", p))

    tok = VocabTrie(args.vocab)
    data = json.loads(args.data_json.read_text(encoding="utf-8"))
    train_ex = [x for x in data if x["split"] == "train"]
    val_ex = [x for x in data if x["split"] == "val"]
    print(f"train={len(train_ex)} val={len(val_ex)} unfrozen={len(unfrozen)} params={sum(p.numel() for _, p in unfrozen) / 1e6:.1f}M", flush=True)

    # 图像路径 → 唯一索引；视觉特征：小数据预计算缓存 / 大数据按 batch 现算
    paths = []
    path_idx = {}
    for ex in data:
        if ex["image"] not in path_idx:
            path_idx[ex["image"]] = len(paths)
            paths.append(ex["image"])
    train_prompts, train_answers = build_qa_examples(train_ex, tok)
    train_img_idx = [path_idx[x["image"]] for x in train_ex]
    val_prompts, val_answers = build_qa_examples(val_ex, tok)
    val_img_idx = [path_idx[x["image"]] for x in val_ex]

    mode = args.vision_mode
    if mode == "auto":
        est_gb = len(paths) * (args.grid_out ** 2) * 768 * 2 / 1e9
        mode = "cache" if (len(paths) <= args.vision_cache_max and est_gb <= 4.0) else "dynamic"

    if mode == "cache":
        pil_images = []
        for rel in paths:
            with Image.open(CLIENT / rel) as im:
                pil_images.append(im.convert("RGB"))
        t0 = time.perf_counter()
        vis_all = precompute_vis(pil_images, processor, tower, device, args.grid_out, batch=32)
        print(f"vision cache: {len(paths)} images shape={tuple(vis_all.shape)} sec={time.perf_counter() - t0:.0f}", flush=True)
        del pil_images

        def get_vis(indices):
            return vis_all[torch.tensor(indices, dtype=torch.long)].to(device=device, dtype=torch.float32)
    else:
        print(f"vision dynamic: {len(paths)} unique images, tower computed per batch", flush=True)

        def get_vis(indices):
            imgs = []
            for idx in indices:
                with Image.open(CLIENT / paths[idx]) as im:
                    imgs.append(im.convert("RGB"))
            feats = vision_tokens_batch(imgs, processor, tower, device, args.grid_out)
            return feats.float()

    projector = make_projector(args.projector_type).to(device)
    nora = None
    if args.resume_checkpoint:
        ck = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        ck_ptype = ck.get("projector_type", "mlp")
        if ck_ptype != args.projector_type:
            raise SystemExit(f"checkpoint projector_type={ck_ptype} != --projector-type {args.projector_type}")
        projector.load_state_dict(ck["projector"])
        named = dict(rwkv.named_parameters())
        restored = 0
        for k, v in ck.get("rwkv_partial", {}).items():
            if k in named:
                named[k].data.copy_(v.to(device=named[k].device, dtype=named[k].dtype))
                restored += 1
        if int(ck.get("nora_rank", 0) or 0) > 0:
            nora = load_nora(rwkv, ck, device)
        print(f"resumed stage2 checkpoint: projector({ck_ptype}) + {restored} partial tensors + "
              f"nora_rank={int(ck.get('nora_rank', 0) or 0)}", flush=True)
    elif args.resume_projector:
        if args.projector_type != "mlp":
            raise SystemExit("--resume-projector 只适用于 projector-type=mlp（阶段一 MLP 权重）")
        projector.load_state_dict(torch.load(args.resume_projector, map_location="cpu", weights_only=True))
    else:
        print(f"fresh init: projector_type={args.projector_type}", flush=True)
    if args.nora_rank > 0 and nora is None:
        nora = NoRAManager().install(rwkv, args.nora_rank, seed=args.nora_seed).to(device)
    params = [{"params": list(projector.parameters()), "lr": args.lr, "weight_decay": 0.01}]
    if nora is not None:
        params.append({"params": list(nora.adapters.parameters()),
                       "lr": args.nora_lr if args.nora_lr is not None else args.lr, "weight_decay": 0.0})
    if unfrozen:
        params.append({"params": [p for _, p in unfrozen], "lr": args.lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW([g for g in params if g["params"]])
    trainable_m = sum(p.numel() for g in opt.param_groups for p in g["params"]) / 1e6
    print(f"trainable={trainable_m:.2f}M (projector={sum(p.numel() for p in projector.parameters()) / 1e3:.0f}k, "
          f"nora={sum(p.numel() for p in nora.adapters.parameters()) / 1e6 if nora else 0:.2f}M, "
          f"unfrozen={sum(p.numel() for _, p in unfrozen) / 1e6:.2f}M)", flush=True)

    def lr_at(step_idx):
        ratio = min(1.0, max(0.0, step_idx / max(1, args.max_steps)))
        return args.lr * 0.1 + (args.lr - args.lr * 0.1) * 0.5 * (1 + math.cos(math.pi * ratio))

    log_path = out_dir / "train_log.jsonl"
    log_file = log_path.open("a", encoding="utf-8")
    step = 0
    t_start = time.perf_counter()
    running = []
    rwkv.train()
    projector.train()
    while step < args.max_steps:
        cur_lr = lr_at(step)
        for group in opt.param_groups:
            group["lr"] = cur_lr
        pick = [rng.randrange(len(train_ex)) for _ in range(args.batch)]
        vis = get_vis([train_img_idx[i] for i in pick])
        input_ids, label_ids = make_batch(pick, train_prompts, train_answers, rwkv)
        input_ids, label_ids = input_ids.to(device), label_ids.to(device)
        loss = forward_loss(rwkv, projector, input_ids, label_ids, vis)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        step += 1
        running.append(float(loss.detach()))
        if step % 10 == 0 or step == 1:
            avg = sum(running[-10:]) / len(running[-10:])
            elapsed = time.perf_counter() - t_start
            rec = {"step": step, "loss": round(avg, 4), "ppl": round(math.exp(min(avg, 20)), 2),
                   "lr": round(cur_lr, 6), "sec": round(elapsed, 1),
                   "sec_per_step": round(elapsed / step, 2),
                   "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else 0}
            log_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_file.flush()
            print(json.dumps(rec), flush=True)
        if args.benchmark and step >= args.benchmark:
            print("benchmark done", flush=True)
            return
        if args.save_every and step % args.save_every == 0:
            ckpt = {"projector": projector.state_dict(), "projector_type": args.projector_type,
                    "nora": nora.adapters.state_dict() if nora is not None else {},
                    "nora_rank": args.nora_rank, "nora_targets": list(nora.targets) if nora is not None else [],
                    "rwkv_partial": {k: p.detach().cpu() for k, p in unfrozen},
                    "unfreeze_last": args.unfreeze_last, "grid_out": args.grid_out}
            torch.save(ckpt, out_dir / f"stage2_step{step}.pt")

    ckpt = {"projector": projector.state_dict(), "projector_type": args.projector_type,
            "nora": nora.adapters.state_dict() if nora is not None else {},
            "nora_rank": args.nora_rank, "nora_targets": list(nora.targets) if nora is not None else [],
            "rwkv_partial": {k: p.detach().cpu() for k, p in unfrozen},
            "unfreeze_last": args.unfreeze_last, "grid_out": args.grid_out}
    torch.save(ckpt, out_dir / "stage2_final.pt")

    # 验证 loss + 贪心样例
    projector.eval()
    val_loss, val_ppl = eval_loss(rwkv, projector, val_prompts, val_answers, get_vis, val_img_idx)
    prefix_ids = tok.encode("User: <img>")
    samples = []
    seen_tasks = set()
    for i, ex in enumerate(val_ex):
        task = ex["task"]
        if task in seen_tasks:
            continue
        seen_tasks.add(task)
        prompt_ids = prefix_ids + [IMAGE_TOKEN_ID] + tok.encode(f"</img>\n{clean_txt(ex['question'])}\n\nAssistant:")
        vis_one = get_vis([val_img_idx[i]])
        gen = greedy_answer(rwkv, projector, vis_one, prompt_ids, tok)
        samples.append({"task": task, "question": ex["question"], "answer": ex["answer"], "generated": gen})
        if len(samples) >= 4:
            break
    meta = {"steps": step, "train_examples": len(train_ex), "val_examples": len(val_ex),
            "val_loss": val_loss, "val_ppl": val_ppl, "samples": samples,
            "unfreeze_last": args.unfreeze_last, "lr": args.lr, "batch": args.batch,
            "grid_out": args.grid_out, "vision_mode": mode, "unique_images": len(paths),
            "projector_type": args.projector_type, "nora_rank": args.nora_rank,
            "seconds": round(time.perf_counter() - t_start, 1)}
    (out_dir / "eval.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
