"""GLM 式阶段一对齐：冻结 SigLIP2-Base 视觉塔 + 冻结 RWKV-7 G1D 0.1B，只训 MLP projector。

训练目标（按用户口径）：图像 token + 文字问题 token → 生成回答（teacher-forced，仅回答 token 计 loss）。
数据：Flickr8k（6000 训练图 ×5 描述=30k QA 对；1000 验证图×5）；问题模板随机挑选，回答=图片描述。

用法（在 client/ 下）：
  uv run --no-project --with torch --with torchvision --with transformers --with safetensors \
    --with pillow --with numpy --with pyarrow --default-index https://pypi.org/simple \
    --index https://download.pytorch.org/whl/cu128 scripts/jev/vision_probe/train_align.py \
    --train-parquet .ai00-x-dev/eval/vision-probe/align/flickr8k/train-0.parquet,.ai00-x-dev/eval/vision-probe/align/flickr8k/train-1.parquet \
    --val-parquet .ai00-x-dev/eval/vision-probe/align/flickr8k/val.parquet \
    --vision-dir .ai00-x-dev/eval/vision-probe/weights/siglip2-base-patch16-384 \
    --rwkv-ckpt .ai00-x-dev/eval/vision-probe/weights/rwkv7-g1d-0.1b-20260129-ctx8192.pth \
    --vocab .ai00-x-dev/eval/vision-probe/vendor_tok/rwkv_vocab_v20230424.txt \
    --out-dir .ai00-x-dev/eval/vision-probe/align/run1 --max-steps 2000 --batch 8
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rwkv_x070 import RWKV7, VocabTrie  # noqa: E402

QUESTIONS = [
    "Describe the image.",
    "What is happening in this image?",
    "What can you see in the picture?",
    "Give a short description of the image.",
    "Explain what this picture shows.",
]


class Projector(nn.Module):
    def __init__(self, d_in: int = 768, d_hidden: int = 1024, d_out: int = 768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def load_image_rows(paths: list[Path]):
    import pyarrow.parquet as pq
    from PIL import Image

    images, captions = [], []
    for path in paths:
        table = pq.read_table(path, columns=["image", "caption_0", "caption_1", "caption_2", "caption_3", "caption_4"])
        for i in range(table.num_rows):
            raw = table["image"][i].as_py()["bytes"]
            with Image.open(io.BytesIO(raw)) as img:
                images.append(img.convert("RGB"))
            captions.append([str(table[f"caption_{j}"][i].as_py()).strip() for j in range(5)])
    return images, captions


IMAGE_TOKEN_ID = 65535  # 图像占位符（emb 65536 行，分词器不会产出该 id）


def clean_txt(text: str) -> str:
    """官方 G1x 模板要求：正文不允许空行（\\n\\n 只做块分隔）。"""
    return re.sub(r"\n{2,}", "\n", text.replace("\r\n", "\n")).strip()


def build_examples(captions, tok: VocabTrie, seed: int = 0):
    """官方 RWKV-7 G1x chat 模板 + `<img>…</img>` 包裹视觉 token + `\\n\\nUser:` 回合终止：

        User: <img><image></img>
        {question}

        Assistant: {answer}

        User:

    - `<img>` / `</img>` 为普通文本（分词成普通 token）；`<image>` = 占位 token（IMAGE_TOKEN_ID），
      训练时在该位置展开为 64 个投影视觉 token
    - 生成点停在 `Assistant:`；回答块以 " " 接描述（模板 `Assistant: xxx`）
    - 终止：回答后接 `\\n\\nUser:`；监督范围 = " {answer}\\n\\nUser:"（含终止符）
    返回 (prompt_ids, answer_ids)。
    """
    rng = random.Random(seed)
    prefix_ids = tok.encode("User: <img>")  # 固定前缀，占位符位置 = len(prefix_ids)
    prompts, answers = [], []
    for caps in captions:
        for cap in caps:
            q = QUESTIONS[rng.randrange(len(QUESTIONS))]
            mid_ids = tok.encode(f"</img>\n{clean_txt(q)}\n\nAssistant:")
            ans_ids = tok.encode(f" {clean_txt(cap)}\n\nUser:")
            prompts.append(prefix_ids + [IMAGE_TOKEN_ID] + mid_ids)
            answers.append(ans_ids)
    return prompts, answers


def embed_with_image(rwkv, input_ids, label_ids, vis_emb):
    """在 `<image>` 占位符位置展开投影后的视觉 token，并同步展开 labels 掩码。"""
    emb = rwkv.emb(input_ids)
    mask = input_ids == IMAGE_TOKEN_ID
    pos = int(mask[0].float().argmax().item())
    if not (bool(mask[:, pos].all()) and int(mask.sum(dim=1).max().item()) == 1):
        raise ValueError("image placeholder mismatch in batch")
    x = torch.cat([emb[:, :pos], vis_emb, emb[:, pos + 1:]], dim=1)
    labels = torch.cat([
        label_ids[:, :pos],
        torch.full((label_ids.shape[0], vis_emb.shape[1]), -100, dtype=label_ids.dtype, device=label_ids.device),
        label_ids[:, pos + 1:],
    ], dim=1)
    return x, labels


def make_batch(indices, prompts, answers, rwkv, tok_vec_emb=None):
    """返回 input_ids (B,T), labels (B,T)，labels 仅在回答 token 处有值。"""
    seqs, labels = [], []
    for i in indices:
        p, a = prompts[i], answers[i]
        ids = p + a
        lab = [-100] * len(p) + a
        seqs.append(ids)
        labels.append(lab)
    width = max(len(s) for s in seqs)
    B = len(seqs)
    input_ids = torch.zeros(B, width, dtype=torch.long)
    label_ids = torch.full((B, width), -100, dtype=torch.long)
    for b, (s, l) in enumerate(zip(seqs, labels)):
        input_ids[b, :len(s)] = torch.tensor(s, dtype=torch.long)
        label_ids[b, :len(s)] = torch.tensor(l, dtype=torch.long)
    return input_ids, label_ids


def vision_tokens_batch(images, processor, tower, device, grid_out: int):
    pixel = processor(images=images, return_tensors="pt")["pixel_values"].to(device, dtype=torch.float16)
    with torch.inference_mode():
        out = tower(pixel_values=pixel)
        tokens = out.last_hidden_state.float()  # (B, 576, 768)
    B, L, D = tokens.shape
    g = int(round(L ** 0.5))
    x = tokens.view(B, g, g, D).permute(0, 3, 1, 2)
    if grid_out != g:
        factor = g // grid_out
        x = torch.nn.functional.avg_pool2d(x, kernel_size=factor, stride=factor)
    return x.flatten(2).permute(0, 2, 1).contiguous()  # (B, grid_out^2, D)


def precompute_vis(images, processor, tower, device, grid_out, batch=32):
    outs = []
    for off in range(0, len(images), batch):
        chunk = images[off:off + batch]
        outs.append(vision_tokens_batch(chunk, processor, tower, device, grid_out).half().cpu())
    return torch.cat(outs, dim=0)


def forward_loss(rwkv, projector, input_ids, label_ids, vis_feats, use_checkpoint=True):
    vis_emb = projector(vis_feats)
    x, labels_full = embed_with_image(rwkv, input_ids, label_ids, vis_emb)
    v_first = torch.zeros_like(x)
    for block in rwkv.blocks:
        if use_checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            x, v_first = checkpoint(block, x, v_first, use_reentrant=False)
        else:
            x, v_first = block(x, v_first)
    hidden = rwkv.ln_out(x)
    logits = rwkv.head(hidden[:, :-1, :]).float()
    labels = labels_full[:, 1:].to(logits.device)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100,
    )
    return loss


@torch.no_grad()
def evaluate(rwkv, projector, val_data, tok, processor, tower, device, grid_out, batch_size, limit, seed=0, vis_cache=None):
    images, captions = val_data
    prompts, answers = build_examples(captions, tok, seed=seed)
    total_loss, total_tokens = 0.0, 0
    order = list(range(len(prompts)))
    if limit:
        order = order[:limit]
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        img_idx = [i // 5 for i in idx]
        if vis_cache is not None:
            vis = vis_cache[torch.tensor(img_idx, device=vis_cache.device)].float()
        else:
            vis = vision_tokens_batch([images[j] for j in img_idx], processor, tower, device, grid_out)
        input_ids, label_ids = make_batch(idx, prompts, answers, rwkv)
        input_ids, label_ids = input_ids.to(device), label_ids.to(device)
        x, labels_full = embed_with_image(rwkv, input_ids, label_ids, projector(vis))
        v_first = torch.zeros_like(x)
        for block in rwkv.blocks:
            x, v_first = block(x, v_first)
        logits = rwkv.head(rwkv.ln_out(x)[:, :-1, :]).float()
        labels = labels_full[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100, reduction="sum")
        n = int((labels != -100).sum())
        total_loss += float(loss)
        total_tokens += n
    avg = total_loss / max(1, total_tokens)
    return {"loss": round(avg, 4), "ppl": round(math.exp(min(avg, 20)), 2), "tokens": total_tokens}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-parquet", type=str, required=True)
    parser.add_argument("--val-parquet", type=str, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--rwkv-ckpt", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--grid-out", type=int, default=8, help="视觉 token 网格：8→64 token，12→144 token")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-limit", type=int, default=100, help="验证用 caption 条数（0=全部 5000）")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--start-step", type=int, default=0, help="续训起始步（配合 --resume）")
    parser.add_argument("--benchmark", type=int, default=0, help="只跑 N 步测速")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--no-vis-cache", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    from extract_siglip_features import load_tower

    tower, processor, _ = load_tower(args.vision_dir, device)
    tower = tower.to(device=device, dtype=torch.float16).eval()
    for p in tower.parameters():
        p.requires_grad_(False)

    rwkv = RWKV7()
    info = rwkv.load_checkpoint(args.rwkv_ckpt)
    rwkv = rwkv.to(device=device, dtype=torch.float32).eval()
    rwkv.freeze()

    tok = VocabTrie(args.vocab)
    print("loading train data...", flush=True)
    train_paths = [Path(x) for x in args.train_parquet.split(",") if x.strip()]
    images, captions = load_image_rows(train_paths)
    prompts, answers = build_examples(captions, tok, seed=0)
    print(f"train images={len(images)} examples={len(prompts)} grid={args.grid_out} tokens={args.grid_out ** 2}", flush=True)
    val_data = load_image_rows([args.val_parquet])

    # 预计算视觉 token 缓存（冻结视觉塔只跑一遍）
    vis_train = vis_val = None
    if not args.no_vis_cache:
        t0 = time.perf_counter()
        vis_train = precompute_vis(images, processor, tower, device, args.grid_out, batch=32)
        vis_val = precompute_vis(val_data[0], processor, tower, device, args.grid_out, batch=32)
        print(f"vision cache ready: train={tuple(vis_train.shape)} val={tuple(vis_val.shape)} "
              f"sec={time.perf_counter() - t0:.0f} vram={torch.cuda.memory_allocated() / 1e9:.2f}GB", flush=True)

    projector = Projector().to(device)
    if args.resume and args.resume.is_file():
        projector.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=True))
        print("resumed projector from", args.resume, flush=True)
    opt = torch.optim.AdamW(projector.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_at(step_idx: int) -> float:
        ratio = min(1.0, max(0.0, step_idx / max(1, args.max_steps)))
        return args.lr * 0.1 + (args.lr - args.lr * 0.1) * 0.5 * (1.0 + math.cos(math.pi * ratio))

    rng = random.Random(args.seed + args.start_step)
    log_path = out_dir / "train_log.jsonl"
    log_file = log_path.open("a", encoding="utf-8")
    step = args.start_step
    t_start = time.perf_counter()
    running = []
    while step < args.max_steps:
        cur_lr = lr_at(step)
        for group in opt.param_groups:
            group["lr"] = cur_lr
        idx = [rng.randrange(len(prompts)) for _ in range(args.batch)]
        img_idx = [i // 5 for i in idx]
        if vis_train is not None:
            vis_all = vis_train
            vis = vis_all[torch.tensor(img_idx)].to(device=device, dtype=torch.float32)
        else:
            vis = vision_tokens_batch([images[j] for j in img_idx], processor, tower, device, args.grid_out)
        input_ids, label_ids = make_batch(idx, prompts, answers, rwkv)
        input_ids, label_ids = input_ids.to(device), label_ids.to(device)
        projector.train()
        loss = forward_loss(rwkv, projector, input_ids, label_ids, vis, use_checkpoint=not args.no_checkpoint)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
        opt.step()
        step += 1
        running.append(float(loss.detach()))
        if step % 20 == 0 or step == args.start_step + 1:
            avg = sum(running[-20:]) / len(running[-20:])
            elapsed = time.perf_counter() - t_start
            rec = {"step": step, "loss": round(avg, 4), "ppl": round(math.exp(min(avg, 20)), 2),
                   "lr": round(cur_lr, 6), "sec": round(elapsed, 1),
                   "sec_per_step": round(elapsed / max(1, step - args.start_step), 3),
                   "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else 0}
            log_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_file.flush()
            print(json.dumps(rec), flush=True)
        if args.benchmark and step >= args.benchmark:
            print("benchmark done", flush=True)
            return
        if args.val_every and step % args.val_every == 0:
            projector.eval()
            val_m = evaluate(rwkv, projector, val_data, tok, processor, tower, device, args.grid_out,
                             args.batch, args.val_limit, seed=1,
                             vis_cache=None if vis_val is None else vis_val.to(device))
            rec = {"step": step, "val": val_m}
            log_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_file.flush()
            print("VAL", json.dumps(rec), flush=True)
        if args.save_every and step % args.save_every == 0:
            torch.save(projector.state_dict(), out_dir / f"projector_step{step}.pt")
    torch.save(projector.state_dict(), out_dir / "projector_final.pt")
    meta = {
        "vision": "google/siglip2-base-patch16-384 (frozen)",
        "text": "rwkv7-g1d-0.1b-20260129-ctx8192.pth (frozen)",
        "grid_out": args.grid_out, "vis_tokens": args.grid_out ** 2,
        "train_examples": len(prompts), "steps": step, "batch": args.batch, "lr": args.lr,
        "seconds": round(time.perf_counter() - t_start, 1),
        "rwkv_missing": len(info["missing"]), "rwkv_unexpected": len(info["unexpected"]),
    }
    (out_dir / "align_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
