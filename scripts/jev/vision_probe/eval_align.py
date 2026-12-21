"""对齐训练后评测：验证集 loss/ppl + 贪心生成样例（官方模板 + <img>…</img> 图像包裹）。

prompt：`User: <img><image></img>\nDescribe the image.\n\nAssistant:`；生成到出现 `\n\nUser:` 停。

用法（在 client/ 下）：
  uv run --no-project --with torch --with torchvision --with transformers --with safetensors \
    --with pillow --with numpy --with pyarrow --default-index https://pypi.org/simple \
    --index https://download.pytorch.org/whl/cu128 scripts/jev/vision_probe/eval_align.py \
    --val-parquet .ai00-x-dev/eval/vision-probe/align/flickr8k/val.parquet \
    --vision-dir .ai00-x-dev/eval/vision-probe/weights/siglip2-base-patch16-384 \
    --rwkv-ckpt .ai00-x-dev/eval/vision-probe/weights/rwkv7-g1d-0.1b-20260129-ctx8192.pth \
    --vocab .ai00-x-dev/eval/vision-probe/vendor_tok/rwkv_vocab_v20230424.txt \
    --projector .ai00-x-dev/eval/vision-probe/align/align_v2/projector_final.pt \
    --out .ai00-x-dev/eval/vision-probe/align/align_v2/eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rwkv_x070 import RWKV7, VocabTrie  # noqa: E402
from train_align import (IMAGE_TOKEN_ID, Projector, build_examples, embed_with_image,  # noqa: E402
                         load_image_rows, make_batch, precompute_vis)


@torch.no_grad()
def greedy_generate(rwkv, projector, vis_one, prompt_ids, tok, max_new=40):
    """vis_one: (1,64,768) float32；返回 (生成 token 列表, 解码文本)。"""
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
    return generated, text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-parquet", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--rwkv-ckpt", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--projector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid-out", type=int, default=8)
    parser.add_argument("--val-limit", type=int, default=200)
    parser.add_argument("--gen-samples", type=int, default=6)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from extract_siglip_features import load_tower

    tower, processor, _ = load_tower(args.vision_dir, device)
    tower = tower.to(device=device, dtype=torch.float16).eval()
    rwkv = RWKV7().to(device=device, dtype=torch.float32).eval()
    rwkv.load_checkpoint(args.rwkv_ckpt, verbose=False)
    rwkv.freeze()
    tok = VocabTrie(args.vocab)
    projector = Projector().to(device)
    projector.load_state_dict(torch.load(args.projector, map_location="cpu", weights_only=True))
    projector.eval()

    images, captions = load_image_rows([args.val_parquet])
    vis_all = precompute_vis(images, processor, tower, device, args.grid_out, batch=32)
    prompts, answers = build_examples(captions, tok, seed=1)

    # 验证 loss（teacher-forced，官方模板 + 占位符展开）
    order = list(range(min(len(prompts), args.val_limit)))
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(order), 16):
        idx = order[start:start + 16]
        img_idx = [i // 5 for i in idx]
        vis = vis_all[torch.tensor(img_idx)].to(device=device, dtype=torch.float32)
        input_ids, label_ids = make_batch(idx, prompts, answers, rwkv)
        input_ids, label_ids = input_ids.to(device), label_ids.to(device)
        x, labels_full = embed_with_image(rwkv, input_ids, label_ids, projector(vis))
        v_first = torch.zeros_like(x)
        for block in rwkv.blocks:
            x, v_first = block(x, v_first)
        logits = rwkv.head(rwkv.ln_out(x)[:, :-1, :]).float()
        labels = labels_full[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                                 ignore_index=-100, reduction="sum")
        total_loss += float(loss)
        total_tokens += int((labels != -100).sum())
    avg = total_loss / max(1, total_tokens)

    # 生成样例
    prefix_ids = tok.encode("User: <img>")
    mid_ids = tok.encode("</img>\nDescribe the image.\n\nAssistant:")
    prompt_ids = prefix_ids + [IMAGE_TOKEN_ID] + mid_ids
    samples = []
    for i in range(args.gen_samples):
        vis_one = vis_all[i:i + 1].to(device=device, dtype=torch.float32)
        ids, text = greedy_generate(rwkv, projector, vis_one, prompt_ids, tok)
        samples.append({
            "image_index": i,
            "prompt": "User: <img><image></img>\nDescribe the image.\n\nAssistant:",
            "generated": text,
            "references": captions[i],
        })
    result = {
        "val_loss": round(avg, 4), "val_ppl": round(float(torch.tensor(avg).exp()), 2),
        "val_tokens": total_tokens, "val_examples": len(order),
        "projector": str(args.projector), "samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
