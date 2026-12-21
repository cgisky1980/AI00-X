"""用对齐后的 RWKV-7 0.1B 文本 prompt hidden 做目标语义编码（不经过视觉塔/投影器）。

对每行编码两个文本（官方 G1x 文本格式 `User: {text}\\n\\nAssistant:`，取最后一个 token 的
`ln_out` hidden，768 维）：
  - emb_quoted：目标名/指令中「」内文本（target_text，fallback 正则）
  - emb_full：整句指令
输出 npz：ids, emb_quoted(N,768) f16, emb_full(N,768) f16 + meta。
用法（在 client/ 下）：
  uv run --no-project --with torch --with numpy scripts/jev/vision_probe/extract_rwkv_textemb.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas_all_csplit.json \
    --rwkv-ckpt .ai00-x-dev/eval/vision-probe/weights/rwkv7-g1d-0.1b-20260129-ctx8192.pth \
    --vocab .ai00-x-dev/eval/vision-probe/vendor_tok/rwkv_vocab_v20230424.txt \
    --checkpoint .ai00-x-dev/eval/vision-probe/ablation/linear_nora_b10/stage2_final.pt \
    --out .ai00-x-dev/eval/vision-probe/jev/textemb_osatlas_all_rwkv.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rwkv_x070 import RWKV7, VocabTrie  # noqa: E402
from adapters import load_nora  # noqa: E402


def encode_batch(rwkv, tok, texts, device, batch=64):
    prefix = tok.encode("User: ")
    suffix = tok.encode("\n\nAssistant:")
    outs = []
    for off in range(0, len(texts), batch):
        chunk = texts[off:off + batch]
        seqs = [prefix + tok.encode(str(t)) + suffix for t in chunk]
        lens = [len(s) for s in seqs]
        width = max(lens)
        ids = torch.zeros(len(seqs), width, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        ids = ids.to(device)
        with torch.no_grad():
            x = rwkv.emb(ids)
            v_first = torch.zeros_like(x)
            for block in rwkv.blocks:
                x, v_first = block(x, v_first)
            hidden = rwkv.ln_out(x)  # (B,T,D)
            last = hidden[torch.arange(len(seqs), device=device), torch.tensor(lens, device=device) - 1]
        outs.append(last.float().cpu())
    return torch.cat(outs, dim=0).numpy().astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--rwkv-ckpt", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="对齐检查点（只加载 NoRA/rwkv_partial；不加载 projector）")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rwkv = RWKV7().to(device=device, dtype=torch.float32)
    rwkv.load_checkpoint(args.rwkv_ckpt, verbose=False)
    rwkv.freeze()
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        named = dict(rwkv.named_parameters())
        for k, v in ck.get("rwkv_partial", {}).items():
            if k in named:
                named[k].data.copy_(v.to(device=named[k].device, dtype=named[k].dtype))
        if ck.get("nora_rank", 0) > 0:
            load_nora(rwkv, ck, device)
    rwkv.eval()
    tok = VocabTrie(args.vocab)

    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    q_texts, f_texts = [], []
    for r in rows:
        if r.get("target_text"):
            q = str(r["target_text"])
        else:
            m = re.search(r"「(.+?)」", r.get("instruction", ""))
            q = m.group(1) if m else r.get("instruction", "")
        q_texts.append(q)
        f_texts.append(r.get("instruction", ""))
    emb_q = encode_batch(rwkv, tok, q_texts, device, args.batch)
    emb_f = encode_batch(rwkv, tok, f_texts, device, args.batch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, ids=np.array([r["id"] for r in rows]), emb_quoted=emb_q, emb_full=emb_f)
    meta = {"rows": len(rows), "dim": int(emb_q.shape[1]), "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "prompt": "User: {text}\\n\\nAssistant:"}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
