"""用 SigLIP2 文本塔编码 JEV 数据集的目标名（「引号」内文本/ target_text）与整句指令。

输出 npz：ids, emb_quoted(N,D) f16, emb_full(N,D) f16 + meta json。
编码遵循修正版：显式 attention_mask + gather 每条样本最后一个真实 token 再 text_model.head。
用法（在 client/ 下）：
  uv run --no-project --with torch --with transformers --with numpy scripts/jev/vision_probe/extract_jev_textemb.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas_all.json \
    --vision-dir .ai00-x-dev/eval/vision-probe/weights/siglip2-base-patch16-384 \
    --out .ai00-x-dev/eval/vision-probe/jev/textemb_osatlas_all_base.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch


def encode_texts(texts, tok, model, device, batch=64, max_length=64):
    outs = []
    with torch.no_grad():
        for off in range(0, len(texts), batch):
            enc = tok(texts[off:off + batch], padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = (ids != tok.pad_token_id).long()
            hidden = model.text_model(input_ids=ids, attention_mask=mask).last_hidden_state
            pos = mask.sum(dim=1) - 1
            pooled = model.text_model.head(hidden[torch.arange(ids.shape[0], device=device), pos])
            outs.append(pooled.float().cpu())
    return torch.cat(outs, dim=0).numpy().astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    from transformers import AutoTokenizer, SiglipModel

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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(args.vision_dir))
    model = SiglipModel.from_pretrained(str(args.vision_dir)).to(device).eval()
    emb_q = encode_texts(q_texts, tok, model, device, args.batch)
    emb_f = encode_texts(f_texts, tok, model, device, args.batch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, ids=np.array([r["id"] for r in rows]), emb_quoted=emb_q, emb_full=emb_f)
    meta = {"rows": len(rows), "dim": int(emb_q.shape[1]), "vision_dir": str(args.vision_dir)}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
