"""零样本 SigLIP2 图文匹配基线：候选裁剪向量 vs 指令/目标文本向量（余弦相似度选候选）。

不需训练：用 SigLIP2 原生 text tower 编码「「…」」中的目标文本或整句指令，
与 extract_jev_crops.py 抽出的候选 crop pooler 向量做余弦匹配，按 top1@8/MRR 评测。
用法（在 client/ 下）：
  uv run --no-project --with torch --with torchvision --with transformers --with pillow --with numpy \
    scripts/jev/vision_probe/eval_jev_zeroshot.py --data-json .../jev/data_jev.json \
    --crops .../jev/crops_siglip.npz --vision-dir .../weights/siglip2-base-patch16-384 \
    --out .../jev/zeroshot_eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn.functional as F


def metrics(logits: torch.Tensor, target: torch.Tensor) -> dict:
    probs = torch.softmax(logits.float(), dim=-1)
    n = probs.shape[0]
    pred = probs.argmax(dim=-1)
    ranks = (probs > probs[torch.arange(n), target][:, None]).sum(dim=1) + 1
    return {"n": n, "top1": round(float((pred == target).float().mean()), 4),
            "mrr": round(float((1.0 / ranks.float()).mean()), 4),
            "mean_rank": round(float(ranks.float().mean()), 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-sims", type=Path, default=None, help="保存候选×文本相似度矩阵 npz")
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    from transformers import AutoTokenizer, SiglipModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(args.vision_dir))
    model = SiglipModel.from_pretrained(str(args.vision_dir)).to(device).eval()
    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    crop = torch.from_numpy(np.load(args.crops)["cand_crop"]).float()  # (N,8,768)
    crop = crop / crop.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    target = torch.tensor([r["target_idx"] for r in rows], dtype=torch.long)
    split = np.array([r["split"] for r in rows])
    source = np.array([r["source"] for r in rows])
    val = split == "val"

    def encode_texts(texts):
        embs = []
        with torch.no_grad():
            for off in range(0, len(texts), args.batch):
                enc = tok(texts[off:off + args.batch], padding=True, truncation=True, max_length=64,
                          return_tensors="pt").to(device)
                e = model.get_text_features(**enc)
                if not isinstance(e, torch.Tensor):
                    e = e.pooler_output if getattr(e, "pooler_output", None) is not None else e[0]
                embs.append(F.normalize(e.float(), dim=-1).cpu())
        return torch.cat(embs, dim=0)

    variants = {
        "quoted": [ (re.search(r"「(.+?)」", r["instruction"]).group(1)
                     if re.search(r"「(.+?)」", r["instruction"]) else r["instruction"]) for r in rows ],
        "full": [r["instruction"] for r in rows],
    }
    result = {"crops": str(args.crops), "variants": {}}
    saved_sims = {}
    for name, texts in variants.items():
        t_emb = encode_texts(texts)
        sim = torch.einsum("nkd,nd->nk", crop, t_emb)  # cosine
        saved_sims[name] = sim.numpy().astype(np.float16)
        # 温度用于 softmax 指标；排序不受影响，top1 与 temp 无关
        logits = sim * 20.0
        entry = {}
        for split_name, mask in (("val", val), ("all", np.ones(len(rows), dtype=bool))):
            sub = {}
            sub["all"] = metrics(logits[mask], target[mask])
            for src in sorted(set(source[mask].tolist())):
                m = mask & (source == src)
                sub[src] = metrics(logits[m], target[m])
            entry[split_name] = sub
        result["variants"][name] = entry
        print(name, json.dumps(entry, ensure_ascii=False), flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.save_sims:
        np.savez(args.save_sims, sim_quoted=saved_sims["quoted"], sim_full=saved_sims["full"])
        print("saved sims:", args.save_sims, flush=True)


if __name__ == "__main__":
    main()
