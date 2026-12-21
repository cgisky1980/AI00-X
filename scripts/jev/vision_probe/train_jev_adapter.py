"""视觉 JEV 双塔适配器：在冻结 SigLIP2 特征上做对比学习，提升候选选择。

输入（全部冻结、离线缓存）：
  - 候选裁剪向量：extract_jev_crops.py 输出的 cand_crop (N,8,Dv)
  - 目标文本向量：SigLIP2 文本塔编码的「目标名」(quoted) 与整句指令 (full)，按修正后的
    「显式 attention_mask + 取每条样本最后一个真实 token」编码（见 eval_jev_zeroshot.py）
做法：图像塔/文本塔各接一个小 MLP 适配器（LayerNorm→Linear→GELU→Dropout→Linear→L2 norm），
     候选内余弦相似度 × 可学习温度 → 8 选 1 softmax 交叉熵。
输出 jev_adapter_eval.json（best epoch / 指标 / 历史 / 测试集评估）。

用法（在 client/ 下）：
  uv run --no-project --with torch --with transformers --with numpy \
    scripts/jev/vision_probe/train_jev_adapter.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas.json \
    --crops .ai00-x-dev/eval/vision-probe/jev/crops_osatlas.npz \
    --text-cache .ai00-x-dev/eval/vision-probe/jev/textemb_osatlas.npz \
    --vision-dir .ai00-x-dev/eval/vision-probe/weights/siglip2-base-patch16-384 \
    --out-dir .ai00-x-dev/eval/vision-probe/jev/adapter_osatlas
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from train_jev_head import compute_metrics  # noqa: E402


def quoted_text(row: dict) -> str:
    if row.get("target_text"):
        return str(row["target_text"])
    m = re.search(r"「(.+?)」", row.get("instruction", ""))
    return m.group(1) if m else row.get("instruction", "")


def encode_texts_fixed(texts: list[str], tok, model, device: str, batch: int = 64, max_length: int = 64) -> np.ndarray:
    """修正版文本编码：显式 attention_mask + gather 每条样本最后一个真实 token（SigLIP 池化位）。"""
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


def load_or_encode_textemb(args, rows: list[dict], tok, model, device: str) -> tuple[np.ndarray, np.ndarray]:
    cache = Path(args.text_cache) if args.text_cache else None
    if cache and cache.exists():
        z = np.load(cache)
        if z["emb_quoted"].shape[0] == len(rows):
            print(f"text cache loaded: {cache}", flush=True)
            return z["emb_quoted"].astype(np.float32), z["emb_full"].astype(np.float32)
    q_texts = [quoted_text(r) for r in rows]
    f_texts = [r["instruction"] for r in rows]
    print(f"encoding texts: {len(q_texts)} quoted + {len(f_texts)} full", flush=True)
    emb_q = encode_texts_fixed(q_texts, tok, model, device)
    emb_f = encode_texts_fixed(f_texts, tok, model, device)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb_quoted=emb_q, emb_full=emb_f)
        print(f"text cache saved: {cache}", flush=True)
    return emb_q.astype(np.float32), emb_f.astype(np.float32)


class Adapter(nn.Module):
    def __init__(self, d_in: int, hidden: int = 256, d_out: int = 256, dropout: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, d_out)

    def forward(self, x):
        return self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))


class TwoTowerAdapter(nn.Module):
    def __init__(self, d_img: int, d_txt: int, hidden: int = 256, d_out: int = 256,
                 dropout: float = 0.3, init_scale: float = 10.0):
        super().__init__()
        self.img = Adapter(d_img, hidden, d_out, dropout)
        self.txt = Adapter(d_txt, hidden, d_out, dropout)
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(init_scale))))

    def forward(self, crops: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        # crops (B,8,Dv), txt (B,Dt) -> logits (B,8)
        ve = F.normalize(self.img(crops), dim=-1)
        te = F.normalize(self.txt(txt), dim=-1)
        return torch.einsum("bkd,bd->bk", ve, te) * self.log_scale.exp()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, default=None)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--text-mode", choices=("quoted", "full", "both"), default="both")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--out-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-ratio", type=float, default=0.0,
                        help=">0 时从 train 截图中按图切出 dev 集用于选 epoch（最终仍在 val 报）")
    parser.add_argument("--scheduler", choices=("cosine", "const"), default="cosine")
    parser.add_argument("--select", choices=("loss", "top1"), default="top1",
                        help="按 dev 的 loss 或 top1 选最优 epoch")
    parser.add_argument("--calibrate", action="store_true", help="在 dev 上拟合温度系数（只影响 NLL/ECE）")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    crops_np = np.load(args.crops)["cand_crop"]
    if crops_np.shape[0] != len(rows):
        raise ValueError(f"crops rows {crops_np.shape[0]} != rows {len(rows)}")
    crop_t = torch.from_numpy(crops_np).float()
    target = torch.tensor([r["target_idx"] for r in rows], dtype=torch.long)
    split = np.array([r["split"] for r in rows])

    # 文本向量：只有提供了 vision-dir 且需要时才会加载 SiglipModel 编码
    from transformers import AutoTokenizer, SiglipModel
    tok = AutoTokenizer.from_pretrained(str(args.vision_dir))
    text_model = SiglipModel.from_pretrained(str(args.vision_dir)).eval()
    # 只需要文本塔：迁到 GPU 可加速；编码完释放
    text_model = text_model.to(device)
    emb_q, emb_f = load_or_encode_textemb(args, rows, tok, text_model, device)
    del text_model
    if device == "cuda":
        torch.cuda.empty_cache()
    if args.text_mode == "quoted":
        txt_np = emb_q
    elif args.text_mode == "full":
        txt_np = emb_f
    else:
        txt_np = np.concatenate([emb_q, emb_f], axis=1)
    txt_t = torch.from_numpy(txt_np).float()

    tr = split == "train"
    va = split == "val"
    dev = np.zeros(len(rows), dtype=bool)
    if args.dev_ratio > 0:
        # 按图片 hash 从 train 截图中切 dev，防同屏泄漏
        img_names = np.array([Path(r["image"]).name for r in rows])
        train_imgs = sorted(set(img_names[tr].tolist()))
        rng0 = random.Random(args.seed + 777)
        rng0.shuffle(train_imgs)
        n_dev = max(1, int(len(train_imgs) * args.dev_ratio))
        dev_imgs = set(train_imgs[:n_dev])
        dev = tr & np.array([im in dev_imgs for im in img_names])
        fit = tr & ~dev
    else:
        fit = tr.copy()
    fit_idx = np.nonzero(fit)[0]
    print(f"rows={len(rows)} fit={int(fit.sum())} dev={int(dev.sum())} val={int(va.sum())} "
          f"text_mode={args.text_mode} d_txt={txt_t.shape[1]} d_img={crop_t.shape[-1]}", flush=True)

    model = TwoTowerAdapter(crop_t.shape[-1], txt_t.shape[1], hidden=args.hidden,
                            d_out=args.out_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
             if args.scheduler == "cosine" else None)
    rng = np.random.RandomState(args.seed)
    sel_idx = np.nonzero(dev)[0] if dev.any() else np.nonzero(va)[0]
    sel_name = "dev" if dev.any() else "val"

    def eval_mask(idx_np):
        model.eval()
        logits_all = []
        with torch.no_grad():
            for off in range(0, len(idx_np), 256):
                bi = idx_np[off:off + 256]
                sel = torch.from_numpy(bi)
                logits_all.append(model(crop_t[sel].to(device), txt_t[sel].to(device)).cpu())
        logits = torch.cat(logits_all, 0)
        y = target[idx_np]
        return logits, compute_metrics(logits, y)

    best = {"loss": 1e9, "top1": -1.0, "mrr": -1.0, "state": None, "epoch": -1}
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(fit_idx)
        tot, nb = 0.0, 0
        for off in range(0, len(perm), args.batch):
            bi = perm[off:off + args.batch]
            sel = torch.from_numpy(bi)
            logits = model(crop_t[sel].to(device), txt_t[sel].to(device))
            loss = F.cross_entropy(logits, target[sel].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        if sched is not None:
            sched.step()
        sel_logits, m_sel = eval_mask(sel_idx)
        sel_loss = float(F.cross_entropy(sel_logits, target[sel_idx]))
        history.append({"epoch": ep, "train_loss": round(tot / max(1, nb), 4),
                        f"{sel_name}_loss": round(sel_loss, 4), f"{sel_name}_top1": m_sel["top1"],
                        f"{sel_name}_mrr": m_sel["mrr"], "scale": round(float(model.log_scale.exp()), 2)})
        better = (sel_loss < best["loss"] if args.select == "loss"
                  else (m_sel["top1"], m_sel["mrr"], -sel_loss) > (best["top1"], best["mrr"], -best["loss"]))
        if better:
            best = {"loss": sel_loss, "top1": m_sel["top1"], "mrr": m_sel["mrr"],
                    "state": copy.deepcopy(model.state_dict()), "epoch": ep}
        if ep % 5 == 0 or ep == args.epochs:
            print(json.dumps(history[-1], ensure_ascii=False), flush=True)

    model.load_state_dict(best["state"])
    model.eval()
    # 温度校准：在 dev 上拟合一个正乘子（只缩放 logits，不改变 top1/MRR）
    temp = 1.0
    if args.calibrate and dev.any():
        dev_logits, _ = eval_mask(sel_idx)
        dev_y = target[sel_idx]
        temp_best = (1e9, 1.0)
        for t in np.exp(np.linspace(np.log(0.02), np.log(5.0), 200)):
            nll = float(F.cross_entropy(dev_logits * float(t), dev_y))
            if nll < temp_best[0]:
                temp_best = (nll, float(t))
        temp = temp_best[1]
    results = {"best_epoch": best["epoch"], "text_mode": args.text_mode,
               "hidden": args.hidden, "out_dim": args.out_dim, "dropout": args.dropout,
               "weight_decay": args.weight_decay, "lr": args.lr, "epochs": args.epochs,
               "seed": args.seed, "dev_ratio": args.dev_ratio, "select": args.select,
               "calibrate": args.calibrate, "temperature": round(temp, 4),
               "train_rows": int(fit.sum()), "dev_rows": int(dev.sum()), "val_rows": int(va.sum()),
               "best_select_loss": round(best["loss"], 4)}
    for split_name, mask in (("val", va), ("dev", dev), ("train_fit", fit)):
        idx_np = np.nonzero(mask)[0]
        if len(idx_np) == 0:
            continue
        logits, met = eval_mask(idx_np)
        results[f"metrics_{split_name}"] = compute_metrics(logits * temp, target[idx_np])
        if split_name == "val":
            probs = torch.softmax(logits * temp, -1)
            np.savez(args.out_dir / "val_probs.npz", probs=probs.numpy(), target=target[idx_np].numpy(),
                     ids=np.array([rows[i]["id"] for i in idx_np]))
    results["history"] = history

    torch.save({"state_dict": model.state_dict(), "args": vars(args), "best_epoch": best["epoch"],
                "temperature": temp}, args.out_dir / "adapter.pt")
    (args.out_dir / "jev_adapter_eval.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k.startswith("metrics_") or k in ("best_epoch", "temperature")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
