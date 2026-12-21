"""训练判别式视觉 JEV 候选打分头（输入：对齐后 0.1B hidden + 候选区域视觉特征 + bbox）。

数据：extract_jev_feats.py 输出的 npz（h, cand_vis, cand_bbox, target_idx, source, split, ids）。
模型：候选共享 MLP：LayerNorm(h)→Linear256, LayerNorm(vis)→Linear256, bbox→Linear32,
      concat(544)→MLP(512→128→1) → 8 候选 logits → 候选内 softmax 交叉熵（可按来源加权）。
评测：top1@8 / MRR / mean_rank / NLL / ECE / Brier，整体与分来源（screenparse / uia）。
用法（在 client/ 下）：
  uv run --no-project --with torch --with numpy scripts/jev/vision_probe/train_jev_head.py \
    --feats .ai00-x-dev/eval/vision-probe/jev/feats_aligned.npz \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev.json \
    --out-dir .ai00-x-dev/eval/vision-probe/jev --uia-weight 3.0 --epochs 50
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class JEVHead(nn.Module):
    def __init__(self, d_h: int = 768, d_v: int = 768, d_b: int = 5, hidden: int = 512,
                 dropout: float = 0.1, use_h: bool = True, use_vis: bool = True, simple_mlp: bool = False):
        super().__init__()
        self.use_h = use_h
        self.use_vis = use_vis
        if use_h:
            self.norm_h = nn.LayerNorm(d_h)
            self.fh = nn.Linear(d_h, 256)
        if use_vis:
            self.norm_v = nn.LayerNorm(d_v)
            self.fv = nn.Linear(d_v, 256)
        base_dim = (256 if use_h else 0) + (256 if use_vis else 0)
        if simple_mlp:
            # 低维特征直接进 2 层 MLP（层前已做 --normalize-feats 标准化），防止中间层过拟合
            self.fb = nn.Identity()
            in_dim = base_dim + d_b
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
            )
        else:
            self.fb = nn.Linear(d_b, 32)
            in_dim = base_dim + 32
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, 128), nn.GELU(), nn.Linear(128, 1),
            )

    def forward(self, h, vis, bb):
        k = vis.shape[1]
        parts = []
        if self.use_h:
            parts.append(self.fh(self.norm_h(h))[:, None, :].expand(-1, k, -1))
        if self.use_vis:
            parts.append(self.fv(self.norm_v(vis)))
        parts.append(self.fb(bb))
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


def compute_metrics(logits: torch.Tensor, target: torch.Tensor, bins: int = 10) -> dict:
    probs = torch.softmax(logits.float(), dim=-1)
    n = probs.shape[0]
    pred = probs.argmax(dim=-1)
    top1 = float((pred == target).float().mean())
    hit = (pred == target)
    p_true = probs[torch.arange(n), target][:, None]
    # 并列（相同裁剪特征→相同相似度/概率）按平均秩计，避免并列被误当成 rank 1 而虚高 MRR
    greater = (probs > p_true).sum(dim=1)
    equal_other = (probs == p_true).sum(dim=1) - 1
    ranks = 1.0 + greater.float() + 0.5 * equal_other.float()
    mrr = float((1.0 / ranks).mean())
    mean_rank = float(ranks.mean())
    p_true = probs[torch.arange(n), target].clamp_min(1e-9)
    nll = float(-torch.log(p_true).mean())
    onehot = F.one_hot(target, probs.shape[1]).float()
    brier = float(((probs - onehot) ** 2).sum(dim=1).mean())
    conf, correct = probs.max(dim=-1).values, hit.float()
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += float(m.float().mean()) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return {"n": n, "top1": round(top1, 4), "mrr": round(mrr, 4), "mean_rank": round(mean_rank, 3),
            "nll": round(nll, 4), "ece": round(ece, 4), "brier": round(brier, 4)}


def split_metrics(logits, target, source) -> dict:
    out = {"all": compute_metrics(logits, target)}
    for src in sorted(set(source.tolist())):
        m = torch.tensor([s == src for s in source.tolist()])
        out[src] = compute_metrics(logits[m], target[m])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feats", type=Path, required=True)
    parser.add_argument("--crops", type=Path, default=None,
                        help="可选：SigLIP 候选裁剪特征 npz（cand_crop），提供时替代 cand_vis")
    parser.add_argument("--textsim", type=Path, default=None,
                        help="可选：零样本 SigLIP 相似度矩阵 npz（sim_quoted, sim_full），追加到候选几何特征")
    parser.add_argument("--sources", default="all", help="训练/评测的来源过滤，逗号分隔：all 或 uia,screenparse")
    parser.add_argument("--no-h", action="store_true", help="不使用 0.1B hidden 分支")
    parser.add_argument("--no-vis", action="store_true", help="不使用候选视觉向量分支（仅 bbox/textsim 低维特征）")
    parser.add_argument("--normalize-feats", action="store_true", help="对候选低维特征（bbox/textsim）按训练集均值方差标准化")
    parser.add_argument("--simple-mlp", action="store_true", help="低维特征直接接 2 层 MLP（不经 fb→32 与 128 隐藏层）")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--data-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--uia-weight", type=float, default=3.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--scheduler", choices=("cosine", "const"), default="cosine", help="lr 调度：cosine 或 constant")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(args.feats, allow_pickle=True)
    h = torch.from_numpy(z["h"]).float()
    if args.crops:
        vis = torch.from_numpy(np.load(args.crops)["cand_crop"]).float()
        feat_kind = "h+crop+bbox"
    else:
        vis = torch.from_numpy(z["cand_vis"]).float()
        feat_kind = "h+vis+bbox"
    bbox = torch.from_numpy(z["cand_bbox"]).float()
    target = torch.from_numpy(z["target_idx"]).long()
    source = z["source"]
    split = z["split"]
    ids = z["ids"]
    if args.sources != "all":
        keep_src = set(args.sources.split(","))
        km = np.array([s in keep_src for s in source.tolist()])
        h, vis, bbox, target = h[km], vis[km], bbox[km], target[km]
        source, split, ids = source[km], split[km], ids[km]
    if args.textsim:
        ts = np.load(args.textsim)
        sq = torch.from_numpy(ts["sim_quoted"]).float()
        sf = torch.from_numpy(ts["sim_full"]).float()
        if args.sources != "all":
            sq, sf = sq[km], sf[km]
        sq_rel = sq - sq.mean(dim=1, keepdim=True)
        sf_rel = sf - sf.mean(dim=1, keepdim=True)
        bbox = torch.cat([bbox, sq[:, :, None], sf[:, :, None], sq_rel[:, :, None], sf_rel[:, :, None]], dim=-1)
    tr = torch.tensor([s == "train" for s in split.tolist()])
    va = ~tr
    print(f"train={int(tr.sum())} val={int(va.sum())} sources(train)={ {s: int(((source==s)&tr.numpy()).sum()) for s in set(source.tolist())} }", flush=True)
    feat_mean = feat_std = None
    if args.normalize_feats:
        feat_mean = bbox[tr].mean(dim=0, keepdim=True)
        feat_std = bbox[tr].std(dim=0, keepdim=True).clamp_min(1e-6)
        bbox = (bbox - feat_mean) / feat_std

    # 来源加权（UIA 样本少，按 --uia-weight 上调；screenparse 权重 1）
    w_src = torch.tensor([args.uia_weight if s == "uia" else 1.0 for s in source.tolist()], dtype=torch.float32)
    w_tr = w_src[tr]
    w_tr = w_tr / w_tr.mean()

    model = JEVHead(d_h=h.shape[-1], d_v=vis.shape[-1], d_b=bbox.shape[-1], hidden=args.hidden,
                    dropout=args.dropout, use_h=not args.no_h, use_vis=not args.no_vis,
                    simple_mlp=args.simple_mlp).to(device)
    print(f"feat_kind={feat_kind} sources={args.sources} d_h={h.shape[-1]} d_v={vis.shape[-1]} d_b={bbox.shape[-1]} "
          f"use_h={not args.no_h} use_vis={not args.no_vis} simple={args.simple_mlp} norm={args.normalize_feats} "
          f"sched={args.scheduler} hidden={args.hidden} dropout={args.dropout} wd={args.weight_decay}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
             if args.scheduler == "cosine" else None)
    rng = np.random.RandomState(args.seed)
    tr_idx = torch.nonzero(tr).flatten()
    H_tr, V_tr, B_tr, Y_tr, W_tr = (h[tr].to(device), vis[tr].to(device), bbox[tr].to(device),
                                    target[tr].to(device), w_tr.to(device))
    H_va, V_va, B_va, Y_va = h[va].to(device), vis[va].to(device), bbox[va].to(device), target[va].to(device)
    src_va = source[va.numpy()]

    best = {"loss": 1e9, "state": None, "epoch": -1}
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(tr_idx)))
        tot_loss, nb = 0.0, 0
        for off in range(0, len(perm), args.batch):
            sel = perm[off:off + args.batch]
            logits = model(H_tr[sel], V_tr[sel], B_tr[sel])
            ce = F.cross_entropy(logits, Y_tr[sel], reduction="none")
            loss = (ce * W_tr[sel]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.detach())
            nb += 1
        if sched is not None:
            sched.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(H_va, V_va, B_va)
            val_loss = float(F.cross_entropy(val_logits, Y_va))
            m = split_metrics(val_logits.cpu(), Y_va.cpu(), src_va)
        history.append({"epoch": ep, "train_loss": round(tot_loss / max(1, nb), 4), "val_loss": round(val_loss, 4),
                        "val_top1": m["all"]["top1"], "uia_top1": m.get("uia", {}).get("top1"),
                        "sp_top1": m.get("screenparse", {}).get("top1")})
        if val_loss < best["loss"]:
            best = {"loss": val_loss, "state": copy.deepcopy(model.state_dict()), "epoch": ep}
        if ep % 5 == 0 or ep == args.epochs:
            print(json.dumps(history[-1], ensure_ascii=False), flush=True)

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        val_logits = model(H_va, V_va, B_va).cpu()
    metrics = split_metrics(val_logits, Y_va.cpu(), src_va)
    # 抽样预测（取 val 前 4 条/来源）
    data_rows = None
    if args.data_json:
        rows = json.loads(args.data_json.read_text(encoding="utf-8"))
        data_rows = {r["id"]: r for r in rows}
    val_ids = ids[va.numpy()]
    samples = []
    probs = torch.softmax(val_logits, dim=-1)
    shown = {"screenparse": 0, "uia": 0}
    for j in range(len(val_ids)):
        src = str(src_va[j])
        if shown.get(src, 0) >= 3:
            continue
        shown[src] += 1
        r = data_rows.get(str(val_ids[j])) if data_rows else None
        samples.append({
            "id": str(val_ids[j]), "source": src,
            "instruction": r["instruction"] if r else None,
            "target_idx": int(Y_va[j]),
            "pred_idx": int(probs[j].argmax()),
            "probs": [round(float(p), 4) for p in probs[j]],
            "candidates": r["candidates"] if r else None,
            "target_text": r.get("target_text") if r else None,
        })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {"state_dict": model.state_dict(), "args": vars(args), "best_epoch": best["epoch"]}
    if feat_mean is not None:
        ckpt["feat_mean"] = feat_mean.squeeze(0)
        ckpt["feat_std"] = feat_std.squeeze(0)
    torch.save(ckpt, args.out_dir / "jev_head.pt")
    result = {"best_epoch": best["epoch"], "best_val_loss": round(best["loss"], 4),
              "feat_kind": feat_kind, "sources": args.sources, "textsim": bool(args.textsim),
              "use_h": not args.no_h, "use_vis": not args.no_vis, "normalize_feats": args.normalize_feats,
              "simple_mlp": args.simple_mlp, "scheduler": args.scheduler,
              "uia_weight": args.uia_weight, "hidden": args.hidden,
              "dropout": args.dropout, "weight_decay": args.weight_decay,
              "metrics": metrics, "samples": samples, "history_last": history[-1],
              "history": history}
    (args.out_dir / "jev_head_eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best_epoch": best["epoch"], "best_val_loss": round(best["loss"], 4), "metrics": metrics},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
