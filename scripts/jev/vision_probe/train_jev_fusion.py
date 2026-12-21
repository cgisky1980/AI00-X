"""视觉记忆增强的 JEV 判别融合头（Step 2 P0）。

每候选特征：
  - 视觉样例记忆：目标名在 train 记忆库中的样例相似度（max/top3/行内相对）；
  - 语义记忆检索：用 SigLIP 文本向量检索语义相近的记忆名称，加权其样例视觉相似度；
  - SigLIP2 图文相似度：quoted / full + 行内相对；
  - OCR 文本匹配分（可选）：候选框内 OCR 文字与目标文本相似度 + 相对/命中标记；
  - 几何：cx, cy, w, h, area；
  - 行级上下文：是否见过该名称、记忆样例数、各证据行内最大/方差等。
训练：小 MLP（标准化特征），8 选 1 交叉熵；按 dev（train 聚类切出）选 epoch + 温度校准；
训练行的记忆特征按「留一截图聚类」构建，避免自身样例泄漏导致过自信。
评测：val 上整体 / seen（名称在 train 出现）/ unseen 分报 top1/MRR/NLL/ECE/Brier + 高置信覆盖率。

用法（在 client/ 下）：
  uv run --no-project --with torch --with numpy scripts/jev/vision_probe/train_jev_fusion.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas_all_csplit.json \
    --crops .ai00-x-dev/eval/vision-probe/jev/crops_osatlas_all_2560.npz \
    --textsim .ai00-x-dev/eval/vision-probe/jev/textsim_osatlas_all.npz \
    --text-cache .ai00-x-dev/eval/vision-probe/jev/textemb_osatlas_all_base.npz \
    --ocr-scores .ai00-x-dev/eval/vision-probe/jev/ocr_scores_osatlas_all.npz \
    --splits .ai00-x-dev/eval/vision-probe/jev/osatlas_all_cluster_splits.json \
    --out-dir .ai00-x-dev/eval/vision-probe/jev/fusion_osatlas_all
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


def norm_l2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def name_key(row: dict) -> str:
    if row.get("target_text"):
        return str(row["target_text"]).strip().lower().replace("_", " ")
    m = re.search(r"「(.+?)」", row.get("instruction", ""))
    txt = m.group(1) if m else row.get("instruction", "")
    return str(txt).strip().lower().replace("_", " ")


def build_bank(crops_norm: np.ndarray, names: np.ndarray, target: np.ndarray, idx_list) -> dict[str, np.ndarray]:
    temp: dict[str, list[np.ndarray]] = {}
    seen: dict[str, set] = {}
    for i in idx_list:
        k = names[i]
        v = crops_norm[i, target[i]]
        sig = v.tobytes()
        if sig in seen.get(k, set()):
            continue
        seen.setdefault(k, set()).add(sig)
        temp.setdefault(k, []).append(v)
    return {k: np.stack(v) for k, v in temp.items()}


def memory_scores_for(idx_list, bank, crops_norm, target, names):
    n = len(idx_list)
    mem = np.zeros((n, 8), np.float32)
    top3 = np.zeros((n, 8), np.float32)
    seen = np.zeros(n, bool)
    for r, i in enumerate(idx_list):
        k = names[i]
        if k not in bank:
            continue
        seen[r] = True
        s = crops_norm[i] @ bank[k].T
        mem[r] = s.max(axis=1)
        kk = min(3, s.shape[1])
        top3[r] = np.sort(s, axis=1)[:, -kk:].mean(axis=1)
    return mem, top3, seen


def semantic_memory_scores_for(idx_list, bank, name_text_vec, text_q_norm, crops_norm, names, topk=5):
    """语义记忆检索：用目标名文本向量检索相近记忆名称，加权其样例视觉相似度（排除同名，纯语义邻居信号）。"""
    n = len(idx_list)
    out = np.zeros((n, 8), np.float32)
    bank_names = [k for k in bank.keys() if k in name_text_vec]
    if not bank_names:
        return out
    E = np.stack([name_text_vec[k] for k in bank_names])  # (B,D) normalized
    name_to_idx = {k: j for j, k in enumerate(bank_names)}
    for r, i in enumerate(idx_list):
        sims = E @ text_q_norm[i]
        own = name_to_idx.get(names[i])
        if own is not None:
            sims[own] = -1e9  # 排除同名，避免退化为精确记忆
        order = np.argsort(-sims)[:topk]
        order = [j for j in order if sims[j] > 0]
        if not order:
            continue
        w = np.array([float(sims[j]) ** 2 for j in order], dtype=np.float32)
        w = w / max(float(w.sum()), 1e-9)
        acc = np.zeros(8, np.float32)
        for j, wj in zip(order, w):
            k = bank_names[j]
            s = crops_norm[i] @ bank[k].T
            acc += wj * s.max(axis=1)
        out[r] = acc
    return out


class FusionHead(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, dropout: float = 0.2, d_h: int = 0, d_cv: int = 0,
                 h_dim: int = 16, v_dim: int = 16):
        super().__init__()
        if d_h > 0 and h_dim > 0:
            self.h_enc = nn.Sequential(nn.LayerNorm(d_h), nn.Linear(d_h, h_dim), nn.GELU(), nn.Dropout(dropout))
        else:
            self.h_enc = None
        if d_cv > 0 and v_dim > 0:
            self.v_enc = nn.Sequential(nn.LayerNorm(d_cv), nn.Linear(d_cv, v_dim), nn.GELU(), nn.Dropout(dropout))
        else:
            self.v_enc = None
        total_in = d_in + (h_dim if self.h_enc is not None else 0) + (v_dim if self.v_enc is not None else 0)
        self.net = nn.Sequential(
            nn.Linear(total_in, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 32), nn.GELU(), nn.Linear(32, 1),
        )

    def forward(self, x, h=None, cv=None):
        if self.h_enc is not None and h is not None:
            hf = self.h_enc(h)[:, None, :].expand(-1, x.shape[1], -1)
            x = torch.cat([x, hf], dim=-1)
        if self.v_enc is not None and cv is not None:
            x = torch.cat([x, self.v_enc(cv)], dim=-1)
        return self.net(x).squeeze(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--textsim", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, default=None, help="SigLIP 文本向量缓存（语义记忆检索）")
    parser.add_argument("--rwkv-textemb", type=Path, default=None, help="RWKV 文本 prompt hidden 缓存（语义记忆检索）")
    parser.add_argument("--rwkv-text-key", choices=("emb_quoted", "emb_full"), default="emb_quoted")
    parser.add_argument("--ocr-scores", type=Path, default=None)
    parser.add_argument("--feats", type=Path, default=None, help="可选：feats npz（h, cand_vis），RWKV hidden 消融")
    parser.add_argument("--h-dim", type=int, default=16)
    parser.add_argument("--v-dim", type=int, default=16)
    parser.add_argument("--splits", type=Path, default=None, help="make_cluster_split 输出的 splits json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dev-ratio", type=float, default=0.15)
    parser.add_argument("--select", choices=("loss", "top1"), default="loss")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sem-topk", type=int, default=5)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    N = len(rows)
    crops_raw = np.load(args.crops)["cand_crop"]
    if crops_raw.shape[0] != N:
        raise ValueError(f"crops rows {crops_raw.shape[0]} != rows {N}")
    crops_norm = norm_l2(crops_raw)
    ts = np.load(args.textsim)
    sim_q = ts["sim_quoted"].astype(np.float32)
    sim_f = ts["sim_full"].astype(np.float32)
    target = np.array([r["target_idx"] for r in rows])
    split = np.array([r["split"] for r in rows])
    names = np.array([name_key(r) for r in rows])
    row_cluster = np.zeros(N, dtype=object)
    if args.splits:
        sp = json.loads(args.splits.read_text(encoding="utf-8"))
        for i, r in enumerate(rows):
            info = sp["images"].get(r["image"]) or sp["images"][Path(r["image"]).name]
            row_cluster[i] = info.get("cluster", 0)

    # 文本向量：目标名 / 指令（可选，用于语义记忆检索）
    def build_text_space(emb: np.ndarray):
        q_norm = norm_l2(emb[:N].astype(np.float32))
        agg: dict[str, list[np.ndarray]] = {}
        for i in np.nonzero(split == "train")[0]:
            agg.setdefault(names[i], []).append(q_norm[i])
        name_vec: dict[str, np.ndarray] = {}
        for k, vs in agg.items():
            v = np.mean(np.stack(vs), axis=0)
            name_vec[k] = v / max(float(np.linalg.norm(v)), 1e-6)
        return q_norm, name_vec

    text_q_norm = None
    name_text_vec: dict[str, np.ndarray] = {}
    if args.text_cache:
        tc = np.load(args.text_cache)
        text_q_norm, name_text_vec = build_text_space(tc["emb_quoted"])
    rwkv_q_norm = None
    rwkv_name_vec: dict[str, np.ndarray] = {}
    if args.rwkv_textemb:
        rc = np.load(args.rwkv_textemb)
        rwkv_q_norm, rwkv_name_vec = build_text_space(rc[args.rwkv_text_key])

    ocr_score = None
    if args.ocr_scores:
        ocr_score = np.load(args.ocr_scores)["ocr_score"].astype(np.float32)

    geom = np.zeros((N, 8, 5), dtype=np.float32)
    for i, r in enumerate(rows):
        for j, c in enumerate(r["candidates"]):
            x0, y0, x1, y1 = c["bbox"]
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            geom[i, j] = [cx, cy, w, h, w * h]

    # 聚类划分 fit / dev（dev 仅用于选 epoch / 温度）；val 固定
    train_idx = np.nonzero(split == "train")[0]
    val_idx = np.nonzero(split == "val")[0]
    if args.dev_ratio > 0 and args.splits:
        train_clusters = sorted({row_cluster[i] for i in train_idx})
        rng0 = random.Random(args.seed + 991)
        rng0.shuffle(train_clusters)
        n_dev = max(1, int(round(len(train_clusters) * args.dev_ratio)))
        dev_clusters = set(train_clusters[:n_dev])
        fit_idx = np.array([i for i in train_idx if row_cluster[i] not in dev_clusters])
        dev_idx = np.array([i for i in train_idx if row_cluster[i] in dev_clusters])
    else:
        fit_idx = train_idx.copy()
        dev_idx = np.array([], dtype=int)

    # ---- 记忆特征（训练行按留一 cluster，val 用全部 train 记忆库）----
    mem_all = np.zeros((N, 8), np.float32)
    top3_all = np.zeros((N, 8), np.float32)
    seen_all = np.zeros(N, bool)
    sem_all = np.zeros((N, 8), np.float32)
    rsem_all = np.zeros((N, 8), np.float32)
    n_ex_all = np.zeros(N, np.float32)

    def sem_for(idx_list, bank, q_norm, nvec):
        if q_norm is None:
            return np.zeros((len(idx_list), 8), np.float32)
        return semantic_memory_scores_for(idx_list, bank, nvec, q_norm, crops_norm, names, args.sem_topk)

    full_bank = build_bank(crops_norm, names, target, train_idx)
    mem, top3, seen = memory_scores_for(val_idx, full_bank, crops_norm, target, names)
    sem = sem_for(val_idx, full_bank, text_q_norm, name_text_vec)
    rsem = sem_for(val_idx, full_bank, rwkv_q_norm, rwkv_name_vec)
    mem_all[val_idx], top3_all[val_idx], seen_all[val_idx] = mem, top3, seen
    sem_all[val_idx], rsem_all[val_idx] = sem, rsem
    for i in val_idx:
        n_ex_all[i] = len(full_bank.get(names[i], ()))

    if args.splits:
        for c in sorted({row_cluster[i] for i in train_idx}):
            rows_c = np.array([i for i in train_idx if row_cluster[i] == c])
            bank_c = build_bank(crops_norm, names, target, [i for i in train_idx if row_cluster[i] != c])
            mem, top3, seen = memory_scores_for(rows_c, bank_c, crops_norm, target, names)
            sem = sem_for(rows_c, bank_c, text_q_norm, name_text_vec)
            rsem = sem_for(rows_c, bank_c, rwkv_q_norm, rwkv_name_vec)
            mem_all[rows_c], top3_all[rows_c], seen_all[rows_c] = mem, top3, seen
            sem_all[rows_c], rsem_all[rows_c] = sem, rsem
            for i in rows_c:
                n_ex_all[i] = len(bank_c.get(names[i], ()))
    else:
        # 无聚类文件：train 用全部 train 记忆（不推荐，仅兼容）
        mem, top3, seen = memory_scores_for(train_idx, full_bank, crops_norm, target, names)
        sem = sem_for(train_idx, full_bank, text_q_norm, name_text_vec)
        rsem = sem_for(train_idx, full_bank, rwkv_q_norm, rwkv_name_vec)
        mem_all[train_idx], top3_all[train_idx], seen_all[train_idx] = mem, top3, seen
        sem_all[train_idx], rsem_all[train_idx] = sem, rsem
        for i in train_idx:
            n_ex_all[i] = len(full_bank.get(names[i], ()))

    # ---- 组装逐候选特征 (N,8,d) ----
    def rel(x):  # 行内相对（减去候选均值）
        return x - x.mean(axis=1, keepdims=True)

    def rstd(x):
        return x.std(axis=1, keepdims=True) + 1e-3

    mem_rel = rel(mem_all)
    mem_z = mem_rel / rstd(mem_all)
    sem_rel = rel(sem_all)
    rsem_rel = rel(rsem_all)
    tsq_rel = rel(sim_q)
    tsf_rel = rel(sim_f)
    if ocr_score is not None:
        ocr_rel = rel(ocr_score)
        ocr_hit = (ocr_score > 0.5).astype(np.float32)
        ocr_max = ocr_score.max(axis=1, keepdims=True)
        ocr_std = ocr_score.std(axis=1, keepdims=True)
    else:
        ocr_rel = np.zeros_like(sim_q)
        ocr_hit = np.zeros_like(sim_q)
        ocr_max = np.zeros((N, 1), np.float32)
        ocr_std = np.zeros((N, 1), np.float32)

    row_feats = np.concatenate([
        seen_all.astype(np.float32)[:, None],
        mem_all.max(axis=1, keepdims=True), mem_all.mean(axis=1, keepdims=True), mem_all.std(axis=1, keepdims=True),
        np.log1p(n_ex_all)[:, None],
        sem_all.max(axis=1, keepdims=True), sem_all.std(axis=1, keepdims=True),
        rsem_all.max(axis=1, keepdims=True), rsem_all.std(axis=1, keepdims=True),
        sim_q.max(axis=1, keepdims=True), sim_q.std(axis=1, keepdims=True),
        ocr_max, ocr_std,
    ], axis=1)
    n_row = row_feats.shape[1]
    row_tiled = np.repeat(row_feats[:, None, :], 8, axis=1)
    cand_feats = np.concatenate([
        mem_all[:, :, None], top3_all[:, :, None], mem_rel[:, :, None], mem_z[:, :, None],
        sem_all[:, :, None], sem_rel[:, :, None], rsem_all[:, :, None], rsem_rel[:, :, None],
        sim_q[:, :, None], tsq_rel[:, :, None], sim_f[:, :, None], tsf_rel[:, :, None],
        ocr_score[:, :, None] if ocr_score is not None else np.zeros((N, 8, 1), np.float32),
        ocr_rel[:, :, None], ocr_hit[:, :, None],
        geom,
    ], axis=2)
    X = np.concatenate([row_tiled, cand_feats], axis=2).astype(np.float32)
    d_in = X.shape[2]
    feat_names = [
        "seen", "mem_row_max", "mem_row_mean", "mem_row_std", "log_n_ex",
        "sem_row_max", "sem_row_std", "rsem_row_max", "rsem_row_std",
        "tsq_row_max", "tsq_row_std", "ocr_row_max", "ocr_row_std",
        "mem", "mem_top3", "mem_rel", "mem_z", "sem", "sem_rel", "rsem", "rsem_rel",
        "tsq", "tsq_rel", "tsf", "tsf_rel", "ocr", "ocr_rel", "ocr_hit",
        "cx", "cy", "w", "h", "area",
    ]
    assert d_in == len(feat_names), (d_in, len(feat_names))
    print(f"rows={N} fit={len(fit_idx)} dev={len(dev_idx)} val={len(val_idx)} d_in={d_in} "
          f"ocr={'yes' if ocr_score is not None else 'no'} text_cache={'yes' if text_q_norm is not None else 'no'} "
          f"rwkv_sem={'yes' if rwkv_q_norm is not None else 'no'}",
          flush=True)

    # 标准化（只在 fit 上统计）
    mu = X[fit_idx].reshape(-1, d_in).mean(axis=0, keepdims=True)
    sd = X[fit_idx].reshape(-1, d_in).std(axis=0, keepdims=True).clip(1e-6)
    Xn = ((X - mu) / sd).astype(np.float32)
    X_t = torch.from_numpy(Xn)
    y_t = torch.from_numpy(target).long()
    h_t = cv_t = None
    if args.feats:
        fz = np.load(args.feats)
        if fz["h"].shape[0] != N:
            raise ValueError(f"feats rows {fz['h'].shape[0]} != rows {N}")
        h_t = torch.from_numpy(fz["h"].astype(np.float32))
        cv_t = torch.from_numpy(fz["cand_vis"].astype(np.float32))
        print(f"RWKV feats loaded: h={tuple(h_t.shape)} cand_vis={tuple(cv_t.shape)}", flush=True)

    d_h = h_t.shape[-1] if h_t is not None else 0
    d_cv = cv_t.shape[-1] if cv_t is not None else 0
    model = FusionHead(d_in, hidden=args.hidden, dropout=args.dropout,
                       d_h=d_h, d_cv=d_cv, h_dim=args.h_dim, v_dim=args.v_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.RandomState(args.seed)
    sel_idx = dev_idx if len(dev_idx) else val_idx
    sel_name = "dev" if len(dev_idx) else "val"

    def eval_mask(idx_np, model_obj):
        model_obj.eval()
        outs = []
        with torch.no_grad():
            for off in range(0, len(idx_np), 512):
                bi = idx_np[off:off + 512]
                hb = h_t[bi].to(device) if h_t is not None else None
                cb = cv_t[bi].to(device) if cv_t is not None else None
                outs.append(model_obj(X_t[bi].to(device), hb, cb).cpu())
        logits = torch.cat(outs, 0)
        return logits, compute_metrics(logits, y_t[idx_np])

    best = {"loss": 1e9, "top1": -1.0, "state": None, "epoch": -1}
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(fit_idx)
        tot, nb = 0.0, 0
        for off in range(0, len(perm), args.batch):
            bi = perm[off:off + args.batch]
            hb = h_t[bi].to(device) if h_t is not None else None
            cb = cv_t[bi].to(device) if cv_t is not None else None
            logits = model(X_t[bi].to(device), hb, cb)
            loss = F.cross_entropy(logits, y_t[bi].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        sel_logits, m_sel = eval_mask(sel_idx, model)
        sel_loss = float(F.cross_entropy(sel_logits, y_t[sel_idx]))
        history.append({"epoch": ep, "train_loss": round(tot / max(1, nb), 4),
                        f"{sel_name}_loss": round(sel_loss, 4), f"{sel_name}_top1": m_sel["top1"],
                        f"{sel_name}_mrr": m_sel["mrr"]})
        better = (sel_loss < best["loss"] if args.select == "loss"
                  else (m_sel["top1"], m_sel["mrr"], -sel_loss) > (best["top1"], best.get("mrr", -1.0), -best["loss"]))
        if better:
            best = {"loss": sel_loss, "top1": m_sel["top1"], "mrr": m_sel["mrr"],
                    "state": copy.deepcopy(model.state_dict()), "epoch": ep}
        if ep % 10 == 0 or ep == args.epochs:
            print(json.dumps(history[-1], ensure_ascii=False), flush=True)

    model.load_state_dict(best["state"])
    # dev 温度校准
    temp = 1.0
    if len(dev_idx):
        sel_logits, _ = eval_mask(dev_idx, model)
        best_t = (1e9, 1.0)
        for t in np.exp(np.linspace(np.log(0.05), np.log(5.0), 160)):
            nll = float(F.cross_entropy(sel_logits * float(t), y_t[dev_idx]))
            if nll < best_t[0]:
                best_t = (nll, float(t))
        temp = best_t[1]

    val_target = target[val_idx]

    def metrics_of(logits_np, mask):
        if mask.sum() == 0:
            return None
        return compute_metrics(torch.from_numpy(logits_np[mask]) * temp, torch.from_numpy(val_target[mask]))

    val_logits, _ = eval_mask(val_idx, model)
    val_logits = val_logits.numpy() * temp
    seen_val = seen_all[val_idx]
    results = {
        "best_epoch": best["epoch"], "best_select_loss": round(best["loss"], 4),
        "temperature": round(float(temp), 4), "rows": N, "fit_rows": int(len(fit_idx)),
        "dev_rows": int(len(dev_idx)), "val_rows": int(len(val_idx)),
        "val_seen": int(seen_val.sum()), "val_unseen": int((~seen_val).sum()),
        "feature_names": feat_names,
        "features": {"ocr": ocr_score is not None, "text_cache": text_q_norm is not None,
                     "rwkv_semantic": rwkv_q_norm is not None, "rwkv_text_key": args.rwkv_text_key,
                     "rwkv_h": h_t is not None, "cand_vis": cv_t is not None},
        "fusion": {
            "all": metrics_of(val_logits, np.ones(len(val_idx), bool)),
            "seen": metrics_of(val_logits, seen_val),
            "unseen": metrics_of(val_logits, ~seen_val),
        },
    }
    # 无温度 vs 校准前（便于看校准收益）
    val_raw = eval_mask(val_idx, model)[0].numpy()
    results["fusion_uncalibrated_all"] = compute_metrics(torch.from_numpy(val_raw), y_t[val_idx])

    # 置信门控：按最大概率排序，报告覆盖率-准确率
    probs = torch.softmax(torch.from_numpy(val_logits), dim=-1).numpy()
    pred = probs.argmax(axis=1)
    correct = (pred == target[val_idx]).astype(np.float32)
    conf = probs.max(axis=1)
    order = np.argsort(-conf)
    gating = {}
    for cov in [0.25, 0.5, 0.75, 1.0]:
        k = max(1, int(round(cov * len(val_idx))))
        gating[f"coverage_{int(cov * 100)}"] = round(float(correct[order[:k]].mean()), 4)
    for thr in [0.5, 0.7, 0.9]:
        m = conf >= thr
        gating[f"acc_conf>={thr}"] = {"coverage": round(float(m.mean()), 4),
                                      "accuracy": round(float(correct[m].mean()), 4) if m.any() else None}
    results["gating"] = gating

    # 基线（同一 val 掩码；未校准，只比 top1/MRR）
    def base_metrics(logits, mask):
        if mask.sum() == 0:
            return None
        return compute_metrics(torch.from_numpy(logits[mask].astype(np.float32)), torch.from_numpy(val_target[mask]))

    masks = {"all": np.ones(len(val_idx), bool), "seen": seen_val, "unseen": ~seen_val}
    combo_mem = np.where(seen_val[:, None], mem_all[val_idx], sim_q[val_idx])
    baselines = {"textsim_quoted": {}, "memory_fallback": {}, "semantic_memory_fallback": {}}
    for key, arr in [("textsim_quoted", sim_q[val_idx]), ("memory_fallback", combo_mem),
                     ("semantic_memory_fallback", np.where(seen_val[:, None], mem_all[val_idx], sem_all[val_idx]))]:
        for mn, mm in masks.items():
            baselines[key][mn] = base_metrics(arr, mm)
    if rwkv_q_norm is not None:
        for key, arr in [("rwkv_semantic_fallback", np.where(seen_val[:, None], mem_all[val_idx], rsem_all[val_idx])),
                         ("rwkv_sem_only", rsem_all[val_idx])]:
            baselines[key] = {mn: base_metrics(arr, mm) for mn, mm in masks.items()}
    if ocr_score is not None:
        baselines["ocr_only"] = {mn: base_metrics(ocr_score[val_idx], mm) for mn, mm in masks.items()}
    results["baselines"] = baselines
    results["history"] = history

    np.savez(args.out_dir / "val_probs.npz", probs=probs, target=target[val_idx],
             ids=np.array([rows[i]["id"] for i in val_idx]), seen=seen_val)
    torch.save({"state_dict": model.state_dict(), "args": vars(args),
                "feat_mean": mu.squeeze(0), "feat_std": sd.squeeze(0),
                "temperature": temp, "best_epoch": best["epoch"], "feature_names": feat_names},
               args.out_dir / "fusion_head.pt")
    (args.out_dir / "fusion_eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best_epoch": best["epoch"], "temperature": round(float(temp), 4),
                      "fusion": results["fusion"], "gating": gating,
                      "baselines_top1": {k: {m: (v[m]["top1"] if v[m] else None) for m in masks} for k, v in baselines.items()}},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
