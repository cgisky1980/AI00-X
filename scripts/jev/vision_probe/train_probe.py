"""Step 1 视觉 JEV 探针：SigLIP2-Base 小视觉塔 + 现网 router-0.1B-int8 文字 hidden 融合选候选。

任务：截图 + 文字问题（指令）+ K=8 候选框 → 选 1 概率分布（Jev 范式）。
主臂 fusion = 候选视觉特征 v_i × 文字 hidden t（router-0.1B-int8, 768 维）交互打分；
辅助消融 vision_only = 仅 js 视觉特征（说明文字 hidden 增量，不作路线分支）。
3 seeds、温度校准、预注册判据。

用法（在 client/ 下）：
  uv run --no-project --with torch --with numpy scripts/jev/vision_probe/train_probe.py \
    --feats .ai00-x-dev/eval/vision-probe/feats --data .ai00-x-dev/eval/vision-probe/spot \
    --out .ai00-x-dev/eval/vision-probe/report.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

SEEDS = (42, 1337, 2024)
GATE_TOP1 = 0.45
GATE_MRR = 0.55
GATE_WEAK_TOP1 = 0.25
GATE_SMALL_TOP1 = 0.30
GATE_ECE = 0.05
RANDOM_TOP1 = 1.0 / 8.0
RANDOM_MRR = float(np.mean([1.0 / r for r in range(1, 9)]))


def load_inputs(data: Path, feats: Path):
    rows = [json.loads(l) for l in (data / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sig = np.load(feats / "siglip_feats.npz", allow_pickle=False)
    assert list(sig["ids"]) == [r["id"] for r in rows], "siglip ids mismatch rows order"
    cand = sig["cand"].astype(np.float32)  # (N,K,Dv+4)
    rwkv = np.load(feats / "rwkv_text.npz", allow_pickle=False)
    key_index = {str(k): i for i, k in enumerate(rwkv["keys"])}
    text = rwkv["hidden"].astype(np.float32)
    t_en = np.stack([text[key_index[r["instruction"]]] for r in rows])
    zh_t = np.zeros_like(t_en)
    for i, r in enumerate(rows):
        if r.get("zh") and r["zh"] in key_index:
            zh_t[i] = text[key_index[r["zh"]]]
    meta = {}
    for name in ("siglip_meta.json", "rwkv_text_meta.json"):
        p = feats / name
        if p.is_file():
            meta[name.replace(".json", "")] = json.loads(p.read_text(encoding="utf-8"))
    return rows, cand, t_en, zh_t, meta


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    labels = labels.reshape(-1)
    logits = logits.reshape(-1, logits.shape[-1])
    for t in np.geomspace(0.05, 20.0, 200):
        z = np.clip(logits / t, -30, 30)
        z = z - z.max(axis=-1, keepdims=True)
        prob = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
        p_gt = np.clip(prob[np.arange(len(labels)), labels], 1e-9, 1.0)
        nll = float(-np.mean(np.log(p_gt)))
        if nll < best_nll:
            best_t, best_nll = float(t), float(nll)
    return best_t


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Head:
    """K 候选共享打分器：v_i 投影 + 文本条件投影与逐元素交互，输出 K 个 logit。"""

    def __init__(self, v_dim: int, t_dim: int, d: int = 256, hidden: int = 256, use_text: bool = True, seed: int = 0):
        import torch.nn as nn

        self.use_text = use_text

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.v_proj = nn.Linear(v_dim, d)
                if use_text:
                    self.t_proj = nn.Linear(t_dim, d)
                    in_dim = d * 3
                else:
                    in_dim = d
                self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

            def forward(self, v, t=None):
                h = self.v_proj(v)
                if use_text:
                    q = self.t_proj(t)[:, None, :].expand_as(h)
                    x = torch.cat([h, q, h * q], dim=-1)
                else:
                    x = h
                return self.mlp(x).squeeze(-1)

        self.net = Net()
        self.seed = seed

    def fit(self, v, t, y, epochs=150, lr=1e-3, wd=1e-2, batch=64):
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)
        n = len(y)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=wd)
        v_t = torch.tensor(v, dtype=torch.float32)
        t_t = torch.tensor(t, dtype=torch.float32) if t is not None else None
        y_t = torch.tensor(y, dtype=torch.long)
        for _ in range(epochs):
            perm = rng.permutation(n)
            for off in range(0, n, batch):
                idx = perm[off:off + batch]
                opt.zero_grad()
                logits = self.net(v_t[idx], t_t[idx] if t_t is not None else None)
                loss = torch.nn.functional.cross_entropy(logits, y_t[idx])
                loss.backward()
                opt.step()
        return self

    def logits(self, v, t):
        import torch

        with torch.no_grad():
            out = self.net(torch.tensor(v, dtype=torch.float32),
                           torch.tensor(t, dtype=torch.float32) if t is not None else None)
            return out.numpy()


def metrics(prob: np.ndarray, y: np.ndarray, temp: float | None = None) -> dict:
    p = prob if temp is None else softmax(np.log(np.clip(prob, 1e-12, 1.0)) / temp)
    n = len(y)
    pred = p.argmax(axis=1)
    top1 = float((pred == y).mean())
    ranks = np.argsort(np.argsort(-p, axis=1), axis=1)
    gt_rank = ranks[np.arange(n), y]
    mrr = float(np.mean(1.0 / (gt_rank + 1)))
    p_gt = p[np.arange(n), y]
    brier = float(np.mean((p_gt - 1.0) ** 2))
    # ECE：把“GT 概率是否≥0.5 且预测正确”……用多类 15-bin 简化口径：对 GT 概率做置信校准
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p_gt >= lo) & (p_gt < hi if hi < 1 else p_gt <= hi)
        if m.any():
            ece += m.mean() * abs(float((pred[m] == y[m]).mean()) - float(p_gt[m].mean()))
    conf = p.max(axis=1)
    acc = (pred == y).astype(np.float64)
    cov90 = 0.0
    for tau in np.unique(np.round(conf, 4)):
        sel = conf >= tau
        if sel.any() and acc[sel].mean() >= 0.90:
            cov90 = max(cov90, float(sel.mean()))
    return {
        "n": int(n),
        "top1": round(top1, 4),
        "mrr": round(mrr, 4),
        "brier": round(brier, 4),
        "ece": round(float(ece), 4),
        "coverage_at_precision_0.90": round(cov90, 4),
    }


def run_quick(v: np.ndarray, t: np.ndarray | None, y: np.ndarray, split_arr: np.ndarray, seed: int = 42) -> dict:
    """单 seed 快速诊断（仅 en 行）：返回 test top1 / mrr。"""
    train_ids = np.where(split_arr == "train")[0]
    test_ids = np.where(split_arr == "test")[0]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(train_ids))
    n_cal = max(8, int(0.15 * len(perm)))
    fit_ids = train_ids[perm[n_cal:]]
    cal_ids = train_ids[perm[:n_cal]]
    head = Head(v.shape[-1], t.shape[-1] if t is not None else 1, use_text=t is not None, seed=seed)
    head.fit(v[fit_ids], t[fit_ids] if t is not None else None, y[fit_ids])
    temp = fit_temperature(head.logits(v[cal_ids], t[cal_ids] if t is not None else None), y[cal_ids])
    p = softmax(head.logits(v[test_ids], t[test_ids] if t is not None else None) / temp)
    return {"top1": round(float((p.argmax(1) == y[test_ids]).mean()), 4),
            "mrr": round(float(metrics(p, y[test_ids])["mrr"]), 4)}


def main() -> None:
    global GATE_TOP1, GATE_MRR, GATE_SMALL_TOP1
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--feats", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--top1-gate", type=float, default=GATE_TOP1)
    parser.add_argument("--mrr-gate", type=float, default=GATE_MRR)
    parser.add_argument("--small-gate", type=float, default=GATE_SMALL_TOP1)
    parser.add_argument("--shuffle-drop-gate", type=float, default=0.10)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=256)
    args = parser.parse_args()
    GATE_TOP1, GATE_MRR, GATE_SMALL_TOP1 = args.top1_gate, args.mrr_gate, args.small_gate

    import torch

    torch.set_num_threads(4)
    rows, cand, t_en, zh_t, meta = load_inputs(args.data, args.feats)
    y_all = np.array([r["gt_index"] for r in rows], dtype=np.int64)
    split = np.array([r["split"] for r in rows])
    subset = np.array([r["subset"] for r in rows])
    dtype = np.array([r["data_type"] for r in rows])
    source = np.array([r["data_source"] for r in rows])
    area = np.array([r["target_area"] for r in rows], dtype=np.float32)
    zh_mask = np.array([bool(r.get("zh")) for r in rows])
    small_thr = float(np.median(area))
    train_ids = np.where(split == "train")[0]
    test_ids = np.where(split == "test")[0]

    # 训练 item：(row, lang)
    items = [(int(i), "en") for i in train_ids] + [(int(i), "zh") for i in train_ids if zh_mask[i]]
    item_rows = np.array([i for i, _ in items])
    item_lang = [lang for _, lang in items]
    item_text = np.stack([(t_en[i] if lang == "en" else zh_t[i]) for i, lang in items])

    # 标准化（fit 只用 train 行）
    v_fit = cand[train_ids].reshape(-1, cand.shape[-1])
    v_mu, v_sd = v_fit.mean(0), v_fit.std(0) + 1e-6
    t_mu, t_sd = item_text.mean(0), item_text.std(0) + 1e-6
    v_norm = (cand - v_mu) / v_sd
    t_norm = (t_en - t_mu) / t_sd
    zh_norm = (zh_t - t_mu) / t_sd

    report = {
        "meta": meta,
        "data": {
            "rows": len(rows), "train": int(len(train_ids)), "test": int(len(test_ids)),
            "train_items": len(items), "zh_rows": int(zh_mask.sum()),
            "zh_test": int((zh_mask & (split == "test")).sum()),
            "test_sources": sorted(set(map(str, source[test_ids]))),
            "small_area_threshold": round(small_thr, 5),
        },
        "random_baseline": {"top1": round(RANDOM_TOP1, 4), "mrr": round(RANDOM_MRR, 4)},
        "arms": {}, "gates": {}, "verdict": "",
    }

    seed_preds: dict[str, dict] = {}
    for arm, use_text in (("fusion", True), ("vision_only", False)):
        arms_seeds = []
        for seed in SEEDS:
            rng = np.random.RandomState(seed)
            perm = rng.permutation(len(items))
            n_cal = max(8, int(0.15 * len(perm)))
            cal_pos, fit_pos = perm[:n_cal], perm[n_cal:]
            fit_rows = item_rows[fit_pos]
            fit_lang = [item_lang[j] for j in fit_pos]
            x_v = np.stack([v_norm[r] for r in fit_rows])
            x_t = None
            if use_text:
                x_t = np.stack([t_norm[r] if lang == "en" else zh_norm[r] for r, lang in zip(fit_rows, fit_lang)])
            head = Head(cand.shape[-1], t_en.shape[-1], d=args.d, hidden=args.hidden, use_text=use_text, seed=seed)
            head.fit(x_v, x_t, y_all[fit_rows])
            # 校准集
            cal_rows = item_rows[cal_pos]
            cal_lang = [item_lang[j] for j in cal_pos]
            cal_v = np.stack([v_norm[r] for r in cal_rows])
            cal_t = np.stack([t_norm[r] if lang == "en" else zh_norm[r] for r, lang in zip(cal_rows, cal_lang)]) if use_text else None
            temp = fit_temperature(head.logits(cal_v, cal_t), y_all[cal_rows])

            def predict(ids, zt=None):
                v = v_norm[ids]
                t = (t_norm[ids] if zt is None else zt[ids]) if use_text else None
                return softmax(head.logits(v, t) / temp)

            p_en = predict(test_ids)
            zh_test_rows = np.where(zh_mask & (split == "test"))[0]
            p_zh = predict(zh_test_rows, zh_norm) if len(zh_test_rows) else None
            arms_seeds.append({"seed": seed, "temp": round(temp, 3), "p_en": p_en, "p_zh": p_zh})
        # 汇总：seed 平均概率再算指标（更稳），并报告各 seed 的 top1 均值±std
        p_en_avg = np.mean([s["p_en"] for s in arms_seeds], axis=0)
        top1_per_seed = [float((s["p_en"].argmax(1) == y_all[test_ids]).mean()) for s in arms_seeds]
        en_m = metrics(p_en_avg, y_all[test_ids])
        en_m["top1_seed_mean"] = round(float(np.mean(top1_per_seed)), 4)
        en_m["top1_seed_std"] = round(float(np.std(top1_per_seed)), 4)
        arm_out = {"en_test": en_m, "slices": {}}
        # 切片（seed 平均概率）
        def sl(mask):
            sel = np.array([j for j, i in enumerate(test_ids) if mask[i]], dtype=int)
            if len(sel) == 0:
                return {"n": 0}
            return metrics(p_en_avg[sel], y_all[test_ids][sel])
        slice_pairs = [("small_target", area < small_thr), ("large_target", area >= small_thr)]
        for val in sorted(set(map(str, subset))):
            slice_pairs.append((f"subset:{val}", subset == val))
        for val in sorted(set(map(str, dtype))):
            slice_pairs.append((f"type:{val}", dtype == val))
        for val in sorted(set(map(str, source))):
            slice_pairs.append((f"source:{val}", source == val))
        for name, mask in slice_pairs:
            arm_out["slices"][name] = sl(mask)
        if use_text and zh_mask.any():
            zh_rows = np.where(zh_mask & (split == "test"))[0]
            p_zh_avg = np.mean([s["p_zh"] for s in arms_seeds], axis=0)
            arm_out["zh_test"] = metrics(p_zh_avg, y_all[zh_rows])
        report["arms"][arm] = arm_out
        seed_preds[arm] = {"p_en": [s["p_en"] for s in arms_seeds]}

    fusion = report["arms"]["fusion"]["en_test"]
    vision = report["arms"]["vision_only"]["en_test"]
    # ---- 诊断对照：识别候选构造泄漏 / 文字 hidden 是否真被使用 ----
    print("diagnostics...", flush=True)
    rng_d = np.random.RandomState(7)
    y_shuf = rng_d.permutation(y_all)
    text_perm = rng_d.permutation(len(rows))
    diag = {
        "vision_only_no_coords": run_quick(v_norm[..., :-4], None, y_all, split),
        "coords_only": run_quick(v_norm[..., -4:], None, y_all, split),
        "vision_only_label_shuffle": run_quick(v_norm, None, y_shuf, split),
    }
    # fusion 正常训练，测试时把文字 hidden 换成别的样本的
    tr = np.where(split == "train")[0]
    te = np.where(split == "test")[0]
    rng_s = np.random.RandomState(42)
    perm_s = rng_s.permutation(len(tr))
    n_cal_s = max(8, int(0.15 * len(perm_s)))
    fit_s, cal_s = tr[perm_s[n_cal_s:]], tr[perm_s[:n_cal_s]]
    head_s = Head(cand.shape[-1], t_en.shape[-1], use_text=True, seed=42)
    head_s.fit(v_norm[fit_s], t_norm[fit_s], y_all[fit_s])
    temp_s = fit_temperature(head_s.logits(v_norm[cal_s], t_norm[cal_s]), y_all[cal_s])
    p_shuf = softmax(head_s.logits(v_norm[te], t_norm[text_perm[te]]) / temp_s)
    diag["fusion_text_shuffle_test"] = {"top1": round(float((p_shuf.argmax(1) == y_all[te]).mean()), 4),
                                        "mrr": round(float(metrics(p_shuf, y_all[te])["mrr"]), 4)}
    report["diagnostics"] = diag
    artifact = bool(vision["top1"] >= GATE_TOP1)
    # bootstrap: fusion - vision_only 的 top1 差（按 seed 平均 correctness）
    rng = np.random.RandomState(0)
    c_f = np.mean([(s.argmax(1) == y_all[test_ids]).astype(np.float64) for s in seed_preds["fusion"]["p_en"]], axis=0)
    c_v = np.mean([(s.argmax(1) == y_all[test_ids]).astype(np.float64) for s in seed_preds["vision_only"]["p_en"]], axis=0)
    diffs = []
    for _ in range(1000):
        idx = rng.randint(0, len(c_f), len(c_f))
        diffs.append(c_f[idx].mean() - c_v[idx].mean())
    diff_mean = float(c_f.mean() - c_v.mean())
    ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    small_top1 = report["arms"]["fusion"]["slices"]["small_target"].get("top1", 0.0)
    g1 = bool(fusion["top1"] >= GATE_TOP1 and fusion["mrr"] >= GATE_MRR and small_top1 >= GATE_SMALL_TOP1)
    shuffle_drop = float(fusion["top1"] - diag["fusion_text_shuffle_test"]["top1"])
    text_used = bool(ci[0] > 0 and shuffle_drop >= args.shuffle_drop_gate)
    report["gates"] = {
        "G1_visual_signal": g1,
        "G1_thresholds": {"top1": GATE_TOP1, "mrr": GATE_MRR, "small_target_top1": GATE_SMALL_TOP1},
        "G1_weak_signal": bool(fusion["top1"] >= GATE_WEAK_TOP1),
        "G2_text_hidden_gain": {
            "fusion_minus_vision_only_top1": round(diff_mean, 4),
            "bootstrap_95ci": [round(ci[0], 4), round(ci[1], 4)],
            "text_shuffle_drop": round(shuffle_drop, 4),
            "shuffle_drop_gate": args.shuffle_drop_gate,
            "positive": bool(ci[0] > 0),
            "text_used": text_used,
        },
        "G3_calibration": bool(fusion["ece"] <= GATE_ECE),
        "G3_threshold": GATE_ECE,
        "candidate_artifact": artifact,
    }
    if artifact:
        verdict = (f"INCONCLUSIVE：候选泄漏——无文字条件的 vision_only 已达 top1={vision['top1']}（≥{GATE_TOP1}）；"
                   f"fusion={fusion['top1']} 不能归因于图文融合（文字增量 {round(diff_mean, 4)}，"
                   f"CI {round(ci[0], 4)}~{round(ci[1], 4)}，打乱文字掉 {round(shuffle_drop, 4)}），ECE={fusion['ece']}")
    elif g1 and text_used and report["gates"]["G3_calibration"]:
        verdict = ("PASS：SigLIP2-Base 小视觉塔 + router-0.1B-int8 hidden 融合有可用信号——文字条件被实际使用、"
                   "校准合格，可进入下一阶段（验收头/真实指令扩充）")
    elif g1 and text_used:
        verdict = ("PASS_SIGNAL（校准未过）：融合信号成立且文字 hidden 有显著增量，但 ECE="
                   f"{fusion['ece']} > {GATE_ECE}；先做校准/置信门控再谈上线")
    elif g1:
        verdict = (f"WEAK_TEXT：top1={fusion['top1']} 达标但文字 hidden 增量不显著/打乱不掉点"
                   f"（增量 {round(diff_mean, 4)}，CI {round(ci[0], 4)}~{round(ci[1], 4)}，打乱掉 {round(shuffle_drop, 4)}）")
    elif report["gates"]["G1_weak_signal"]:
        verdict = "WEAK：有弱信号但未达发布门槛；建议调视觉分辨率/裁剪策略或换更大视觉塔后再测"
    else:
        verdict = "FAIL：冻结 SigLIP2-Base + router-0.1B-int8 hidden 的轻量头不足以支撑候选选择，停止这条线"
    report["verdict"] = verdict
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"arms": {"fusion": report["arms"]["fusion"]["en_test"],
                               "vision_only": report["arms"]["vision_only"]["en_test"],
                               "fusion_zh": report["arms"]["fusion"].get("zh_test")},
                      "diagnostics": report["diagnostics"],
                      "gates": report["gates"], "verdict": verdict}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
