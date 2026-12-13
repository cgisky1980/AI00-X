# -*- coding: utf-8 -*-
"""Train two-stage JEV route heads on frozen RWKV hidden states.

JEV-1: chat / tool / action / workbench (all rows)
JEV-2: delegate / projects / tasks (workbench rows only)

Usage:
  uv run --with torch scripts/jev/train_route_heads.py --zh-tasks
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch
from audit_route_features import CACHE, digest, verify

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "route"
OUT = ROOT.parents[1] / ".ai00-x-dev/models/jev/candidates"
LABELS1 = ["chat", "tool", "action", "workbench"]
LABELS2 = ["delegate", "projects", "tasks"]


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_features(path: Path, expected: int):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda r: r["idx"])
    assert [r["idx"] for r in rows] == list(range(expected)), f"{path}: idx 不连续"
    return torch.tensor([r["hidden"] for r in rows], dtype=torch.float32), torch.tensor([r["tier"] for r in rows])


def fit(features: torch.Tensor, labels: torch.Tensor, classes: list[str], seed: int = 42):
    torch.manual_seed(seed)
    mean = features.mean(0)
    scale = features.std(0, correction=0).clamp_min(1e-5)
    normalized = (features - mean) / scale
    head = torch.nn.Linear(features.shape[1], len(classes))
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=150, line_search_fn="strong_wolfe")
    counts = torch.bincount(labels, minlength=len(classes)).float()
    class_weight = len(labels) / (len(classes) * counts.clamp_min(1))

    def closure():
        optimizer.zero_grad()
        errors = torch.nn.functional.cross_entropy(head(normalized), labels, reduction="none")
        loss = (errors * class_weight[labels]).mean() + 0.01 * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        weight = (head.weight / scale).contiguous()
        bias = (head.bias - weight @ mean).contiguous()
    return {"kind": "linear", "mean": mean.tolist(), "scale": scale.tolist(),
            "weight": weight.tolist(), "bias": bias.tolist(), "labels": classes}


def evaluate(head: dict, features: torch.Tensor, labels: torch.Tensor, classes: list[str]):
    w = torch.tensor(head["weight"], dtype=torch.float32)
    b = torch.tensor(head["bias"], dtype=torch.float32)
    logits = features @ w.T + b
    pred = logits.argmax(1)
    total = len(labels)
    correct = int((pred == labels).sum())
    per = {}
    for i, name in enumerate(classes):
        mask = labels == i
        per[name] = f"{int((pred[mask] == i).sum())}/{int(mask.sum())}"
    confusion = Counter()
    for t, p in zip(labels.tolist(), pred.tolist()):
        if t != p:
            confusion[f"{classes[t]}->{classes[p]}"] += 1
    return {"correct": correct, "total": total, "accuracy": round(correct / total, 4),
            "per_class": per, "confusions": dict(confusion)}


def task_head(train_rows, x):
    """A Chinese specialist for workbench requests, including unresolved references."""
    from train_multidim_heads import DATA as aux, OUT as base, normalized, validate
    labels = LABELS2 + ["followup", "clarify"]
    seen = {normalized(r["turns"][-1]["content"])
            for path in (ROOT / "benchmarks").glob("*.jsonl") for r in load_rows(path)}
    vectors, targets = [], []
    def add(text, label, vector):
        key = normalized(text)
        if key not in seen:
            seen.add(key)
            vectors.append(vector)
            targets.append(labels.index(label))

    for r, vector in zip(train_rows, x, strict=True):
        if r["locale"] == "zh-CN" and r["old_label"] in labels:
            add(r["text"], r["old_label"], vector)
    hashes = {}
    for kind in ("continuation", "completeness"):
        report = json.loads((base / f"{kind}.manifest.json").read_text())
        for field, suffix in (("features", "all.features"), ("train", "train"), ("calibration", "calibration")):
            path = aux / f"{kind}.{suffix}.jsonl"
            hashes[path.name] = digest(path)
            if hashes[path.name] != report[field + "_sha256"]:
                raise ValueError(f"Drift: {path}")
        train = load_rows(aux / f"{kind}.train.jsonl")
        validate(kind, train + load_rows(aux / f"{kind}.calibration.jsonl"))
        features, _ = load_features(aux / f"{kind}.all.features.jsonl", 1440)
        for r, vector in zip(train, features[:len(train)], strict=True):
            label = {"explicit": "followup", "implicit": "followup", "history": "delegate",
                     "new": "delegate", "reference": "clarify", "absent": "clarify",
                     "ambiguous": "clarify"}.get(r["rationale"])
            if label:
                add(r["text"], label, vector)
    return fit(torch.stack(vectors), torch.tensor(targets), labels), hashes, Counter(labels[i] for i in targets)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--zh-tasks", action="store_true")
    args = parser.parse_args()
    feature_dir = args.features
    torch.set_num_threads(2)
    hashes = verify(DATA, feature_dir)
    args.out = args.out or OUT / ("tasks-zh-v1" if args.zh_tasks else "route-aligned")
    if not args.out.resolve().is_relative_to(OUT.resolve()):
        parser.error("Use a directory under models/jev/candidates")
    train_rows = load_rows(DATA / "route-train-v1.jsonl")
    eval_rows = load_rows(DATA / "route-eval-v1.jsonl")
    xtr, _ = load_features(feature_dir / "route-train-v1.features.jsonl", len(train_rows))
    def save(heads, counts):
        args.out.mkdir(parents=True, exist_ok=True)
        files = {}
        for name, head in heads.items():
            dest = args.out / f"island-{name}-head.json"
            dest.write_text(json.dumps(head, allow_nan=False), encoding="utf8")
            files[dest.name] = digest(dest)
        report = dict(files=files, inputs=hashes, seed=42, counts=counts, enabled=False,
                      locale="zh" if args.zh_tasks else "baseline")
        (args.out / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    if args.zh_tasks:
        head, extra, counts = task_head(train_rows, xtr)
        hashes.update(extra)
        save({"task": head}, counts)
        print(counts)
        return 0
    xev, _ = load_features(feature_dir / "route-eval-v1.features.jsonl", len(eval_rows))
    ytr = torch.tensor([LABELS1.index(r["label"]) for r in train_rows])
    yev = torch.tensor([LABELS1.index(r["label"]) for r in eval_rows])

    head1 = fit(xtr, ytr, LABELS1)
    report1 = evaluate(head1, xev, yev, LABELS1)

    wb_mask = torch.tensor([r["label"] == "workbench" and r["old_label"] in LABELS2 for r in train_rows])
    wb_eval_mask = torch.tensor([r["label"] == "workbench" and r["old_label"] in LABELS2 for r in eval_rows])
    wb_train_rows = [r for r in train_rows if r["label"] == "workbench" and r["old_label"] in LABELS2]
    wb_eval_rows = [r for r in eval_rows if r["label"] == "workbench" and r["old_label"] in LABELS2]
    y2 = torch.tensor([LABELS2.index(r["old_label"]) for r in wb_train_rows])
    y2ev = torch.tensor([LABELS2.index(r["old_label"]) for r in wb_eval_rows])
    head2 = fit(xtr[wb_mask], y2, LABELS2)
    report2 = evaluate(head2, xev[wb_eval_mask], y2ev, LABELS2)

    save({"route": head1, "workbench": head2}, Counter(r["label"] for r in train_rows))
    print(json.dumps({"route": report1, "workbench": report2,
                      "train": dict(Counter(r["label"] for r in train_rows)),
                      "eval": dict(Counter(r["label"] for r in eval_rows))},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
