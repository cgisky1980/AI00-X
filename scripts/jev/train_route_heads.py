# -*- coding: utf-8 -*-
"""Train two-stage JEV route heads on frozen RWKV hidden states.

JEV-1: chat / tool / action / workbench (all rows)
JEV-2: delegate / projects / tasks (workbench rows only)

Usage:
  uv run --no-project python client/scripts/jev/train_route_heads.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "route"
OUT = Path(r"c:\work\ai00-x-dev\client\.ai00-x-dev\jev\rwkv-intent")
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


def main() -> int:
    train_rows = load_rows(DATA / "route-train-v1.jsonl")
    eval_rows = load_rows(DATA / "route-eval-v1.jsonl")
    xtr, _ = load_features(DATA / "route-train-v1.features.jsonl", len(train_rows))
    xev, _ = load_features(DATA / "route-eval-v1.features.jsonl", len(eval_rows))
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

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "island-route-head.json").write_text(json.dumps(head1, ensure_ascii=False), encoding="utf-8")
    (OUT / "island-workbench-head.json").write_text(json.dumps(head2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"route": report1, "workbench": report2,
                      "train": dict(Counter(r["label"] for r in train_rows)),
                      "eval": dict(Counter(r["label"] for r in eval_rows))},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
