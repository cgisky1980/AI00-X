"""Train and export the five-class intent head for the native Jev path.

Held-out split is by base utterance: qa-05/delegate-05/followup-05/desktop-05/
clarify-05 plus five adversarial items. Standardization is folded into the
exported weight/bias so inference only needs `state @ W^T + b`.

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/train_export_head.py \
      --features .ai00-x-dev/jev/eval/features-all.npz \
      --output .ai00-x-dev/models/jev/jev-intent-head.safetensors \
      --report .ai00-x-dev/jev/eval/report-head.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from torch import nn

LABELS = ["直接问答", "新建委托", "跟进委托", "桌面操作", "需澄清"]
TEST_BASES = {
    *{f"{prefix}-{index:02d}" for prefix in
      ("qa", "delegate", "followup", "desktop", "clarify") for index in range(17, 21)},
    "adv-neg-stop", "adv-neg-assign", "adv-int-conflict", "adv-query-stop", "adv-reassign",
}
BASE_RE = re.compile(r"^(.*?)-(huihui|kangkang|yaoyao)(-n(10|5))?$")


def f1_scores(confusion):
    values = []
    for index in range(len(LABELS)):
        tp = confusion[index][index]
        fp = sum(confusion[other][index] for other in range(len(LABELS)) if other != index)
        fn = sum(confusion[index][other] for other in range(len(LABELS)) if other != index)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return values


def evaluate(model, X, y):
    with torch.no_grad():
        predictions = model(torch.tensor(X, dtype=torch.float32)).argmax(-1).numpy()
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for truth, pred in zip(y, predictions):
        confusion[truth][pred] += 1
    f1s = f1_scores(confusion)
    return {
        "accuracy": float(np.mean(predictions == y)),
        "macro_f1": float(np.mean(f1s)),
        "per_class_f1": dict(zip(LABELS, f1s)),
        "confusion": confusion.tolist(),
        "predictions": predictions.tolist(),
    }


def base_of(item_id):
    match = BASE_RE.match(item_id)
    return match.group(1) if match else item_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--epochs", type=int, default=1200)
    args = parser.parse_args()

    data = np.load(args.features, allow_pickle=True)
    X, y, ids = data["X"].astype(np.float32), data["y"].astype(np.int64), data["id"]
    bases = np.array([base_of(str(value)) for value in ids])
    train_mask = np.array([base not in TEST_BASES for base in bases])
    test_mask = ~train_mask
    print(f"train={train_mask.sum()} test={test_mask.sum()} "
          f"bases={sorted(set(bases[test_mask]))}", flush=True)

    mean = X[train_mask].mean(0)
    std = X[train_mask].std(0) + 1e-6
    X_train = (X[train_mask] - mean) / std
    X_test = (X[test_mask] - mean) / std
    model = nn.Linear(X.shape[1], len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss()
    features = torch.tensor(X_train, dtype=torch.float32)
    targets = torch.tensor(y[train_mask], dtype=torch.long)
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        loss = criterion(model(features), targets)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 300 == 0:
            print(f"epoch {epoch + 1} loss {loss.item():.4f}", flush=True)

    result = evaluate(model, X_test, y[test_mask])
    weight = model.weight.detach().numpy().astype(np.float32)
    bias = model.bias.detach().numpy().astype(np.float32)
    # Fold standardization: state @ W_export^T + b_export
    weight_export = (weight / std[None, :]).astype(np.float32)
    bias_export = (bias - (mean / std) @ weight.T).astype(np.float32)

    output = Path(args.output)
    report = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file({
        "intent_head.weight": weight_export,
        "intent_head.bias": bias_export,
    }, str(output), metadata={
        "labels": json.dumps(LABELS, ensure_ascii=False),
        "held_out": json.dumps(sorted(TEST_BASES), ensure_ascii=False),
        "note": "state @ weight^T + bias; trained on TTS intent set",
    })
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({
        "labels": LABELS,
        "held_out": sorted(TEST_BASES),
        "train": int(train_mask.sum()),
        "test": int(test_mask.sum()),
        **result,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("accuracy", "macro_f1")}, ensure_ascii=False))
    print(json.dumps(result["per_class_f1"], ensure_ascii=False))


if __name__ == "__main__":
    main()
