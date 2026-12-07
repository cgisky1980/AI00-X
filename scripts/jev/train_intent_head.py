"""Train a 5-way linear intent head on frozen Jev decision states.

Usage (from client/):
  C:/work/ajev/Qwen-Audio-Jev/.venv/Scripts/python.exe scripts/jev/train_intent_head.py \
      --features .ai00-x-dev/jev/eval/features-clean.npz --test-voice yaoyao \
      --output .ai00-x-dev/jev/eval/head-speaker.npz
"""
import argparse
import json

import numpy as np
import torch
from torch import nn

LABELS = ["直接问答", "新建委托", "跟进委托", "桌面操作", "需澄清"]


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


def evaluate(model, mean, std, X, y):
    with torch.no_grad():
        logits = model(torch.tensor((X - mean) / std, dtype=torch.float32))
        predictions = logits.argmax(-1).numpy()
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--test-voice", default="yaoyao")
    parser.add_argument("--random-split", action="store_true")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    data = np.load(args.features, allow_pickle=True)
    X, y, voice = data["X"].astype(np.float32), data["y"].astype(np.int64), data["voice"]
    rng = np.random.default_rng(42)
    if args.random_split:
        train, test = [], []
        for label in range(len(LABELS)):
            indices = np.where(y == label)[0]
            rng.shuffle(indices)
            cut = max(1, int(round(len(indices) * 0.2)))
            test.extend(indices[:cut].tolist())
            train.extend(indices[cut:].tolist())
    else:
        test = np.where(voice == args.test_voice)[0].tolist()
        train = np.where(voice != args.test_voice)[0].tolist()
    train, test = np.array(train), np.array(test)

    mean = X[train].mean(0)
    std = X[train].std(0) + 1e-6
    model = nn.Linear(X.shape[1], len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss()
    X_train = torch.tensor((X[train] - mean) / std, dtype=torch.float32)
    y_train = torch.tensor(y[train], dtype=torch.long)
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 200 == 0:
            print(f"[train] epoch {epoch + 1} loss {loss.item():.4f}", flush=True)

    result = evaluate(model, mean, std, X[test], y[test])
    result.update({"train": int(len(train)), "test": int(len(test)),
                   "test_voice": None if args.random_split else args.test_voice})
    weight = model.weight.detach().numpy().astype(np.float32)
    bias = model.bias.detach().numpy().astype(np.float32)
    np.savez(args.output, weight=weight, bias=bias, mean=mean.astype(np.float32),
             std=std.astype(np.float32))
    if args.report:
        open(args.report, "w", encoding="utf-8").write(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("accuracy", "macro_f1", "train", "test", "test_voice")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
