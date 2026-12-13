"""在冻结 RWKV hidden 上训练灵动岛助手回复情绪头（8 类线性）。

与意图头同一配方：标准化 + 九分类线性（LBFGS, strong_wolfe, 0.01·L2），
训练后把标准化折入 weight/bias，导出可直接 `W h + b` 的 JSON。

用法（仓库根）：
  uv run --no-project rwkv-router/training/.venv/Scripts/python.exe \
      client/scripts/jev/train_rwkv_emotion_head.py \
      --data-dir client/.ai00-x-dev/jev/rwkv-emotion \
      --out client/.ai00-x-dev/jev/rwkv-emotion/emotion-head.json \
      --report client/.ai00-x-dev/jev/rwkv-emotion/report.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

LABELS = ("neutral", "happy", "excited", "curious", "thinking", "concerned", "sad", "surprised")


def load_hidden(path: Path, expected: int) -> torch.Tensor:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows.append((row["idx"], row["hidden"]))
    rows.sort(key=lambda item: item[0])
    indices = [index for index, _ in rows]
    if indices != list(range(expected)):
        raise ValueError(f"{path}: expected indices 0..{expected - 1}, got {len(indices)} rows")
    return torch.tensor([hidden for _, hidden in rows], dtype=torch.float32)


def load_labels(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fit_linear(features: torch.Tensor, labels: torch.Tensor, classes: int, seed: int = 42, weights=None):
    torch.manual_seed(seed)
    mean = features.mean(0)
    scale = features.std(0, correction=0).clamp_min(1e-5)
    normalized = (features - mean) / scale
    head = torch.nn.Linear(features.shape[1], classes)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=150, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        errors = torch.nn.functional.cross_entropy(head(normalized), labels, reduction="none")
        data_loss = errors.mean() if weights is None else (errors * weights).sum() / weights.sum()
        value = data_loss + 0.01 * head.weight.square().sum()
        value.backward()
        return value

    optimizer.step(loss)
    with torch.no_grad():
        weight = (head.weight / scale).contiguous()
        bias = (head.bias - weight @ mean).contiguous()
        torch.testing.assert_close(head(normalized), features @ weight.T + bias, atol=2e-4, rtol=1e-4)
    return {"mean": mean, "scale": scale, "weight": weight, "bias": bias}


def metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    correct = pred == labels
    count = len(LABELS)
    confusion = np.zeros((count, count), dtype=np.int64)
    for gold, guess in zip(labels, pred):
        confusion[gold, guess] += 1
    f1 = 2 * np.diag(confusion) / np.maximum(confusion.sum(0) + confusion.sum(1), 1)
    confidence = probs.max(1)
    return {
        "correct": int(correct.sum()),
        "count": int(len(labels)),
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            LABELS[i]: {
                "correct": int(confusion[i, i]),
                "count": int(confusion[i].sum()),
                "f1": float(f1[i]),
            }
            for i in range(count)
        },
        "confusion": confusion.tolist(),
        "thresholds": {
            str(level): {
                "accepted": int((confidence >= level).sum()),
                "correct": int((correct & (confidence >= level)).sum()),
            }
            for level in (0.5, 0.6, 0.7)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--backbone", default="rwkv-3B-g1n-20261212-int8")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_rows = load_labels(args.data_dir / "train-v1.labels.json")
    eval_rows = load_labels(args.data_dir / "eval-v1.labels.json")
    x_train = load_hidden(args.data_dir / "train-v1-emotion-base-seedq.features.jsonl", len(train_rows))
    x_eval = load_hidden(args.data_dir / "eval-v1-emotion-base-seedq.features.jsonl", len(eval_rows))
    y_train = torch.tensor([LABELS.index(row["label"]) for row in train_rows])
    y_eval = np.asarray([LABELS.index(row["label"]) for row in eval_rows])

    counts = np.bincount(y_train.numpy(), minlength=len(LABELS))
    class_weights = len(y_train) / (len(LABELS) * np.maximum(counts, 1))
    weights = torch.tensor([class_weights[y] for y in y_train.numpy()], dtype=torch.float32)
    head = fit_linear(x_train, y_train, len(LABELS), seed=args.seed, weights=weights)
    logits = (x_eval @ head["weight"].T + head["bias"]).numpy()
    report = metrics(logits, y_eval)
    by_source = {}
    sources = np.asarray([row.get("source", "synthetic") for row in eval_rows])
    for source in sorted(set(sources)):
        mask = sources == source
        by_source[source] = metrics(logits[mask], y_eval[mask])
    by_lang = {}
    langs = np.asarray([row.get("lang", "zh") for row in eval_rows])
    for lang in sorted(set(langs)):
        mask = langs == lang
        by_lang[lang] = metrics(logits[mask], y_eval[mask])

    payload = {
        "kind": "linear",
        "mean": head["mean"].tolist(),
        "scale": head["scale"].tolist(),
        "weight": head["weight"].tolist(),
        "bias": head["bias"].tolist(),
        "labels": list(LABELS),
        "num_classes": len(LABELS),
        "temperature": 1.0,
        "prompt": "emotion-base-seedq",
        "trained_on": "full",
        "train_rows": len(train_rows),
        "backbone": args.backbone,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"backbone": args.backbone, "labels": LABELS, **report,
                                       "by_source": by_source, "by_lang": by_lang},
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"eval {report['correct']}/{report['count']} acc={report['accuracy']:.3f} F1={report['macro_f1']:.3f}")
    for label in LABELS:
        item = report["per_class"][label]
        print(f"  {label:10s} {item['correct']:3d}/{item['count']:3d} f1={item['f1']:.3f}")
    for source, item in by_source.items():
        print(f"  [{source}] {item['correct']}/{item['count']} acc={item['accuracy']:.3f} F1={item['macro_f1']:.3f}")
    for lang, item in by_lang.items():
        print(f"  <{lang}> {item['correct']}/{item['count']} acc={item['accuracy']:.3f} F1={item['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
