"""Train, calibrate and evaluate decision heads on frozen RWKV 3B hidden states.

Two probes from the Jev comparison are reproduced on the fixed 270-row
island-intent set: a standardized nine-way linear head and a 64-unit MLP.
Temperature scaling is fitted on a grouped 80/20 holdout of the training rows
(groups = scenario/source id, so no scenario spans the split), then accuracy,
macro F1, ECE and NLL are reported on eval before/after calibration.

Usage (repo root):
  uv run --no-project rwkv-router/training/.venv/Scripts/python.exe \
      client/scripts/jev/train_rwkv_intent_head.py \
      --data-dir client/.ai00-x-dev/jev/rwkv-intent \
      --variants v1,v1v2 --prompt spec-base-seedq --architectures linear,mlp64 \
      --out client/.ai00-x-dev/jev/rwkv-intent/report.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

LABELS = ("qa", "vision", "desktop", "navigate", "delegate", "followup", "projects", "tasks", "clarify")
JEV_BASELINE = {"v1": {"correct": 228, "count": 270, "accuracy": 0.844}, "v1v2": {"correct": 230, "count": 270, "accuracy": 0.852}}


def load_hidden(path, expected_rows):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows.append((row["idx"], row["hidden"]))
    rows.sort(key=lambda item: item[0])
    indices = [index for index, _ in rows]
    if indices != list(range(expected_rows)):
        raise ValueError(f"{path}: expected indices 0..{expected_rows - 1}, got {len(indices)} rows")
    return torch.tensor([hidden for _, hidden in rows], dtype=torch.float32)


def grouped_split(groups, labels, fraction, seed):
    """Hold out whole scenario groups per class (~fraction of each class)."""
    rng = np.random.default_rng(seed)
    y = labels.tolist()
    calib = set()
    for cls in sorted(set(y)):
        by_group = {}
        for index, label in enumerate(y):
            if label == cls:
                by_group.setdefault(groups[index], []).append(index)
        keys = sorted(by_group)
        rng.shuffle(keys)
        target = max(1, round(sum(len(v) for v in by_group.values()) * fraction))
        count = 0
        for key in keys:
            if count >= target:
                break
            calib.update(by_group[key])
            count += len(by_group[key])
    calib = sorted(calib)
    held = set(calib)
    return [index for index in range(len(y)) if index not in held], calib


def fit_linear(features, labels, class_count=len(LABELS), seed=42, weights=None):
    torch.manual_seed(seed)
    stats = features if weights is None else features[weights > 0]
    mean = stats.mean(0)
    scale = stats.std(0, correction=0).clamp_min(1e-5)
    normalized = (features - mean) / scale
    head = torch.nn.Linear(features.shape[1], class_count)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=120, line_search_fn="strong_wolfe")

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
    return {"kind": "linear", "mean": mean, "scale": scale, "weight": weight, "bias": bias}


def fit_mlp(features, labels, hidden=64, epochs=60, batch=128, class_count=len(LABELS), seed=42, weights=None):
    """Jev compare_architectures recipe: 1x64 GELU MLP, AdamW 1e-3 / wd 0.05, 60 epochs."""
    torch.manual_seed(seed)
    stats = features if weights is None else features[weights > 0]
    mean = stats.mean(0)
    scale = stats.std(0, correction=0).clamp_min(1e-5)
    normalized = (features - mean) / scale
    model = torch.nn.Sequential(
        torch.nn.Linear(features.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, class_count)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
    for _ in range(epochs):
        for indices in torch.randperm(len(normalized)).split(batch):
            optimizer.zero_grad()
            errors = torch.nn.functional.cross_entropy(model(normalized[indices]), labels[indices], reduction="none")
            loss = errors.mean() if weights is None else (errors * weights[indices]).sum() / weights[indices].sum()
            loss.backward()
            optimizer.step()
    return {"kind": f"mlp{hidden}", "mean": mean, "scale": scale, "model": model}


def predict(head, features):
    if head["kind"] == "linear":
        return (features @ head["weight"].T + head["bias"]).detach().numpy()
    with torch.no_grad():
        return head["model"]((features - head["mean"]) / head["scale"]).numpy()


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def expected_calibration_error(probs, labels, bins=15):
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        low, high = edges[i], edges[i + 1]
        mask = (confidence > low) & (confidence <= high) if i > 0 else (confidence >= low) & (confidence <= high)
        if mask.any():
            ece += abs(correct[mask].mean() - confidence[mask].mean()) * mask.sum() / len(labels)
    return float(ece)


def nll(logits, labels, temperature=1.0):
    probs = softmax(logits / temperature)
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-9, None)).mean())


def fit_temperature(logits, labels):
    """Grid + golden-section search for the NLL-minimising temperature (argmax unchanged)."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    def objective(t):
        return nll(logits, labels, t)

    grid = np.geomspace(0.05, 100.0, 80)
    values = [objective(float(t)) for t in grid]
    best = int(np.argmin(values))
    a = float(grid[max(best - 1, 0)])
    b = float(grid[min(best + 1, len(grid) - 1)])
    ratio = (np.sqrt(5) - 1) / 2
    for _ in range(60):
        c, d = b - ratio * (b - a), a + ratio * (b - a)
        if objective(c) < objective(d):
            b = d
        else:
            a = c
    return (a + b) / 2


def metrics(logits, labels, temperature=1.0):
    probs = softmax(np.asarray(logits, dtype=np.float64) / temperature)
    prediction = probs.argmax(1)
    confidence = probs.max(1)
    correct = prediction == labels
    counts = np.bincount(labels * len(LABELS) + prediction, minlength=len(LABELS) ** 2)
    confusion = counts.reshape(len(LABELS), len(LABELS))
    f1 = 2 * np.diag(confusion) / np.maximum(confusion.sum(0) + confusion.sum(1), 1)
    return {
        "correct": int(correct.sum()),
        "count": int(len(labels)),
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1.mean()),
        "ece": expected_calibration_error(probs, labels),
        "nll": nll(np.asarray(logits, dtype=np.float64), labels, temperature),
        "per_class": {
            label: {"correct": int(confusion[i, i]), "count": int(confusion[i].sum()), "f1": float(f1[i])}
            for i, label in enumerate(LABELS)
        },
        "thresholds": {
            str(level): {
                "count": int((confidence >= level).sum()),
                "correct": int((correct & (confidence >= level)).sum()),
            }
            for level in (0.7, 0.8, 0.9)
        },
        "confusion": confusion.tolist(),
    }


def export_head(head, path, temperature, metadata):
    if head["kind"] == "linear":
        payload = {
            "kind": "linear",
            "mean": head["mean"].tolist(),
            "scale": head["scale"].tolist(),
            "weight": head["weight"].tolist(),
            "bias": head["bias"].tolist(),
        }
    else:
        model = head["model"]
        payload = {
            "kind": head["kind"],
            "mean": head["mean"].tolist(),
            "scale": head["scale"].tolist(),
            "w1": model[0].weight.tolist(),
            "b1": model[0].bias.tolist(),
            "w2": model[2].weight.tolist(),
            "b2": model[2].bias.tolist(),
        }
    payload.update({"labels": LABELS, "num_classes": len(LABELS), "temperature": temperature, **metadata})
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--variants", default="v1,v1v2")
    parser.add_argument("--prompt", default="base")
    parser.add_argument("--feature-tag", default="", help="suffix for feature files, e.g. -0b")
    parser.add_argument("--backbone", default="rwkv-3B-g1m-1130-int8")
    parser.add_argument("--architectures", default="linear,mlp64")
    parser.add_argument("--calib-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-seed", type=int, default=42)
    parser.add_argument("--sample-weights", type=Path, help="optional JSON array of per-row fit weights")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    eval_labels_rows = json.loads((args.data_dir / "eval-v1.labels.json").read_text(encoding="utf-8"))
    x_eval = load_hidden(args.data_dir / f"eval-v1-{args.prompt}{args.feature_tag}.features.jsonl", len(eval_labels_rows))
    y_eval = np.asarray([LABELS.index(row["label"]) for row in eval_labels_rows])
    report = {
        "backbone": args.backbone,
        "feature": "mean-pooled hidden",
        "prompt": args.prompt,
        "feature_tag": args.feature_tag,
        "labels": LABELS,
        "runs": {},
    }
    weights = None
    if args.sample_weights:
        weights = torch.tensor(json.loads(args.sample_weights.read_text(encoding="utf-8")), dtype=torch.float32)
        report["sample_weights"] = str(args.sample_weights)
    fitters = {
        "linear": lambda x, y, w: fit_linear(x, y, seed=args.fit_seed, weights=w),
        "mlp64": lambda x, y, w: fit_mlp(x, y, seed=args.fit_seed, weights=w),
    }

    for variant in args.variants.split(","):
        name = variant.strip()
        label_rows = json.loads((args.data_dir / f"train-{name}.labels.json").read_text(encoding="utf-8"))
        x_train = load_hidden(args.data_dir / f"train-{name}-{args.prompt}{args.feature_tag}.features.jsonl", len(label_rows))
        y_train = np.asarray([LABELS.index(row["label"]) for row in label_rows])
        if weights is not None and len(weights) != len(y_train):
            raise ValueError(f"sample weights: {len(weights)} != train rows {len(y_train)}")
        groups = [row.get("group", row["id"]) for row in label_rows]
        fit_idx, calib_idx = grouped_split(groups, torch.from_numpy(y_train), args.calib_frac, args.seed)
        run = {
            "train_rows": len(y_train),
            "jev_baseline": JEV_BASELINE.get(name),
            "split": {
                "method": "grouped by scenario/source id, stratified per class",
                "fit": len(fit_idx),
                "calib": len(calib_idx),
                "calib_fraction": args.calib_frac,
                "seed": args.seed,
            },
            "architectures": {},
        }
        for architecture in args.architectures.split(","):
            architecture = architecture.strip()
            fit = fitters[architecture]
            full_head = fit(x_train, torch.from_numpy(y_train), weights)
            full_metrics = metrics(predict(full_head, x_eval), y_eval)
            full_metrics["jev_baseline"] = JEV_BASELINE.get(name)
            export_head(full_head, args.out.parent / f"head-rwkv-{name}-{args.prompt}{args.feature_tag}-{architecture}.json", 1.0,
                        {"variant": name, "prompt": args.prompt, "trained_on": "full", "train_rows": int(len(y_train))})

            split_head = fit(x_train[fit_idx], torch.from_numpy(y_train[fit_idx]),
                             None if weights is None else weights[fit_idx])
            calib_logits = predict(split_head, x_train[calib_idx])
            y_calib = y_train[calib_idx]
            temperature = fit_temperature(calib_logits, y_calib)
            eval_logits = predict(split_head, x_eval)
            before = metrics(eval_logits, y_eval)
            after = metrics(eval_logits, y_eval, temperature)
            export_head(split_head, args.out.parent / f"head-rwkv-{name}-{args.prompt}{args.feature_tag}-{architecture}-calibrated.json", temperature,
                        {"variant": name, "prompt": args.prompt, "trained_on": "fit-split", "train_rows": int(len(fit_idx)),
                         "calib_rows": int(len(calib_idx))})
            run["architectures"][architecture] = {
                "full": full_metrics,
                "calibrated": {
                    "temperature": temperature,
                    "calibration_split": {"nll": nll(calib_logits, y_calib),
                                          "nll_calibrated": nll(calib_logits, y_calib, temperature)},
                    "eval_uncalibrated": before,
                    "eval_calibrated": after,
                },
            }
            print(
                f"{name}/{architecture}: full {full_metrics['correct']}/{full_metrics['count']} "
                f"acc={full_metrics['accuracy']:.3f} F1={full_metrics['macro_f1']:.3f} ECE={full_metrics['ece']:.3f} | "
                f"fit{len(fit_idx)} T={temperature:.3f} "
                f"acc={after['accuracy']:.3f} ECE {before['ece']:.3f}->{after['ece']:.3f}"
            )
        report["runs"][name] = run

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
