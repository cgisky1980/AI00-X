"""Validate the island intent head on captured real traffic.

Capture in the client (opt-in, local only):
  set AI00_X_ISLAND_CAPTURE=1
  # optional: AI00_X_ISLAND_CAPTURE_DIR=<dir>   AI00_X_ISLAND_CAPTURE_EVERY=5
  # -> <app_data_dir>/jev/island-traffic.jsonl

Workflow (repo root):
  # 1) capture -> labeling sheet
  uv run --no-project rwkv-router/training/.venv/Scripts/python.exe \
      client/scripts/jev/validate_real_traffic.py sheet \
      --capture island-traffic.jsonl --out traffic-sheet.jsonl
  # 2) label interactively (or edit `gold` in the JSONL)
  ... validate_real_traffic.py label --sheet traffic-sheet.jsonl
  # 3) extract RWKV hidden states and evaluate the exported head
  ... validate_real_traffic.py evaluate --sheet traffic-sheet.jsonl \
      --head client/.ai00-x-dev/jev/rwkv-intent/head-rwkv-v1v2-spec-base-seedq-linear.json \
      --extractor rwkv-rsv/target/release/examples/extract_router_features.exe \
      --model-path client/.ai00-x-dev/models/rwkv/rwkv-3B-g1m-1130-int8.st \
      --vocab client/.ai00-x-dev/models/rwkv/vocab.json \
      --out traffic-report.json

  # 4) per-user personalization (time-split holdout + global replay + gate)
  ... validate_real_traffic.py personalize --sheet traffic-sheet.jsonl \
      --head client/.ai00-x-dev/jev/rwkv-intent/head-rwkv-v1v2-spec-base-seedq-linear.json \
      --replay-features client/.ai00-x-dev/jev/rwkv-intent/train-v1v2-spec-base-seedq.features.jsonl \
      --replay-labels client/.ai00-x-dev/jev/rwkv-intent/train-v1v2.labels.json \
      --global-eval-features client/.ai00-x-dev/jev/rwkv-intent/eval-v1-spec-base-seedq.features.jsonl \
      --global-eval-labels client/.ai00-x-dev/jev/rwkv-intent/eval-v1.labels.json \
      --extractor rwkv-rsv/target/release/examples/extract_router_features.exe \
      --model-path client/.ai00-x-dev/models/rwkv/rwkv-3B-g1m-1130-int8.st \
      --vocab client/.ai00-x-dev/models/rwkv/vocab.json \
      --head-out personalized-head.json --out personalize-report.json

Personalization accepts the update only when the user time-split holdout improves
and the global 270 eval does not drop by more than --global-tolerance (default 2).

The sheet keeps the verbatim request payload so a human can assign the true
intent. Nothing is uploaded; delete the capture/sheet files when done.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_rwkv_intent_features import LABELS, prompt  # noqa: E402

PROMPT_NAME = "spec-base-seedq"
LABEL_HELP = (
    "qa 问答/解释/翻译/总结; vision 识图(需已提供图片); desktop 实际操作桌面/应用/网页; "
    "navigate 只访问明确网址; delegate 新建委托产出交付物; followup 继续/修改已有委托; "
    "projects 查询项目; tasks 查询任务/待办状态; clarify 目标/附件/引用缺失或有歧义"
)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )


def summarize(payload):
    parts = [f"text={payload.get('text', '')[:120]!r}"]
    for key in ("materials", "history", "linkedTaskIds", "projects", "tasks", "workbenches"):
        value = payload.get(key)
        if isinstance(value, list) and value:
            parts.append(f"{key}={len(value)}")
        elif value:
            parts.append(f"{key}=1")
    return " ".join(parts)


def cmd_sheet(args):
    rows = read_jsonl(args.capture)
    sheet = []
    for index, row in enumerate(rows):
        payload = row.get("payload")
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            continue
        probabilities = row.get("probabilities") or {}
        predicted = row.get("predicted")
        sheet.append(
            {
                "id": index,
                "at": row.get("at"),
                "payload": payload,
                "jev": {"label": predicted, "confidence": probabilities.get(predicted)},
                "gold": "",
            }
        )
    write_jsonl(args.out, sheet)
    print(f"{len(sheet)} captured rows -> {args.out}")
    print(f"next: label with `label --sheet {args.out}` or edit `gold` directly")


def cmd_label(args):
    rows = read_jsonl(args.sheet)
    print("labels:", LABEL_HELP)
    labeled = 0
    for index, row in enumerate(rows):
        if row.get("gold") in LABELS:
            continue
        payload = row.get("payload") or {}
        jev = row.get("jev") or {}
        print(f"\n[{index + 1}/{len(rows)}] {summarize(payload)}")
        print(f"  jev: {jev.get('label')} ({jev.get('confidence')})")
        answer = input("  gold (name/0-8, s=skip, q=quit): ").strip().lower()
        if answer in ("q", "quit"):
            break
        if answer in ("s", "skip", ""):
            continue
        if answer.isdigit() and 0 <= int(answer) < len(LABELS):
            answer = LABELS[int(answer)]
        if answer not in LABELS:
            print(f"  ignored: {answer!r}")
            continue
        row["gold"] = answer
        labeled += 1
        write_jsonl(args.sheet, rows)
    write_jsonl(args.sheet, rows)
    print(f"labeled this run: {labeled}")


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def evaluate(logits, labels, temperature=1.0):
    probs = softmax(np.asarray(logits, dtype=np.float64) / temperature)
    prediction = probs.argmax(1)
    correct = prediction == labels
    counts = np.bincount(labels * len(LABELS) + prediction, minlength=len(LABELS) ** 2)
    confusion = counts.reshape(len(LABELS), len(LABELS))
    f1 = 2 * np.diag(confusion) / np.maximum(confusion.sum(0) + confusion.sum(1), 1)
    confidence = probs.max(1)
    return {
        "correct": int(correct.sum()),
        "count": int(len(labels)),
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1.mean()),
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
        "predictions": [
            {"index": int(i), "gold": LABELS[int(labels[i])], "predicted": LABELS[int(prediction[i])],
             "confidence": float(confidence[i])}
            for i in range(len(labels))
        ],
    }


def load_features(path, rows):
    by_index = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_index[row["idx"]] = row["hidden"]
    if sorted(by_index) != list(range(rows)):
        raise ValueError(f"{path}: expected {rows} feature rows, got {len(by_index)}")
    return np.asarray([by_index[i] for i in range(rows)], dtype=np.float32)


def load_labels(path):
    return [row["label"] for row in json.loads(Path(path).read_text(encoding="utf-8"))]


def extract_hidden(labeled, prefix, extractor, model_path, vocab):
    input_path = Path(f"{prefix}.input.jsonl")
    features_path = Path(f"{prefix}.features.jsonl")
    rows = [{"text": prompt(row["payload"], PROMPT_NAME), "tier": LABELS.index(row["gold"])} for row in labeled]
    write_jsonl(input_path, rows)
    if features_path.exists():
        features_path.unlink()
    env = os.environ.copy()
    env.update(
        {
            "DATA": str(input_path),
            "OUT": str(features_path),
            "MODEL_PATH": str(model_path),
            "VOCAB_JSON": str(vocab),
            "MAX_TOKENS": "512",
            "BATCH": "8",
        }
    )
    subprocess.run([str(extractor)], check=True, env=env)
    return load_features(features_path, len(labeled)), input_path, features_path


def head_normalized(head):
    mean = np.asarray(head["mean"], dtype=np.float32)
    scale = np.asarray(head["scale"], dtype=np.float32)
    weight = np.asarray(head["weight"], dtype=np.float32)
    bias = np.asarray(head["bias"], dtype=np.float32)
    return mean, scale, weight * scale[None, :], bias + weight @ mean


def cmd_evaluate(args):
    sheet = read_jsonl(args.sheet)
    labeled = [row for row in sheet if row.get("gold") in LABELS]
    if not labeled:
        raise SystemExit("no labeled rows; run `label` first or fill `gold` in the sheet")
    out = Path(args.out)
    x, _, _ = extract_hidden(labeled, str(out), args.extractor, args.model_path, args.vocab)

    head = json.loads(Path(args.head).read_text(encoding="utf-8"))
    if head.get("kind") != "linear":
        raise SystemExit(f"unsupported head kind: {head.get('kind')}")
    mean = np.asarray(head["mean"], dtype=np.float32)
    scale = np.asarray(head["scale"], dtype=np.float32)
    weight = np.asarray(head["weight"], dtype=np.float32)
    bias = np.asarray(head["bias"], dtype=np.float32)
    temperature = float(head.get("temperature", 1.0))
    logits = ((x - mean) / scale) @ weight.T + bias
    gold = np.asarray([LABELS.index(row["gold"]) for row in labeled])
    rwkv = evaluate(logits, gold, temperature)

    jev_labels = [row.get("jev", {}).get("label") for row in labeled]
    jev_known = [(row["gold"], label) for row, label in zip(labeled, jev_labels) if label in LABELS]
    jev_correct = sum(1 for gold_label, label in jev_known if gold_label == label)
    agreement = sum(
        1 for row, prediction in zip(labeled, rwkv["predictions"])
        if row.get("jev", {}).get("label") == prediction["predicted"]
    )
    report = {
        "backbone": head.get("variant"),
        "prompt": PROMPT_NAME,
        "head": str(args.head),
        "temperature": temperature,
        "rows": len(labeled),
        "rwkv": rwkv,
        "jev": {
            "labeled_rows": len(jev_known),
            "correct": jev_correct,
            "accuracy": jev_correct / len(jev_known) if jev_known else None,
        },
        "agreement": agreement / len(labeled),
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"rows={len(labeled)} RWKV {rwkv['correct']}/{rwkv['count']} ({rwkv['accuracy']:.3f}) "
          f"F1={rwkv['macro_f1']:.3f} | JEV {jev_correct}/{len(jev_known)} | "
          f"agreement={agreement / len(labeled):.3f}")
    print(f"report -> {out}")


def cmd_personalize(args):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    sheet = read_jsonl(args.sheet)
    labeled = [row for row in sheet if row.get("gold") in LABELS]
    if len(labeled) < args.min_rows:
        raise SystemExit(f"need at least {args.min_rows} labeled rows, got {len(labeled)}")
    order = sorted(range(len(labeled)), key=lambda i: (labeled[i].get("at") or 0, i))
    split = max(1, int(len(labeled) * args.fit_frac))
    fit_idx = np.asarray(order[:split], dtype=np.int64)
    hold_idx = np.asarray(order[split:], dtype=np.int64)
    if len(hold_idx) < args.min_holdout:
        raise SystemExit(f"need at least {args.min_holdout} holdout rows, got {len(hold_idx)}")
    y_user = np.asarray([LABELS.index(row["gold"]) for row in labeled], dtype=np.int64)

    out = Path(args.out)
    x_user, _, _ = extract_hidden(
        labeled, str(out.with_suffix(".user")), args.extractor, args.model_path, args.vocab
    )
    head = json.loads(Path(args.head).read_text(encoding="utf-8"))
    if head.get("kind") != "linear":
        raise SystemExit(f"unsupported head kind: {head.get('kind')}")
    mean, scale, wn, bn = head_normalized(head)
    z_user = (x_user - mean) / scale
    before_hold = evaluate(z_user[hold_idx] @ wn.T + bn, y_user[hold_idx])

    replay_labels = load_labels(args.replay_labels)
    x_replay = load_features(args.replay_features, len(replay_labels))
    y_replay = np.asarray([LABELS.index(label) for label in replay_labels], dtype=np.int64)
    picks = []
    for cls in range(len(LABELS)):
        idx = np.where(y_replay == cls)[0]
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        picks.extend(idx[:max(1, int(len(idx) * args.replay_frac))].tolist())
    cap = max(len(fit_idx) * 2, args.min_replay)
    if len(picks) > cap:
        rng.shuffle(picks)
        picks = picks[:cap]
    picks = np.asarray(sorted(picks), dtype=np.int64)
    z_replay = (x_replay[picks] - mean) / scale
    y_replay = y_replay[picks]

    eval_labels = load_labels(args.global_eval_labels)
    x_eval = load_features(args.global_eval_features, len(eval_labels))
    y_eval = np.asarray([LABELS.index(label) for label in eval_labels], dtype=np.int64)
    z_eval = (x_eval - mean) / scale
    before_global = evaluate(z_eval @ wn.T + bn, y_eval)

    z_fit = torch.tensor(z_user[fit_idx], dtype=torch.float32)
    y_fit = torch.tensor(y_user[fit_idx], dtype=torch.int64)
    z_rep = torch.tensor(z_replay, dtype=torch.float32)
    y_rep = torch.tensor(y_replay, dtype=torch.int64)
    z_hold = torch.tensor(z_user[hold_idx], dtype=torch.float32)
    y_hold = torch.tensor(y_user[hold_idx], dtype=torch.int64)
    z_train = torch.cat([z_fit, z_rep])
    y_train = torch.cat([y_fit, y_rep])
    weights = torch.cat([torch.ones(len(z_fit)), torch.full((len(z_rep),), args.replay_weight)])
    w_t = torch.tensor(wn, dtype=torch.float32, requires_grad=True)
    b_t = torch.tensor(bn, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.AdamW([w_t, b_t], lr=args.lr, weight_decay=0.01)

    best_acc = before_hold["correct"] / before_hold["count"]
    best_w, best_b = wn.copy(), bn.copy()
    best_epoch = 0
    patience = 0
    epochs_run = 0
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        errors = torch.nn.functional.cross_entropy(z_train @ w_t.T + b_t, y_train, reduction="none")
        ((errors * weights).sum() / weights.sum()).backward()
        optimizer.step()
        epochs_run = epoch
        with torch.no_grad():
            accuracy = float(((z_hold @ w_t.T + b_t).argmax(1) == y_hold).float().mean())
        if accuracy > best_acc + 1e-9:
            best_acc = accuracy
            best_w = w_t.detach().numpy().copy()
            best_b = b_t.detach().numpy().copy()
            best_epoch = epoch
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                break

    after_hold = evaluate(z_user[hold_idx] @ best_w.T + best_b, y_user[hold_idx])
    after_global = evaluate(z_eval @ best_w.T + best_b, y_eval)
    holdout_improved = after_hold["correct"] > before_hold["correct"]
    global_ok = after_global["correct"] >= before_global["correct"] - args.global_tolerance
    accepted = holdout_improved and global_ok

    w_folded = best_w / scale[None, :]
    b_folded = best_b - w_folded @ mean
    fold_diff = float(np.abs(
        (z_user[hold_idx] @ best_w.T + best_b) - (x_user[hold_idx] @ w_folded.T + b_folded)
    ).max())
    report = {
        "accepted": accepted,
        "user_rows": len(labeled),
        "fit_rows": int(len(fit_idx)),
        "holdout_rows": int(len(hold_idx)),
        "fit_classes": int(len(set(y_user[fit_idx].tolist()))),
        "holdout_classes": int(len(set(y_user[hold_idx].tolist()))),
        "replay_rows": int(len(picks)),
        "replay_weight": args.replay_weight,
        "lr": args.lr,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "holdout": {"before": before_hold, "after": after_hold},
        "global_eval": {"before": before_global, "after": after_global},
        "gate": {
            "holdout_improved": holdout_improved,
            "global_within_tolerance": global_ok,
            "global_tolerance": args.global_tolerance,
        },
        "fold_max_abs_diff": fold_diff,
    }
    if accepted:
        payload = {
            "kind": "linear",
            "labels": list(LABELS),
            "num_classes": len(LABELS),
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "weight": w_folded.tolist(),
            "bias": b_folded.tolist(),
            "temperature": 1.0,
            "personalized": True,
            "base_head": str(args.head),
            "user_rows": len(labeled),
            "holdout_rows": int(len(hold_idx)),
            "replay_rows": int(len(picks)),
        }
        Path(args.head_out).write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        report["head"] = str(args.head_out)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"user {len(labeled)} (fit {len(fit_idx)} / holdout {len(hold_idx)}) replay {len(picks)}")
    print(f"holdout {before_hold['correct']}/{before_hold['count']} -> "
          f"{after_hold['correct']}/{after_hold['count']} | "
          f"global {before_global['correct']}/{before_global['count']} -> "
          f"{after_global['correct']}/{after_global['count']}")
    print(f"{'accepted' if accepted else 'rejected'}: "
          f"{'head -> ' + str(args.head_out) if accepted else 'no head written'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_subparsers(dest="mode", required=True)

    sheet = mode.add_parser("sheet")
    sheet.add_argument("--capture", type=Path, required=True)
    sheet.add_argument("--out", type=Path, required=True)

    label = mode.add_parser("label")
    label.add_argument("--sheet", type=Path, required=True)

    evaluate_parser = mode.add_parser("evaluate")
    evaluate_parser.add_argument("--sheet", type=Path, required=True)
    evaluate_parser.add_argument("--head", type=Path, required=True)
    evaluate_parser.add_argument("--extractor", type=Path, required=True)
    evaluate_parser.add_argument("--model-path", type=Path, required=True)
    evaluate_parser.add_argument("--vocab", type=Path, required=True)
    evaluate_parser.add_argument("--out", type=Path, required=True)

    personalize = mode.add_parser("personalize")
    personalize.add_argument("--sheet", type=Path, required=True)
    personalize.add_argument("--head", type=Path, required=True)
    personalize.add_argument("--extractor", type=Path, required=True)
    personalize.add_argument("--model-path", type=Path, required=True)
    personalize.add_argument("--vocab", type=Path, required=True)
    personalize.add_argument("--replay-features", type=Path, required=True)
    personalize.add_argument("--replay-labels", type=Path, required=True)
    personalize.add_argument("--global-eval-features", type=Path, required=True)
    personalize.add_argument("--global-eval-labels", type=Path, required=True)
    personalize.add_argument("--head-out", type=Path, required=True)
    personalize.add_argument("--out", type=Path, required=True)
    personalize.add_argument("--fit-frac", type=float, default=0.7)
    personalize.add_argument("--replay-frac", type=float, default=0.2)
    personalize.add_argument("--replay-weight", type=float, default=0.5)
    personalize.add_argument("--min-replay", type=int, default=32)
    personalize.add_argument("--min-rows", type=int, default=40)
    personalize.add_argument("--min-holdout", type=int, default=10)
    personalize.add_argument("--lr", type=float, default=1e-3)
    personalize.add_argument("--epochs", type=int, default=60)
    personalize.add_argument("--patience", type=int, default=8)
    personalize.add_argument("--global-tolerance", type=int, default=2)

    args = parser.parse_args()
    if args.mode == "sheet":
        cmd_sheet(args)
    elif args.mode == "label":
        cmd_label(args)
    elif args.mode == "personalize":
        cmd_personalize(args)
    else:
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
