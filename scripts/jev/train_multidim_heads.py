"""Prepare, extract and fit the optional JEV continuation/completeness heads.

The heads use the same G1N mean-hidden features as the production route heads.
No model predictions are used as labels.  ``--prepare`` creates the fixed
train/calibration manifests, ``--extract`` calls the release feature extractor,
and ``--fit`` writes the folded linear JSON files.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from hashlib import file_digest
from pathlib import Path

import torch

from multidim_scenarios import dataset, normalized
from train_route_heads import fit, load_rows

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "scripts" / "jev" / "data" / "multidim" / "zh"
OUT = ROOT / ".ai00-x-dev" / "models" / "jev" / "candidates" / "multidim-g1n-zh-v1"
PROMPT = "System: Classify the user's request for the desktop assistant. Use any supplied context.\n\nUser: {\"text\":%s}\n\nAssistant: {\"label\": \""
LABELS = {"continuation": ["new", "followup"], "completeness": ["complete", "missing"]}

MODEL = ROOT / ".ai00-x-dev/models/rwkv/rwkv-3B-int8.st"
VOCAB = MODEL.with_name("vocab.json")
EXTRACTOR = ROOT.parent / "rwkv-rsv/target/release/examples/extract_router_features.exe"
G1N = "576bde4ebe053a7a2a2e8979bf1295a4f477c73210c115f4a3da3e341ccfc785"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate(kind: str, rows: list[dict]) -> None:
    if len(rows) != 1440 or len({normalized(r["text"]) for r in rows}) != 1440:
        raise ValueError(f"{kind}: missing or duplicate normalized examples")
    if {r["group"] for r in rows[:1200]} & {r["group"] for r in rows[1200:]}:
        raise ValueError(f"{kind}: train and calibration templates overlap")
    for part in (rows[:1200], rows[1200:]):
        expected = dict(zh=len(part))
        if Counter(r["locale"] for r in part) != expected:
            raise ValueError(f"{kind}: invalid language distribution")
    texts = {normalized(r["text"]) for r in rows}
    for gold in (ROOT / "scripts/jev/benchmarks").glob("*.jsonl"):
        if any(normalized(r["turns"][-1]["content"]) in texts for r in load_rows(gold)):
            raise ValueError(f"{kind}: overlap with {gold.name}")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")


def prepare(kind: str, rows: list[dict]) -> None:
    write_jsonl(DATA / f"{kind}.train.jsonl", rows[:1200])
    write_jsonl(DATA / f"{kind}.calibration.jsonl", rows[1200:])
    prompts = [{"text": PROMPT % json.dumps(r["text"], ensure_ascii=False),
                "tier": LABELS[kind].index(r["label"])} for r in rows]
    write_jsonl(DATA / f"{kind}.all.prompts.jsonl", prompts)


def extract(kind: str) -> None:
    src = DATA / f"{kind}.all.prompts.jsonl"
    dest = DATA / f"{kind}.all.features.jsonl"
    env = os.environ.copy()
    env.update(DATA=str(src), OUT=str(dest), MODEL_PATH=str(MODEL), VOCAB_JSON=str(VOCAB), MAX_TOKENS="512", BATCH="16")
    subprocess.run([str(EXTRACTOR)], cwd=str(ROOT), env=env, check=True)


def load_features(kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [json.loads(line) for line in (DATA / f"{kind}.all.features.jsonl").read_text(encoding="utf8").splitlines()]
    rows.sort(key=lambda row: row["idx"])
    if [row["idx"] for row in rows] != list(range(1440)):
        raise ValueError(f"{kind}: feature rows are not contiguous")
    x = torch.tensor([row["hidden"] for row in rows], dtype=torch.float32)
    y = torch.tensor([row["tier"] for row in rows], dtype=torch.long)
    if x.shape != (1440, 2560) or not torch.isfinite(x).all():
        raise ValueError(f"{kind}: invalid feature shape")
    return x, y


def calibrate(kind, x, y, examples, seed):
    torch.manual_seed(seed)
    split = len(examples) - 240
    if split < 1200 or len(x) != len(y) or len(y) != len(examples) or not torch.isfinite(x).all():
        raise ValueError("invalid train/calibration split")
    head = fit(x[:split], y[:split], LABELS[kind], seed)
    w, b = torch.tensor(head["weight"]), torch.tensor(head["bias"])
    logits = x[split:] @ w.T + b
    target = y[split:]
    # Temperature scaling, fitted on held-out families only.
    temperatures = torch.linspace(0.25, 5, 191)
    losses = [torch.nn.functional.cross_entropy(logits / t, target).item() for t in temperatures]
    temperature = temperatures[losses.index(min(losses))].item()
    head.update(weight=(w / temperature).tolist(), bias=(b / temperature).tolist())
    export_logits = x[split:] @ torch.tensor(head["weight"]).T + torch.tensor(head["bias"])
    probs = torch.softmax(export_logits, dim=1)
    torch.testing.assert_close(probs, torch.softmax(logits / temperature, dim=1), atol=1e-4, rtol=0)
    correct = probs.argmax(1) == target
    by_language = {}
    for locale in ("zh",):
        mask = torch.tensor([r["locale"] == locale for r in examples[split:]])
        by_language[locale] = dict(correct=int(correct[mask].sum()), total=int(mask.sum()))
    sweep = []
    for step in range(50, 100, 5):
        positive = probs[:, 1] >= step / 100
        tp = int((positive & (target == 1)).sum())
        sweep.append(dict(threshold=step/100, correct=int((positive == target).sum()),
                          precision=tp/max(1, int(positive.sum())), recall=tp/int(target.sum())))
    eligible = [r for r in sweep if r["recall"] >= 0.90 and (
        r["precision"] >= 0.95 if kind == "continuation" else
        int(((probs[:, 1] >= r["threshold"]) & (target == 0)).sum()) <= int((target == 0).sum()) * 0.05)]
    recommended = max(eligible, key=lambda r: (r["correct"], r["threshold"]), default=None)
    report = dict(temperature=temperature, calibration_correct=int(correct.sum()), calibration_total=len(target),
                  labels=LABELS[kind], per_locale=by_language, sweep=sweep, recommended=recommended)
    return head, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--head", choices=LABELS)
    args = parser.parse_args()
    if not (args.prepare or args.extract or args.fit):
        args.prepare = args.extract = args.fit = True
    torch.set_num_threads(2)
    if (args.extract or args.fit) and digest(MODEL) != G1N:
        raise ValueError("Expected the M0 G1N 3B INT8 backbone")
    for kind in ([args.head] if args.head else LABELS):
        rows = dataset(kind, args.seed)
        validate(kind, rows)
        if args.prepare:
            prepare(kind, rows)
        print(kind, "train 1200 calibration 240")
        if not (args.extract or args.fit):
            continue
        saved = load_rows(DATA / f"{kind}.train.jsonl") + load_rows(DATA / f"{kind}.calibration.jsonl")
        prompts = DATA / f"{kind}.all.prompts.jsonl"
        if saved != rows or load_rows(prompts) != [
            dict(text=PROMPT % json.dumps(r["text"], ensure_ascii=False), tier=LABELS[kind].index(r["label"]))
            for r in rows
        ]:
            raise ValueError("Dataset or prompt drift. Regenerate in a fresh directory")
        cache = DATA / f"{kind}.cache.json"
        config = dict(seed=args.seed, prompt_sha256=digest(prompts), model_sha256=G1N,
                      vocab_sha256=digest(VOCAB), extractor_sha256=digest(EXTRACTOR))
        features = DATA / f"{kind}.all.features.jsonl"
        if features.exists() and (not cache.exists() or json.loads(cache.read_text()) != config):
            raise ValueError(f"Unverified features: move {features} aside before extracting")
        if args.extract:
            cache.write_text(json.dumps(config), encoding="utf8")
            extract(kind)
        if args.fit:
            x, y = load_features(kind)
            if y.tolist() != [LABELS[kind].index(row["label"]) for row in rows]:
                raise ValueError("Unexpected tier order")
            head, report = calibrate(kind, x, y, rows, args.seed)
            OUT.mkdir(parents=True, exist_ok=True)
            dest = OUT / f"island-{kind}-head.json"
            dest.write_text(json.dumps(head, separators=(",", ":"), allow_nan=False), encoding="utf8")
            report.update(config, file=dest.name, sha256=digest(dest), features_sha256=digest(features),
                          train_sha256=digest(DATA / f"{kind}.train.jsonl"),
                          calibration_sha256=digest(DATA / f"{kind}.calibration.jsonl"))
            (OUT / f"{kind}.manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
            print(kind, report["per_locale"], report["recommended"])


if __name__ == "__main__":
    main()
