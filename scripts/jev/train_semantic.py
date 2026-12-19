"""Train and calibrate additive JEV heads on a single frozen G1N forward pass.

uv run --with torch --with numpy --with pyarrow scripts/jev/train_semantic.py --version jev-zh-r1
The optional --include-brief switch reproduces the v10 spoken-input experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import re
import subprocess

import torch

import massive_requests
import zh_requests
import contrast_requests
import intent_pairs
import goal_examples
import dialogue_examples
import short_utterances
import window_examples
from audit_route_features import CACHE, DATA, digest, verify
from multidim_scenarios import DOMAINS, FAMILIES, dataset, normalized
from semantic_features import (CLIENT, FEATURE, HIDDEN_DIM, LABELS, MODEL_SHA, VOCAB_SHA,
                               boundaries, encode, extract, reserved, unique, write_once)
from train_route_heads import LABELS2, OUT, fit, load_features, load_rows
from train_multidim_heads import DATA as AUX, LABELS as BINARY, OUT as V1, validate


def task_label(r):
    """Separate an edit with a host-resolvable object from an unspecified edit."""
    family = r["rationale"]
    variant = int(r["group"].rsplit("-", 1)[1])
    if family in ("implicit", "explicit"):
        return "followup"
    if family == "contextual":
        # An instruction to process an inline article / attachment is local QA.
        return "followup" if variant in (0, 1) else "qa"
    if family in ("reference", "absent", "ambiguous"):
        return "clarify"
    if family in ("history", "new"):
        return "delegate"
    if family == "negative":
        return "tasks" if variant in (0, 3) else "qa"
    if family == "full" and variant == 1:
        return "delegate"
    if family in ("hard_negative", "full"):
        return "qa"
    raise ValueError(family)


def historical_fallback():
    """Reuse the pre-existing general templates without mixing them into zh heads."""
    for locale, column, separator in (("en", 3, " "), ("ja", 4, "の")):
        domains, subjects = DOMAINS[locale]
        for kind, families in FAMILIES.items():
            for family, spec in families.items():
                if family in ("full", "contextual"):
                    continue  # requires material annotations absent from this corpus
                for index, pattern in enumerate(spec[column].split("|")):
                    train = index < 3
                    for i, domain in enumerate(domains[:14] if train else domains[14:]):
                        topic = domain + separator + subjects[(i + index) % len(subjects)]
                        item = dict(text=pattern.replace("@", topic), locale=locale,
                                    group=f"general-{locale}-{kind}-{family}-{index}",
                                    rationale=family, split="train" if train else "calibration")
                        yield dict(item, action=task_label(item))


def sources(include_brief=False):
    hashes = verify(DATA, CACHE)
    items = load_rows(DATA / "route-train-v1.jsonl")
    matrix, _ = load_features(CACHE / "route-train-v1.features.jsonl", len(items))
    base = []
    for r in items:
        locale = r["locale"].split("-")[0] or ("zh" if re.search("[一-鿿]", r["text"]) else "en")
        action = {"vision": "qa", "tool": "search"}.get(r["old_label"], r["old_label"])
        base.append(dict(text=r["text"], action=action, locale=locale, group=r["group"]))
    yield "historical", base, matrix, hashes
    for kind in BINARY:
        items = dataset(kind, 42)
        validate(kind, items)
        path = AUX / f"{kind}.all.features.jsonl"
        if not path.exists():
            raise ValueError("Run train_multidim_heads.py first")
        report = json.loads((V1 / f"{kind}.manifest.json").read_text())
        if (report["features_sha256"] != digest(path) or report["model_sha256"] != MODEL_SHA
                or report["vocab_sha256"] != VOCAB_SHA
                or items != load_rows(AUX / f"{kind}.train.jsonl") + load_rows(AUX / f"{kind}.calibration.jsonl")):
            raise ValueError(f"Unexpected {kind} data")
        matrix, targets = load_features(path, len(items))
        if targets.tolist() != [BINARY[kind].index(r["label"]) for r in items]:
            raise ValueError("Auxiliary feature alignment")
        yield kind, [dict(r, action=task_label(r)) for r in items], matrix, {path.name: digest(path)}
    for name, records in (("v3-v4", boundaries()), ("massive", massive_requests.examples()),
                          ("fresh", zh_requests.examples()), ("window", window_examples.examples()),
                          ("contrast", contrast_requests.examples()),
                          ("pairs", intent_pairs.examples()), ("general", historical_fallback()),
                          ("goals", goal_examples.examples()), ("dialogue", dialogue_examples.examples()),
                          ("brief", short_utterances.examples())):
        if name == "brief" and not include_brief:
            continue
        items = unique(records, reserved())
        vectors, identity = extract([r["text"] for r in items])
        yield name, items, torch.tensor(vectors), identity


def corpus(include_brief=False):
    blocked = reserved()
    examples, vectors, sources_used = [], [], {}
    for name, items, x, identity in sources(include_brief):
        if x.shape != (len(items), HIDDEN_DIM) or not torch.isfinite(x).all():
            raise ValueError(name)
        sources_used[name] = identity
        for item, vector in zip(items, x, strict=True):
            key = normalized(item["text"])
            if not key or key in blocked:
                continue
            blocked.add(key)
            split = item.get("split", "train")
            # Keep the entire authored v4 set out of the general fallback fit.
            if name == "v3-v4" and item["group"].startswith("v4-"):
                split = "calibration"
            if name == "massive" and int(item["group"].split("-")[-1]) % 7 == 0:
                split = "calibration"
            examples.append(dict(item, source=name, split=split))
            vectors.append(vector)
    groups = {part: {(r["source"], r["group"]) for r in examples if r["split"] == part}
              for part in ("train", "calibration")}
    if groups["train"] & groups["calibration"]:
        raise ValueError("Training/calibration group overlap")
    return examples, torch.stack(vectors), sources_used


def target(name, r):
    label = r["action"]
    if name == "fallback-semantic":
        # The common prior uses the historical multilingual sources only.
        if r["source"] not in ("historical", "v3-v4", "massive", "general"):
            return None
    elif r["locale"] != "zh":
        return None
    if name != "completeness" and r.get("rationale") == "full":
        # This family contains unannotated short prose requests with no
        # workbench/chat distinction. It is only a completeness annotation.
        return None
    if name == "workbench":
        return label if label in LABELS2 else None
    if name == "lookup":
        return "search" if label == "search" else "local"
    if name == "continuation":
        return "followup" if label == "followup" else "new"
    if name == "completeness":
        return "missing" if label == "clarify" else "complete"
    return label


def calibrate(head, x, y, groups):
    w, b = torch.tensor(head["weight"]), torch.tensor(head["bias"])
    logits = x @ w.T + b
    temperatures = torch.arange(10, 201) / 40
    counts = Counter(groups)
    # Weight templates equally. A hundred noun substitutions are one form.
    weights = torch.tensor([1.0 / counts[group] for group in groups])
    losses = [float((torch.nn.functional.cross_entropy(logits / t, y, reduction="none") *
                     weights).sum() / weights.sum()) for t in temperatures]
    t = temperatures[losses.index(min(losses))]
    head.update(weight=(w / t).tolist(), bias=(b / t).tolist())
    probs = torch.softmax(x @ torch.tensor(head["weight"]).T + torch.tensor(head["bias"]), dim=1)
    torch.testing.assert_close(probs, torch.softmax(logits / t, dim=1), atol=1e-4, rtol=0)
    pred = probs.argmax(1)
    return dict(temperature=t.item(), nll=min(losses), correct=int((pred == y).sum()), n=len(y),
                by_label={label: [int(((pred == y) & (y == i)).sum()), int((y == i).sum())]
                          for i, label in enumerate(head["labels"])})


def train(name, labels, samples, x):
    targets = [target(name, r) for r in samples]
    def split(part):
        ids = [i for i, r in enumerate(samples) if r["split"] == part and targets[i] is not None]
        y = torch.tensor([labels.index(targets[i]) for i in ids])
        return x[ids], y, sha256(encode(samples[i] for i in ids)).hexdigest()
    xt, yt, train_sha = split("train")
    xc, yc, cal_sha = split("calibration")
    present = sorted(set(yt.tolist()))
    if len(present) != len(labels) and not (name == "fallback-semantic" and present == list(range(9))):
        raise ValueError("Unrepresented class")
    head = fit(xt, yt, [labels[i] for i in present])
    if name == "fallback-semantic" and len(present) < len(labels):
        # The old multilingual corpus predates cancellation. Do not invent a
        # positive class or train foreign environments with Chinese additions.
        head["labels"].append("cancel")
        head["weight"].append([0.0] * len(head["mean"]))
        head["bias"].append(-100.0)
    groups = [r["group"] for i, r in enumerate(samples)
              if r["split"] == "calibration" and targets[i] is not None]
    report = calibrate(head, xc, yc, groups)
    report.update(train_sha256=train_sha, calibration_sha256=cal_sha, counts=Counter(labels[i] for i in yt))
    return head, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--include-brief", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", args.version):
        parser.error("Invalid release name")
    dest = OUT / args.version
    torch.set_num_threads(2)
    samples, x, inputs = corpus(args.include_brief)
    dest.mkdir(parents=True, exist_ok=True)
    write_once(dest / "samples.jsonl", encode(samples))
    report = dict(model_version=args.version, feature_version=FEATURE, model_sha256=MODEL_SHA,
                  vocab_sha256=VOCAB_SHA, seed=42, enabled=False, locale="zh", inputs=inputs,
                  files={}, calibration={}, data_sha256=digest(dest / "samples.jsonl"),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CLIENT, text=True).strip(),
                  torch_version=torch.__version__, include_brief=args.include_brief)
    for name, labels in {"semantic": LABELS, **BINARY, "workbench": LABELS2, "lookup": ["local", "search"],
                         "fallback-semantic": LABELS}.items():
        head, stats = train(name, labels, samples, x)
        path = dest / f"island-{name}-head.json"
        write_once(path, json.dumps(head, allow_nan=False, separators=(",", ":")).encode())
        report["files"][path.name] = digest(path)
        report["calibration"][name] = stats
        print(name, stats, flush=True)
    write_once(dest / "manifest.json", json.dumps(report, indent=2, allow_nan=False).encode())
    print(dest)


if __name__ == "__main__":
    main()
