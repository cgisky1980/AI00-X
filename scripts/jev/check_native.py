"""Compare desktop JEV inference with the exact offline weights and dispatch code.

Build with cargo build --release -p ai00-x-desktop --example chat_jev_replay.
Run uv run scripts/jev/check_native.py [--heads DIR] from client/.
The preview is enabled only in the replay process, with its own candidate path.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import time

from audit_route_features import MODEL, VOCAB, digest
from evaluate_dispatch import (BENCH, CLIENT, ENGLISH_LEGACY, FROZEN, HERE, M0,
                               check, lines, load_candidates, read, replay, summarize)
from semantic_features import FEATURE, HIDDEN_DIM, MODEL_SHA, VOCAB_SHA, encode, write_once

EXE = CLIENT / "target/release/examples" / ("chat_jev_replay.exe" if os.name == "nt" else "chat_jev_replay")
LIMIT = 1e-4


def runtime_sources():
    """Detect a stale run if a dispatcher or one of the native scorers changed."""
    store = CLIENT / "src/web-ui/src/tools/island/store"
    desktop = CLIENT / "src/apps/desktop"
    paths = [store / "islandDispatchRules.ts", store / "islandDispatch.ts",
             desktop / "src/jev/mod.rs", desktop / "src/jev/release.rs",
             desktop / "src/rwkv_llm.rs", desktop / "examples/chat_jev_replay.rs",
             HERE / "replay_dispatch.mjs", HERE / "evaluate_dispatch.py", Path(__file__).resolve()]
    return {p.relative_to(CLIENT).as_posix(): digest(p) for p in paths}


def corpus(name):
    path = BENCH / f"{name}.jsonl"
    check(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == FROZEN[name],
          "frozen data drift")
    rows = lines(path)
    for row in rows:
        row["effective_locale"] = (
            "en" if name == "legacy" and row["id"] in ENGLISH_LEGACY else row["locale"]
        )
    return rows


def drift(reference, actual):
    for key in ("label", "head", "sub_label"):
        check(reference.get(key) == actual.get(key), f"{key} changed")
    max_error = 0.0
    for key in ("probabilities", "legacy_probabilities", "sub_probabilities"):
        expected = reference.get(key, {})
        observed = actual.get(key, {})
        check(expected.keys() == observed.keys(), f"{key} labels changed")
        for label, p in observed.items():
            check(math.isfinite(p) and 0 <= p <= 1, "invalid probability")
            max_error = max(max_error, abs(expected[label] - p))
    for key in ("semantic", "continuation", "completeness", "lookup"):
        check((key in reference) == (key in actual), f"{key} coverage changed")
        if key in reference:
            observed = actual[key]
            check(observed["confidence"] == observed["probabilities"][observed["label"]],
                  f"{key} invalid confidence")
            max_error = max(max_error, drift(reference[key], observed))
    return max_error


def run(args):
    check(digest(MODEL) == MODEL_SHA and digest(VOCAB) == VOCAB_SHA, "incompatible G1N model or vocab")
    sources = runtime_sources()
    root = M0 / "runs" / f"native-{time.time_ns()}"
    root.mkdir(parents=True)
    print(root, flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AI00_X_JEV_", "AI00_X_ISLAND_"))}
    env.update(MODEL_PATH=str(MODEL), VOCAB_JSON=str(VOCAB))
    for item in read(M0 / "manifest.json")["files"]:
        if "/jev/island-" in item["path"]:
            path = CLIENT / item["path"]
            check(digest(path) == item["sha256"].lower(), f"baseline drift: {path}")
            key = path.stem.upper().replace("-", "_")
            env[f"AI00_X_{key}"] = str(path)
    exe_sha = digest(args.exe)
    if args.heads:
        check("semantic" in load_candidates(args.heads), "a versioned semantic candidate is required")
        manifest = args.heads.resolve() / "manifest.json"
        (root / "candidate.json").write_bytes(manifest.read_bytes())
        env["AI00_X_JEV_MANIFEST"] = str(manifest)
        env["AI00_X_JEV_MULTIDIM"] = "1"
    else:
        env["AI00_X_JEV_MULTIDIM"] = "0"
    src, out, hidden = root / "inputs.jsonl", root / "native.jsonl", root / "hidden.jsonl"
    src.write_bytes(encode(input_rows({name: corpus(name) for name in ("legacy", "jev")})))
    subprocess.run([args.exe, src, out, hidden], env=env, cwd=CLIENT, check=True)
    check(sources == runtime_sources() and exe_sha == digest(args.exe), "native runtime drift")
    report = compare(root, args.heads, args.exe)
    failed = report["failed"]
    print(f"native parity {report['count'] - len(failed)}/{report['count']}; JEV P95 {report['jev_p95_ms']} ms")
    print(json.dumps(report["accuracy"], indent=2))
    check(not failed, f"native parity failed: see {root / 'comparison.jsonl'}")


def input_rows(suites):
    return [dict(id=r["id"], text=r["turns"][-1]["content"], locale=r["effective_locale"])
            for rows in suites.values() for r in rows]


def compare(root, heads, exe=EXE, *, verify=False):
    """Recompute each score from recorded native predictions and the original frozen inputs."""
    sources = runtime_sources()
    overrides = load_candidates(heads)
    manifest = heads / "manifest.json" if heads else None
    if heads:
        check("semantic" in overrides, "a versioned semantic candidate is required")
        check((root / "candidate.json").read_bytes() == manifest.read_bytes(), "native candidate drift")
    version = read(manifest)["model_version"] if manifest else None
    suites = {name: corpus(name) for name in ("legacy", "jev")}
    inputs = input_rows(suites)
    src, out, hidden = root / "inputs.jsonl", root / "native.jsonl", root / "hidden.jsonl"
    check(src.read_bytes() == encode(inputs), "stale native inputs")
    if verify:
        check(all((root / f"{name}.jsonl").is_file() for name in (*suites, "comparison"))
              and (root / "summary.json").is_file(), "missing native evidence")
    native, vectors = lines(out), lines(hidden)
    check([r["input"] for r in native] == inputs, "missing or reordered native outputs")
    check(len(vectors) == len(inputs) and all(len(v) == HIDDEN_DIM and all(map(math.isfinite, v)) for v in vectors),
          "missing, truncated or invalid native features")
    results, offset, accuracy = [], 0, {}
    for name, rows in suites.items():
        # Kernel shape can change G1N INT8 residuals. Test the Rust scorer on
        # the exact hidden it saw, and report historical cache drift separately.
        _, reference = replay(name, False, None, overrides,
                              native_features=vectors[offset:offset + len(rows)])
        _, cached = replay(name, False, None, overrides)
        for row, actual in zip(rows, native[offset:offset + len(rows)], strict=True):
            row["guess"] = actual["guess"]
        offset += len(rows)
        proc = subprocess.run(["node", HERE / "replay_dispatch.mjs", "current", "default"], cwd=CLIENT,
                              input=json.dumps(rows).encode(), stdout=subprocess.PIPE, check=True)
        scored = []
        for row, expected, result, old in zip(rows, reference, json.loads(proc.stdout), cached, strict=True):
            check(row["id"] == result["id"] == expected["id"], "reordered decisions")
            guess = row["guess"]
            errors = []
            error = None
            try:
                loaded = "semantic" in expected["guess"]
                check(guess.get("model_version") == (version if loaded else None), "model version drift")
                check(guess.get("feature_version") == (FEATURE if loaded else None), "feature version drift")
                error = drift(expected["guess"], guess)
                check(error <= LIMIT, f"max probability difference {error:.7g} > {LIMIT}")
            except ValueError as exc:
                errors.append(str(exc))
            if not all(result.get(k) == expected.get(k) for k in ("action", "target")):
                errors.append("final decision changed")
            gold = row["expected"]
            correct = all(result.get(k) == gold.get(k) for k in ("action", "target"))
            scored.append(dict(expected, **result, correct=correct, guess=guess))
            results.append(dict(id=row["id"], suite=name, errors=errors, latency_ms=guess["latency_ms"],
                                actual=result, reference=expected["action"], max_probability_error=error,
                                cached_action=old["action"], cached_target=old.get("target"),
                                cached_primary=old["primary"], primary=expected["primary"],
                                cached_decision_changed=any(result.get(k) != old.get(k) for k in ("action", "target")),
                                correct=correct))
        write_once(root / f"{name}.jsonl", encode(scored))
        accuracy[name] = dict(**summarize(scored), zh=summarize([r for r in scored if r["locale"] == "zh"]))
    write_once(root / "comparison.jsonl", encode(results))
    elapsed = sorted(r["latency_ms"] for r in results)
    failed = [r["id"] for r in results if r["errors"]]
    check(sources == runtime_sources(), "runtime or dispatcher changed during native replay")
    report = dict(exe_sha256=digest(exe), sources=sources, model_sha256=MODEL_SHA, vocab_sha256=VOCAB_SHA,
                  scores_sha256={k: digest(root / f"{k}.jsonl") for k in (*suites, "comparison")},
                  manifest_sha256=digest(manifest) if manifest else None, inputs_sha256=digest(src),
                  results_sha256=digest(out), hidden_sha256=digest(hidden), count=len(results), failed=failed,
                  accuracy=accuracy, cached_decisions_changed=sum(r["cached_decision_changed"] for r in results),
                  cached_primary_changed=sum(r["primary"] != r["cached_primary"] for r in results),
                  max_probability_error=max(r["max_probability_error"] or 0 for r in results),
                  jev_p95_ms=elapsed[math.ceil(.95 * len(elapsed)) - 1])
    write_once(root / "summary.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=Path)
    parser.add_argument("--exe", type=Path, default=EXE)
    run(parser.parse_args())
