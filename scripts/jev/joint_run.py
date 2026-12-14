"""Record joint scenarios, keeping reference answers out of the desktop process.

From client: uv run scripts/jev/joint_run.py --heads DIR --candidate DIR
The candidate directory must contain a compatible chat.safetensors. No install.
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
from evaluate_dispatch import BENCH, CLIENT, HERE, M0, MODELS, check, lines, load_candidates, read
from semantic_features import MODEL_SHA, VOCAB_SHA, encode, write_once

JOINT_SHA = "7355470c25735549b5d3996152cfd474118a20dc0dc061cb491d7634758b47aa"
S0 = "8c80d725977d24f028c41681ff4e226b9b6c022194af6ab00ee544a492cd46c7"
PROTOCOL = "2e2bdccc565184731d1ae168d92e00e699d8e41280c2234b0a809bbe2ec345a1"
PROMPT = "5f065dfc0f2cfc6922bb34bce50d36f2f743f85db84149e885ac0d791e0f2c9f"
SAMPLING = dict(temperature=.5, top_p=.6, top_k=50, frequency_penalty=.5, presence_penalty=1, penalty_decay=.99)
POOL = CLIENT / "target/release/examples" / ("joint_pool.exe" if os.name == "nt" else "joint_pool")
ARMS = ("old-S0", "new-S0", "old-candidate", "new-candidate")


def cases():
    path = BENCH / "joint.jsonl"
    check(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == JOINT_SHA, "joint data drift")
    rows = lines(path)
    check(len(rows) == len({r["id"] for r in rows}) == 80, "missing joint cases")
    return rows


def plan(smoke=False):
    rows = cases()
    order = [(i, 42, "warmup") for i in range(0, 80, 4)]
    order += [(i, seed, "gate") for seed in (42, 117) for i in range(80)]
    order += [(i, 117, "timing") for i in range(1, 80, 2)]
    if smoke:
        order = [(i, seed, "smoke") for seed in (42, 117) for i in range(0, 80, 10)]
    return [dict(id=rows[i]["id"], turns=rows[i]["turns"], context=rows[i]["context"],
                 locale=rows[i]["locale"], seed=seed, phase=phase) for i, seed, phase in order]


def state_info(folder):
    path = folder / "chat.safetensors"
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        check(0 < size < 1_000_000, "unexpected state header")
        meta = json.loads(f.read(size))["__metadata__"]
    check(meta["mode"] == "chat" and meta["base_model_sha256"].lower() == MODEL_SHA
          and meta["vocab_sha256"].lower() == VOCAB_SHA and meta["protocol_sha256"] == PROTOCOL
          and meta["prompt_sha256"] == PROMPT,
          "wrong state mode, backbone or protocol")
    return dict(sha256=digest(path), protocol=PROTOCOL, prompt_sha256=meta["prompt_sha256"])


def source_hashes():
    items = [HERE / "record_joint.mjs", HERE / "joint_host.mjs", HERE / "joint_run.py", HERE / "joint_score.py",
             CLIENT / "src/crates/ai-adapters/src/providers/rwkv/request.rs",
             CLIENT / "src/apps/desktop/examples/joint_pool.rs", CLIENT / "src/apps/desktop/src/rwkv_llm.rs",
             CLIENT / "src/apps/desktop/src/jev/mod.rs", CLIENT / "src/apps/desktop/src/jev/release.rs"]
    return {p.relative_to(CLIENT).as_posix(): digest(p) for p in items}


def identity(heads, candidate):
    check({"semantic", "lookup"} <= set(load_candidates(heads)), "missing semantic package")
    check(digest(MODEL) == MODEL_SHA and digest(VOCAB) == VOCAB_SHA, "incompatible G1N")
    baseline = read(M0 / "manifest.json")
    check(baseline["current_chat_state_params"] == SAMPLING, "sampling drift")
    for entry in baseline["files"]:
        if "/jev/" in entry["path"]:
            check(digest(CLIENT / entry["path"]) == entry["sha256"].lower(), "legacy head drift")
    states = dict(S0=state_info(MODEL.parent / "states"), candidate=state_info(candidate))
    check(states["S0"]["sha256"] == S0 and states["candidate"]["sha256"] != S0, "state arm mismatch")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CLIENT, text=True).strip()
    return dict(benchmark_sha256=JOINT_SHA, states=states, sampling=SAMPLING, pool_sha256=digest(POOL), revision=revision,
                manifest_sha256=digest(heads / "manifest.json"), version=read(heads / "manifest.json")["model_version"],
                model_sha256=MODEL_SHA, vocab_sha256=VOCAB_SHA, sources=source_hashes())


def latency(rows):
    values = sorted(r["elapsed_ms"] for r in rows if r["phase"] in ("gate", "timing"))
    check(len(values) == 200 and all(math.isfinite(v) and v > 0 for v in values), "incomplete timing")
    return {f"p{p}_ms": round(values[math.ceil(p * len(values) / 100) - 1], 3) for p in (50, 95, 99)}


def record(heads, candidate, smoke=False, existing=None):
    info = identity(heads, candidate)
    folder = existing or M0 / "runs" / (("smoke-" if smoke else "joint-") + str(time.time_ns()))
    print(folder, flush=True)
    folder.mkdir(parents=True, exist_ok=bool(existing))
    if existing:
        # Other agents may have pushed unrelated work. Keep all four arms on
        # the original, fully qualified UI revision, including resumed runs.
        revision = read(folder / "run.json")["revision"]
        check(isinstance(revision, str) and len(revision) == 40
              and all(c in "0123456789abcdef" for c in revision), "bad revision")
        subprocess.run(["git", "cat-file", "-e", revision + "^{commit}"], cwd=CLIENT, check=True)
        info["revision"] = revision
    write_once(folder / "run.json", (json.dumps(info, indent=2) + "\n").encode())
    write_once(folder / "inputs.jsonl", encode(plan(smoke)))
    for arm in (("new-S0", "old-S0") if smoke else ARMS):
        if existing and (folder / f"{arm}.runner.json").exists():
            check(read(folder / f"{arm}.runner.json")["raw_sha256"] == digest(folder / f"{arm}.raw.jsonl"),
                  "previous rows changed")
            continue
        raw = folder / f"{arm}.raw.jsonl"
        if existing and raw.exists():
            # Never splice a partial timing sample into the next process.
            raw.rename(folder / f"{arm}.interrupted-{time.time_ns()}.jsonl")
        route, state = arm.split("-")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("AI00_X_JEV_", "AI00_X_ISLAND_", "AI00_X_RWKV_", "AI00X_RWKV_"))}
        env.update(TZ="Asia/Shanghai", MODEL_PATH=str(MODEL), VOCAB_JSON=str(VOCAB), AI00X_MODELS_DIR=str(MODELS.parent),
                   JOINT_UI_REVISION=info["revision"],
                   AI00_X_RWKV_STATES_DIR=str(candidate if state == "candidate" else MODEL.parent / "states"),
                   AI00_X_JEV_MULTIDIM="1" if route == "new" else "0", JOINT_STATE_SHA=info["states"][state]["sha256"],
                   JOINT_EXPECTED_JEV=info["version"] if route == "new" else "")
        if route == "new":
            env["AI00_X_JEV_MANIFEST"] = str(heads / "manifest.json")
        check(digest(POOL) == info["pool_sha256"] and source_hashes() == info["sources"], "native code drift")
        subprocess.run(["node", HERE / "record_joint.mjs", arm, folder, POOL], env=env, check=True, cwd=CLIENT)
        check(digest(POOL) == info["pool_sha256"] and source_hashes() == info["sources"], "native code drift")
        if not smoke:
            print(arm, latency(lines(folder / f"{arm}.raw.jsonl")), flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    record(args.heads.resolve(), args.candidate.resolve(), args.smoke, args.resume)
