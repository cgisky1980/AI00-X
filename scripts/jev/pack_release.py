"""Build or install a JEV release with the M0 heads available for rollback.

Run from client/. Never copy a candidate over a legacy head. A package carries
only weights, metadata and evidence digests, excluding prompts and hidden data.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from audit_route_features import digest
from check_native import LIMIT, compare
from evaluate_dispatch import CLIENT, M0, REFERENCE, check, gates, lines, load_candidates, read, replay
from joint_run import PROTOCOL, S0, SAMPLING
from joint_score import summarize as score_joint
from semantic_features import FEATURE, HIDDEN_DIM, MODEL_SHA, VOCAB_SHA, write_once
from jev_backbone import MODEL_NAME

BASE = {
    "island-route-head.json": "d759508ff766f49fcb6ddad6f99d6d87b8f573277db86da8a173ee627e192330",
    "island-workbench-head.json": "4d72f83f983dcf59c5cb8d17142dba8ab5451a5633808519bc82ad9585c66b9f",
    "island-intent-head.json": "e684aa9e2838b4f9f0179d92fb44307ddcf931b4c13d34ad700a3466a0beff61",
}
INFERENCE = {"kernel": "batch_mean_hidden", "batch": 1, "min_pad": 128, "max_tokens": 512}


def validate_candidate(folder):
    manifest = read(folder / "manifest.json")
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", manifest["model_version"]),
          "invalid model version")
    heads = load_candidates(folder)
    check(set(heads) == {"semantic", "lookup", "fallback-semantic", "workbench", "continuation", "completeness"},
          "unexpected semantic release heads")
    for kind, head in heads.items():
        n = len(head["labels"])
        vectors = [head["mean"], head["scale"], *head["weight"]]
        check(head["kind"] == "linear" and len(head["weight"]) == len(head["bias"]) == n
              and all(len(row) == HIDDEN_DIM for row in vectors)
              and all(math.isfinite(x) for row in [*vectors, head["bias"]] for x in row)
              and all(v > 0 for v in head["scale"]), f"incompatible {kind} shape or scale")
    return manifest


def require_pass(reports, baseline):
    check(reports["legacy"]["total"] == 330 and reports["legacy"]["zh"]["total"] == 317
          and reports["jev"]["total"] == 600 and reports["jev"]["zh"]["total"] == 500,
          "incomplete evaluation")
    for name in ("primary", "correct"):
        check(reports["legacy"][name] >= max(REFERENCE[name], baseline[name])
              and reports["legacy"]["zh"][name] >= max(REFERENCE["zh"][name], baseline["zh"][name]),
              "legacy regression")
    check(gates(reports["jev"]) and gates(reports["jev"]["zh"]), "acceptance gates failed")


def evidence(candidate, acceptance, native):
    fingerprint = digest(candidate / "manifest.json")
    for root in (acceptance, native):
        check(digest(root / "candidate.json") == fingerprint, f"wrong candidate: {root}")
    reports = read(acceptance / "summary.json")
    baseline, _ = replay("legacy", True, None)
    require_pass(reports, baseline)
    parity = compare(native, candidate, verify=True)
    check(parity["count"] == 930 and not parity["failed"] and parity["manifest_sha256"] == fingerprint
          and parity["max_probability_error"] <= LIMIT, "native parity failed or stale")
    require_pass(parity["accuracy"], baseline)
    overrides = load_candidates(candidate)
    for name in ("legacy", "jev"):
        current, rows = replay(name, False, None, overrides)
        check(current == reports[name] and rows == lines(acceptance / f"{name}.jsonl"),
              f"stale offline report: {name}")
    return dict(candidate_sha256=fingerprint, acceptance_sha256=digest(acceptance / "summary.json"),
                native_sha256=digest(native / "summary.json"), native_exe_sha256=parity["exe_sha256"])


def pack(args):
    package = validate_candidate(args.heads)
    verified = evidence(args.heads, args.acceptance, args.native)
    joint = score_joint(args.joint, production_only=True)
    check(joint["manifest_sha256"] == verified["candidate_sha256"], "joint candidate mismatch")
    # Only ship a UI built from the same committed modules as the recorded send() handler.
    source = read(args.joint / "new-S0.runner.json")["sources"]
    check(source == read(args.joint / "new-candidate.runner.json")["sources"], "host mismatch")
    for path, expected in source.items():
        actual = subprocess.check_output(["git", "show", "HEAD:" + path], cwd=CLIENT)
        check(sha256(actual).hexdigest() == expected, "host changed since joint test: " + path)
    verified["joint_sha256"] = digest(args.joint / "joint.json")
    package["chat"] = dict(state="S0", sha256=S0, protocol_sha256=PROTOCOL, sampling=SAMPLING,
                           path="rwkv/states/chat.safetensors")
    package.update(enabled=True, rollback="m0-a09d3298", baseline_files=BASE, evidence=verified,
                   inference=INFERENCE)
    baseline = M0.parents[1] / "models/jev"
    entries = {"manifest.json": (json.dumps(package, indent=2) + "\n").encode()}
    for directory, prefix, hashes in [(baseline, "baseline/", BASE), (args.heads, "", package["files"])]:
        for name, expected in hashes.items():
            data = (directory / name).read_bytes()
            check(sha256(data).hexdigest() == expected, f"drift: {name}")
            entries[prefix + name] = data
    with zipfile.ZipFile(args.output, "x") as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    print(args.output, digest(args.output))


def activate(root, payload):
    target = root / "manifest.json"
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        f.write(payload)
    try:
        os.replace(f.name, target)
    finally:
        Path(f.name).unlink(missing_ok=True)


def install(args):
    root = args.models.resolve()
    check(digest(args.package) == args.sha256, "package SHA-256 mismatch")
    check(digest(root / "rwkv" / MODEL_NAME) == MODEL_SHA
          and digest(root / "rwkv/vocab.json") == VOCAB_SHA, "wrong G1N backbone or vocabulary")
    jev = root / "jev"
    jev.mkdir(exist_ok=True)
    with zipfile.ZipFile(args.package) as archive, tempfile.TemporaryDirectory(dir=jev) as temp:
        folder = Path(temp)
        entries = archive.infolist()
        check(len({e.filename for e in entries}) == len(entries) <= 12, "duplicate or excess files")
        for entry in entries:
            name = entry.filename
            check((name == "manifest.json" or name in {"baseline/" + k for k in BASE} or
                   re.fullmatch(r"island-[a-z-]+-head\.json", name)) and entry.file_size <= 4_000_000,
                  f"invalid package entry: {name}")
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(archive.read(entry))
        package = validate_candidate(folder)
        evidence_keys = {"candidate_sha256", "acceptance_sha256", "native_sha256", "native_exe_sha256", "joint_sha256"}
        check(package.get("chat") == dict(state="S0", sha256=S0, protocol_sha256=PROTOCOL,
                                           sampling=SAMPLING, path="rwkv/states/chat.safetensors"),
              "unexpected companion chat state")
        check(digest(root / "rwkv/states/chat.safetensors") == S0, "unexpected S0 state at deployment")
        check(package["enabled"] is True and package["baseline_files"] == BASE
              and package["inference"] == INFERENCE and package["rollback"] == "m0-a09d3298"
              and set(package["evidence"]) == evidence_keys
              and all(re.fullmatch(r"[a-f0-9]{64}", v) for v in package["evidence"].values()),
              "invalid release evidence, kernel or rollback")
        check(set(archive.namelist()) == {"manifest.json", *package["files"], *("baseline/" + k for k in BASE)},
              "unexpected package contents")
        for name, expected in BASE.items():
            check(digest(folder / "baseline" / name) == expected, f"baseline drift: {name}")
            check(not (jev / name).exists() or digest(jev / name) == expected, f"local override: {name}")
        release = jev / "releases" / package["model_version"]
        release.mkdir(parents=True, exist_ok=True)
        for name in BASE:
            write_once(jev / name, (folder / "baseline" / name).read_bytes())
        for name in [*package["files"], "manifest.json"]:
            write_once(release / name, (folder / name).read_bytes())
        current = jev / "manifest.json"
        if current.is_file():
            previous = current.read_bytes()
            write_once(jev / f"previous-{sha256(previous).hexdigest()}.json", previous)
        activate(jev, (release / "manifest.json").read_bytes())
        print("Installed", package["model_version"], "restart required")


def rollback(args):
    root = args.models.resolve() / "jev"
    current = root / "manifest.json"
    package = read(current)
    check(package["baseline_files"] == BASE and package["feature_version"] == FEATURE,
          "unrecognized installed release")
    check(all(digest(root / name) == expected for name, expected in BASE.items()), "rollback files changed")
    package["enabled"] = False
    activate(root, (json.dumps(package, indent=2) + "\n").encode())
    print("M0 heads selected, restart required")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("pack")
    for field in ("heads", "acceptance", "native", "joint", "output"):
        build.add_argument("--" + field, type=Path, required=True)
    setup = commands.add_parser("install")
    setup.add_argument("--package", type=Path, required=True)
    setup.add_argument("--sha256", required=True)
    restore = commands.add_parser("rollback")
    for action in (setup, restore):
        action.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    {"pack": pack, "install": install, "rollback": rollback}[args.command](args)
