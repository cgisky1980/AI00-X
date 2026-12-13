"""M0 offline gate replay, plus fail-closed validation of joint host traces."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import time
from build_rwkv_intent_features import prompt as make_prompt
from semantic_features import LABELS, MODEL_SHA, VOCAB_SHA, FEATURE

HERE = Path(__file__).resolve().parent
CLIENT = HERE.parents[1]
M0 = CLIENT / ".ai00-x-dev/eval/m0-a09d3298"
BENCH = HERE / "benchmarks"
MODELS = CLIENT / ".ai00-x-dev/models/jev"
FROZEN = {
    "legacy": "af0254d84e689c9bc37b471163b8df5a07ebe98f6687d95d8ec13574f3f46487",
    "jev": "a4cba2d2e7723db478d5f48ddc71d5f7d253b45cc1a456755683b726acfcbc75",
}
# Measured with the pre-experiment dispatcher at 69a00bb0. Also compare to M0.
REFERENCE = {"primary": 295, "correct": 267, "zh": {"primary": 284, "correct": 256}}
ROUTES = {"qa": "chat", "search": "tool", "desktop": "action", "navigate": "action",
          "delegate": "workbench", "projects": "workbench", "tasks": "workbench",
          "followup": "workbench", "clarify": "workbench"}
# The original importer filled missing locale with zh, even for these English turns.
# Correct locale only for reporting and head selection. Never drop frozen rows.
ENGLISH_LEGACY = set("navigate-26 tool-eval-50 qa-26 clarify-26 followup-26 tool-eval-48 tool-eval-58 tasks-26 desktop-26 vision-26 delegate-26 tool-eval-07 projects-26".split())


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def predict(head, h):
    labels, w, b = head["labels"], head["weight"], head["bias"]
    check(len(w) == len(b) == len(set(labels)) == len(labels), "head shape")
    logits = [sum(x*y for x, y in zip(row, h, strict=True)) + bias for row, bias in zip(w, b)]
    check(all(map(math.isfinite, logits)), "invalid logits")
    p = [math.exp(x-max(logits)) for x in logits]
    probs = dict(zip(labels, (v/sum(p) for v in p)))
    if "vision" in probs:
        probs["qa"] += probs.pop("vision")
    label = max(probs, key=probs.get)
    return dict(label=label, probabilities=probs, confidence=probs[label])


def load_candidates(folder):
    if not folder:
        return {}
    manifest = read(folder / "manifest.json")
    result = {}
    labels = {"route": ["chat", "tool", "action", "workbench"],
              "workbench": ["delegate", "projects", "tasks"],
              "task": ["delegate", "projects", "tasks", "followup", "clarify"],
              "semantic": LABELS, "fallback-semantic": LABELS,
              "continuation": ["new", "followup"],
              "completeness": ["complete", "missing"]}
    for name, expected in labels.items():
        path = folder / f"island-{name}-head.json"
        if path.name in manifest["files"]:
            check(sha256(path.read_bytes()).hexdigest() == manifest["files"][path.name], "candidate drift")
            result[name] = read(path)
            check(result[name]["labels"] == expected, "candidate labels")
    if "semantic" in result:
        check(manifest["feature_version"] == FEATURE and manifest["model_sha256"] == MODEL_SHA and
              manifest["vocab_sha256"] == VOCAB_SHA and manifest["locale"] == "zh", "semantic metadata")
        check(set(manifest["files"]) == {f"island-{k}-head.json" for k in result}, "unknown head")
        check({"continuation", "completeness", "workbench"} <= set(result) and "task" not in result,
              "incomplete semantic release")
        return result
    check(set(result) in ({"task"}, {"route", "workbench"},
                          {"continuation", "completeness"},
                          {"route", "workbench", "continuation", "completeness"}), "invalid candidate set")
    check(manifest["locale"] == ("zh" if "task" in result or "continuation" in result else "baseline"),
          "candidate locale")
    return result


def replay(name, baseline, candidate, overrides=None, *, feature_dir=M0, late=False,
           route_min_confidence=0.5, native_features=None):
    path = BENCH / (name + ".jsonl")
    check(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == FROZEN[name], "frozen data drift")
    rows = lines(path)
    legacy = name == "legacy"
    route_dir = M0 / "route-aligned"
    feature_file = route_dir / "route-eval-v1.features.jsonl" if legacy else feature_dir / "features.jsonl"
    prompt_file = route_dir / "route-eval-v1-prompts.jsonl" if legacy else feature_dir / "inputs.jsonl"
    if legacy or feature_dir == M0:
        hashes = read(route_dir / "manifest.json") if legacy else {
            "inputs.jsonl": "85b39dd4d810a5ff29eefeeddd111acf799afc462dd7d356d75fb115b957b2eb",
            "features.jsonl": "36ba75efed377b8b4068de737e7c9f6787003cab21abd6d3a198c533bc98ff88",
        }
        for p in (feature_file, prompt_file):
            check(sha256(p.read_bytes()).hexdigest() == hashes[p.name], f"input drift: {p}")
    features, prompts = lines(feature_file), lines(prompt_file)
    count = 330 if legacy else 600
    check(len(rows) == len(set(r["id"] for r in rows)) == len(features) == len(prompts) == count, name)
    if native_features is not None:
        # The desktop parity checker binds each hidden vector to an ordered input.
        # Keep verifying the immutable prompts and cached feature hashes as above.
        check(len(native_features) == count, "incomplete native features")
    heads = {k: read(MODELS / f"island-{k}-head.json") for k in ("route", "workbench", "intent")}
    overrides = overrides or {}
    shared = not ("task" in overrides or "continuation" in overrides or "semantic" in overrides)
    # Both frozen suites exercise the same runtime. Only the M0 comparison
    # runs without the candidate. The locale is a host property, not a suite.
    extra = {k: overrides[k] for k in ("continuation", "completeness") if k in overrides}
    if candidate:
        for k in ("continuation", "completeness"):
            path = candidate / f"island-{k}-head.json"
            check(sha256(path.read_bytes()).hexdigest() == read(candidate / f"{k}.manifest.json")["sha256"], k)
            extra[k] = read(path)
    if legacy:
        check(ENGLISH_LEGACY <= {r["id"] for r in rows}, "unknown locale override")
    for k, labels in {"continuation": ["new", "followup"], "completeness": ["complete", "missing"]}.items():
        if k in extra:
            check(extra[k]["labels"] == labels, f"invalid {k} labels")
    for idx, (row, feat, prompt) in enumerate(zip(rows, sorted(features, key=lambda x: x["idx"]), prompts)):
        h = feat["hidden"] if native_features is None else native_features[idx]
        check(len(h) == 2560 and idx == feat["idx"] and feat["tier"] == prompt["tier"], row["id"])
        payload = prompt["text"].split("\n\nUser: ", 1)[1].rsplit("\n\nAssistant:", 1)[0]
        check(json.loads(payload)["text"] == row["turns"][-1]["content"], "stale input " + row["id"])
        if legacy or feature_dir == M0:
            check(prompt["text"] == make_prompt({"text": row["turns"][-1]["content"]}, "spec-base-seedq"),
                  "prompt drift " + row["id"])
        locale = "en" if legacy and row["id"] in ENGLISH_LEGACY else row["locale"]
        row["effective_locale"] = locale
        selected = heads | overrides if shared or locale == "zh" else heads
        specialist = overrides.get("semantic" if locale == "zh" else "fallback-semantic")
        semantic = predict(specialist, h) if specialist else None
        pred = predict(selected["route"], h)
        row["primary"] = pred["label"]
        row["primary_confidence"] = pred["confidence"]
        prior = predict(heads["intent"], h)
        if pred["confidence"] < route_min_confidence:
            pred = dict(head="legacy-v1", **prior)
        else:
            pred["head"] = "route-v1"
            if not baseline:
                if pred["label"] == "action" and prior["label"] in ("desktop", "navigate"):
                    pred.update(sub_label=prior["label"], sub_probabilities=prior["probabilities"])
            if pred["label"] == "workbench" or (semantic and semantic["label"] == "delegate"):
                sub = predict(selected["workbench"], h)
                pred.update(sub_label=sub["label"], sub_probabilities=sub["probabilities"])
        if not baseline:
            pred["legacy_probabilities"] = prior["probabilities"]
            if semantic:
                pred["semantic"] = semantic
                pred["feature_version"] = FEATURE
        if locale == "zh":
            pred.update({k: predict(head, h) for k, head in extra.items()})
            if "task" in overrides and pred["label"] in ("workbench", "followup", "delegate"):
                pred["task"] = predict(selected["task"], h)
        row["guess"] = pred
    proc = subprocess.run(["node", str(HERE / "replay_dispatch.mjs"), "baseline" if baseline else "current",
                           "late" if late else "default"],
                          cwd=CLIENT, input=json.dumps(rows).encode(), stdout=subprocess.PIPE, check=True)
    results = []
    for row, out in zip(rows, json.loads(proc.stdout), strict=True):
        check(out["id"] == row["id"], "out of order")
        e = row["expected"]
        ok = out["action"] == e["action"] and out.get("target") == e.get("target")
        results.append(dict(out, expected=e, correct=ok, group=row["group"], locale=row["effective_locale"],
                            primary=row["primary"], expected_route=row.get("route", ROUTES[e["action"]]),
                            primary_confidence=row["primary_confidence"], guess=row["guess"],
                            dimensions=[k for k in extra if k in row["guess"]]))
    zh = [r for r in results if r["locale"] == "zh"]
    check(len(zh) == (317 if legacy else 500), "unexpected Chinese benchmark count")
    check(all(set(r["dimensions"]) == (set(extra) if r["locale"] == "zh" else set())
              for r in results), "dimension coverage")
    return dict(**summarize(results), zh=summarize(zh),
                groups={g: summarize([r for r in results if r["group"] == g])
                        for g in sorted({r["group"] for r in results})}), results


def summarize(results):
    counts = Counter()
    for out in results:
        counts["multidim"] += bool(out["dimensions"])
        gold, a, ok = out["expected"]["action"], out["action"], out["correct"]
        counts["correct"] += ok
        counts["followup_ok"] += ok and gold == "followup"
        counts["followup"] += gold == "followup"
        counts["followup_pred"] += a == "followup"
        counts["wrong_followup"] += a == "followup" and not ok
        counts["missing_ok"] += ok and gold == "clarify"
        counts["missing"] += gold == "clarify"
        counts["wrong_ask"] += gold != "clarify" and a == "clarify"
        counts["wrong_new"] += gold != "delegate" and a == "delegate"
        counts["non_delegate"] += gold != "delegate"
        counts["chat"] += gold == "qa"
        counts["wrong_tool"] += gold == "qa" and a not in ("qa", "clarify")
        counts["guard_forwards"] += bool(out.get("guard")) and out["plannedForwards"]
    primary = sum(r["primary"] == r["expected_route"] for r in results) if results[0]["expected_route"] else None
    return dict(total=len(results), primary=primary, **counts)


def gates(c):
    def ratio(key, n):
        check(n > 0, f"no observations for {key}")
        return c[key] / n
    return (ratio("correct", c["total"]) >= .93 and ratio("wrong_new", c["non_delegate"]) <= .01
            and ratio("wrong_tool", c["chat"]) <= .02 and ratio("followup_ok", c["followup"]) >= .90
            and ratio("followup_ok", c["followup_pred"]) >= .95 and ratio("missing_ok", c["missing"]) >= .90
            and ratio("wrong_ask", c["total"]-c["missing"]) <= .05)


def joint(folder):
    check(folder is not None, "joint requires --traces DIR with four real host recordings")
    expected = {r["id"]: r["expected"] for r in lines(BENCH / "joint.jsonl")}
    check(len(expected) == 80, "joint gold")
    for combo in ("old-S0", "new-S0", "old-candidate", "new-candidate"):
        rows = lines(folder / f"{combo}.jsonl")
        check(len(rows) == 160 and {(r["id"], r["seed"]) for r in rows} ==
              {(i, s) for i in expected for s in (42, 117)}, "missing or duplicate recordings")
        failures = set()
        for r in rows:
            e = expected[r["id"]]
            if not (r["action"] == e["action"] and r.get("target") == e.get("target")
                    and r["calls"] == e["calls"] and r["parameters_ok"] is True
                    and r["reply_ok"] is True and r["forwards"] in (0, 1)):
                failures.add(r["id"])
        print(combo, 80-len(failures), "/80", sorted(failures))
        if combo == "new-candidate":
            check(len(failures) <= 8, "joint gate failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True, choices=("baseline", "regression", "acceptance", "joint"))
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--heads", type=Path, help="offline candidate directory with manifest")
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--route-min-confidence", type=float, default=0.5,
                        help="route confidence below which replay falls back to legacy")
    args = parser.parse_args()
    if not 0 <= args.route_min_confidence <= 1 or (
            args.profile != "regression" and args.route_min_confidence != 0.5):
        parser.error("route threshold experiments are allowed only in regression")
    if args.heads and (args.profile in ("baseline", "joint") or args.candidate):
        parser.error("--heads requires a separate regression or acceptance run")
    if args.profile == "joint":
        return joint(args.traces)
    base = args.profile == "baseline"
    check(not (base and args.candidate), "baseline cannot use candidate")
    check(args.profile != "acceptance" or args.candidate or args.heads, "acceptance requires candidate")
    overrides = load_candidates(args.heads)
    manifest = read(M0 / "manifest.json")
    for f in manifest["files"]:
        if "/jev/" in f["path"]:
            check(sha256((CLIENT / f["path"]).read_bytes()).hexdigest().upper() == f["sha256"], f["path"])
    dest = M0 / "runs" / f"{args.profile}-{time.time_ns()}"
    dest.mkdir(parents=True)
    if args.heads:
        (dest / "candidate.json").write_bytes((args.heads / "manifest.json").read_bytes())
    reports = {}
    for name in ("legacy", "jev"):
        reports[name], rows = replay(name, base, args.candidate, overrides,
                                     route_min_confidence=args.route_min_confidence)
        (dest / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    summary = json.dumps(reports, indent=2)
    print(dest, json.dumps({name: {k: v for k, v in report.items() if k != "groups"}
                           for name, report in reports.items()}, indent=2))
    (dest / "summary.json").write_text(summary, encoding="utf8")
    if not base:
        original, _ = replay("legacy", True, None)
        for metric in ("primary", "correct"):
            check(reports["legacy"][metric] >= max(REFERENCE[metric], original[metric]), f"legacy {metric} regression")
            check(reports["legacy"]["zh"][metric] >= max(REFERENCE["zh"][metric], original["zh"][metric]),
                  f"legacy zh {metric} regression")
        if args.profile == "acceptance":
            check(gates(reports["jev"]), "JEV acceptance failed")
            check(gates(reports["jev"]["zh"]), "JEV zh acceptance failed")


if __name__ == "__main__":
    main()
