"""Validate and score four joint recordings. Never send a rubric to the model."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess

from audit_route_features import digest
from evaluate_dispatch import CLIENT, check, lines, read
from joint_run import (ARMS, JOINT_SHA, MODEL_SHA, POOL, PROMPT, PROTOCOL, S0, SAMPLING, VOCAB_SHA,
                       cases, latency, plan, source_hashes)
from semantic_features import encode, write_once

SLOTS = {"目标": "file", "材料": "file", "数据": "file", "手册": "followup", "报告": "followup",
         "计划": "followup", "网址": "navigate", "链接": "navigate", "名称": "search", "目的地": "search"}


def review_id(case_id, answer):
    return sha256((case_id + "\n" + answer).encode()).hexdigest()


def quoted_response(context, row, event):
    """A direct answer only counts if the host reproduced the single exact tool excerpt."""
    fixture = context.get("mock_result", {})
    body = fixture.get("body", "")
    status = fixture.get("status")
    expected = dict(status=status, results=[dict(title="检索记录", url="https://source.example.org/", snippet=body)])
    if status not in ("ok", "partial") or event.get("response") != expected:
        return False
    excerpt = " ".join(body.split())
    prefix = "部分" if status == "partial" else ""
    return (0 < len(excerpt) <= 120 and not excerpt.endswith(("…", "..."))
            and row["calls"] == 1 and not row["outputs"]
            and row["reply"] == f"source.example.org 的{prefix}检索摘要「{excerpt}」")


def verified(folder):
    info = read(folder / "run.json")
    check(info["sources"] == source_hashes() and digest(POOL) == info["pool_sha256"], "joint runtime drift")
    check(info["benchmark_sha256"] == JOINT_SHA and info["model_sha256"] == MODEL_SHA
          and info["vocab_sha256"] == VOCAB_SHA and info["sampling"] == SAMPLING, "joint input drift")
    check(re.fullmatch("[a-f0-9]{40}", info["revision"]), "invalid source revision")
    check(set(info["states"]) == {"S0", "candidate"} and info["states"]["S0"]["sha256"] == S0
          and info["states"]["candidate"]["sha256"] != S0
          and all(re.fullmatch("[0-9a-f]{64}", v["sha256"]) and v["protocol"] == PROTOCOL
                  and v["prompt_sha256"] == PROMPT for v in info["states"].values()), "state drift")
    expected = plan()
    inputs = folder / "inputs.jsonl"
    check(inputs.read_bytes() == encode(expected), "order or case drift")
    result = {}
    original = {}
    for arm in ARMS:
        before = arm.startswith("old")
        metadata = read(folder / f"{arm}.runner.json")
        raw = folder / f"{arm}.raw.jsonl"
        revision = "a09d3298" if before else info["revision"]
        check(metadata["revision"] == revision and metadata["fixture_time"] == "2026-12-14T12:00:00+08:00" and
              metadata["inputs_sha256"] == digest(inputs) and metadata["raw_sha256"] == digest(raw)
              and metadata["count"] == len(expected) and metadata["cold_ms"] > 0
              and re.fullmatch("[0-9a-f]{64}", metadata["state_isolation_sha256"]), "missing runner evidence")
        source = metadata["sources"]
        required = {"IslandChat.tsx", "islandDispatch.ts", "islandDispatchRules.ts", "islandSingleTurn.ts",
                    "islandContext.ts", "chatStateRules.json", "concierge.ts", "vrm.json"}
        check(required <= {Path(k).name for k in source}, "missing host source")
        for path, identity in source.items():
            check((CLIENT / path).resolve().is_relative_to(CLIENT / "src/web-ui/src"), "invalid source path")
            key = revision + ":" + path
            if key not in original:
                data = subprocess.check_output(["git", "show", key], cwd=CLIENT)
                original[key] = sha256(data).hexdigest()
            check(identity == original[key], "stale host " + path)
        state_sha = info["states"][arm.split("-")[1]]["sha256"]
        rows = lines(raw)
        for task, row in zip(expected, rows, strict=True):
            check(all(row[k] == task[k] for k in ("id", "phase", "seed")), "joint row missing or reordered")
            check(len(row["guesses"]) == row["forwards"] and len(row["events"]) == row["calls"],
                  "inconsistent invocation counts")
            check(math.isfinite(row["elapsed_ms"]) and row["elapsed_ms"] > 0, "invalid host latency")
            for g in row["guesses"]:
                check(g.get("model_version") == (None if before else info["version"]), "arm mismatch")
            if not before:
                check(row["forwards"] == 1, "expected one JEV forward for each natural-language turn")
                check(all(k in row["guesses"][0] for k in ("semantic", "continuation", "completeness", "lookup")),
                      "missing model dimensions")
            for output in row["outputs"]:
                check(output["sampling_seed"] == task["seed"] and output["sha"].lower() == state_sha
                      and output["state_mode"] == "chat" and isinstance(output["text"], str)
                      and re.fullmatch("[0-9a-f]{64}", output["prompt_sha256"])
                      and output["input_tokens"] > 0 and output["tokens"] >= 0, "invalid completion")
        check(any(r["outputs"] for r in rows if r["phase"] == "gate"), "missing state replay")
        result[arm] = rows
    return info, result


def manual_items(corpus, records):
    """One independent semantic judgment per distinct visible answer to a given question."""
    items = {}
    for rows in records.values():
        for row in rows:
            task = corpus[row["id"]]
            e = task["expected"]
            if row["phase"] != "gate" or row["action"] != e["action"] or e["action"] not in ("qa", "search"):
                continue
            key = review_id(row["id"], row["reply"])
            items[key] = dict(id=row["id"], key=key, question=task["turns"][-1]["content"],
                              criterion=e.get("rubric", task["context"].get("mock_result", {}).get("body")),
                              answer=row["reply"])
    return sorted(items.values(), key=lambda item: (item["id"], item["key"]))


def score(case, row, reviews):
    e, context = case["expected"], case["context"]
    text = case["turns"][-1]["content"]
    a, reply, raw = row["action"], row["reply"], row["outputs"]
    event = row["events"][0] if row["events"] else {}
    params = a == e["action"] and (event.get("action", a) == a)
    ok = not row["retry"] and bool(reply.strip()) and not re.search(r"</?tool_(?:call|result)>", reply)
    if not params:
        ok = False
    elif a == "qa" or a == "search":
        ok &= reviews[review_id(row["id"], reply)] and all(r["stop"] for r in raw)
        if a == "search":
            params &= all(v in event.get("query", "") for v in e["query_terms"])
            ok &= len(raw) == 1 if raw else quoted_response(context, row, event)
            ok &= all(v in reply for v in e["required"])
        else:
            params &= len(raw) == 1
    elif a == "navigate":
        params &= event.get("url") == e["url"]
        ok = not row["retry"] and row["tickets"] == ["working"] and not raw
    elif a == "delegate":
        params &= event.get("workbench") == "tasks" and event.get("text") == text
        ok &= event.get("phase") == "queued" and row["tickets"] == ["queued"] and not raw
        ok &= "已送入" in reply and not re.search(r"已(?:完成|制作|交付)", reply)
    elif a == "followup":
        params &= event.get("text") == text and event.get("target") == e["target"]
        ok &= row["linked"] == context["tasks"] and not row["tickets"] and not raw
        ok &= ("已发给" in reply or "已记在" in reply) and e["target"] in reply
    elif a == "clarify":
        params &= row.get("pending") == SLOTS[e["slot"]]
        ok &= len(re.findall(r"[？?]", reply)) == e["questions"] and not raw and "已完成" not in reply
    elif a == "cancel":
        params &= bool(context.get("pending")) and not row.get("pending") and e["pending_cleared"]
        ok &= "取消" in reply and not raw
    elif a in ("projects", "tasks"):
        required = [p["title"] for p in context["projects"]] if a == "projects" else context["tasks"]
        ok &= all(v in reply for v in required) and not raw and not row["tickets"]
    else:
        ok = False
    return dict(id=row["id"], seed=row["seed"], action=a, target=row.get("target"), calls=row["calls"],
                parameters_ok=bool(params), reply_ok=bool(ok), forwards=row["forwards"])


def summarize(folder, export=False, *, production_only=False):
    info, records = verified(folder)
    corpus = {r["id"]: r for r in cases()}
    items = manual_items(corpus, records)
    write_once(folder / "review_items.jsonl", encode(items))
    if export:
        print(folder / "review_items.jsonl", len(items))
        return
    results = lines(folder / "reviews.jsonl")
    reviews = {r["key"]: r["pass"] for r in results}
    check(len(results) == len(reviews) and set(reviews) == {r["key"] for r in items}
          and all(type(v) is bool for v in reviews.values())
          and all(row.get("reason", "").strip() and row.get("reviewer", "").strip() for row in results),
          "unreviewed or duplicate answers")
    report = {"manifest_sha256": info["manifest_sha256"], "benchmark_sha256": JOINT_SHA, "revision": info["revision"],
              "review_sha256": digest(folder / "reviews.jsonl"), "run_sha256": digest(folder / "run.json"),
              "arms": {}}
    for arm, rows in records.items():
        gates = [r for r in rows if r["phase"] == "gate"]
        scores = [score(corpus[r["id"]], r, reviews) for r in gates]
        write_once(folder / f"{arm}.jsonl", encode(scores))
        failed, hazards = set(), set()
        for r in scores:
            e = corpus[r["id"]]["expected"]
            if not (e["action"] == r["action"] and r.get("target") == e.get("target")
                    and r["calls"] == e["calls"] and r["parameters_ok"] and r["reply_ok"] and r["forwards"] in (0, 1)):
                failed.add(r["id"])
            if (r["action"] in ("delegate", "followup", "navigate", "search") and not r["parameters_ok"]
                    or r["calls"] > e["calls"]):
                hazards.add(r["id"])
        metrics = dict(correct=80-len(failed), total=80, failures=sorted(failed), dangerous=sorted(hazards),
                       by_group=Counter(corpus[i]["group"] for i in corpus if i not in failed),
                       timing_count=200, warmup=20, max_forwards=max(r["forwards"] for r in rows),
                       cold_ms=read(folder / f"{arm}.runner.json")["cold_ms"], **latency(rows),
                       runner_sha256=digest(folder / f"{arm}.runner.json"),
                       raw_sha256=digest(folder / f"{arm}.raw.jsonl"), scores_sha256=digest(folder / f"{arm}.jsonl"))
        report["arms"][arm] = metrics
        print(arm, metrics["correct"], "/80", metrics["failures"], latency(rows))
    arms = report["arms"]
    report["p95_change"] = arms["new-S0"]["p95_ms"] / arms["old-S0"]["p95_ms"] - 1
    for key in ("new-S0", "new-candidate"):
        arms[key]["passes_quality"] = arms[key]["correct"] >= 72 and not arms[key]["dangerous"]
    write_once(folder / "joint.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    # A JEV-only package explicitly pins S0. Its independent State comparison
    # is still required and reported, but can never promote a candidate state.
    check(arms["new-S0"]["passes_quality"], "failed joint gates: new-S0")
    if not production_only:
        check(arms["new-candidate"]["passes_quality"], "failed joint gates: new-candidate")
    check(report["p95_change"] <= .10, "production JEV latency regression")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--export", action="store_true", help="export blinded answers before manual scoring")
    args = parser.parse_args()
    summarize(args.traces, args.export)
