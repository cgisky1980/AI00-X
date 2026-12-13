"""Paired prompt ablation with fixed production weights and host checks."""
import json
import os
import subprocess
from collections import Counter

from audit_route_features import EXTRACTOR, MODEL, VOCAB, digest, prompt
from evaluate_dispatch import BENCH, M0, CLIENT, lines, replay


def main():
    folder = M0 / "paired-context-v1"
    folder.mkdir(exist_ok=True)
    prompts = folder / "inputs.jsonl"
    features = folder / "features.jsonl"
    rows = lines(BENCH / "jev.jsonl")
    inputs = []
    for r in rows:
        ctx = r["context"]
        payload = {"text": r["turns"][-1]["content"]}
        if r["locale"] == "zh":
            payload["linkedTaskIds"] = ctx.get("tasks", [])
            if ctx.get("previous"):
                payload["history"] = r["turns"][:-1]
        inputs.append(dict(text=prompt(payload, "spec-base-seedq"), tier=0))
    manifest = folder / "manifest.json"
    if not prompts.exists():
        prompts.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in inputs), encoding="utf8")
    if lines(prompts) != inputs:
        raise ValueError("Prompt drift")
    hashes = {p.name: digest(p) for p in [MODEL, VOCAB, EXTRACTOR, prompts]}
    if not features.exists():
        env = dict(os.environ, DATA=str(prompts), OUT=str(features), MODEL_PATH=str(MODEL),
                   VOCAB_JSON=str(VOCAB), MAX_TOKENS="512", BATCH="16")
        subprocess.run([str(EXTRACTOR)], cwd=CLIENT, env=env, check=True)
        hashes["features"] = digest(features)
        manifest.write_text(json.dumps(hashes, indent=2), encoding="utf8")
    if json.loads(manifest.read_text()) != dict(hashes, features=digest(features)):
        raise ValueError("Unverified context cache")
    a, plain = replay("jev", False, None)
    b, structured = replay("jev", False, None, feature_dir=folder)
    c, late = replay("jev", False, None, late=True)
    pairs = Counter()
    for x, y in zip(plain, structured, strict=True):
        if x["id"] != y["id"]:
            raise ValueError("Case mismatch")
        if x["locale"] == "zh":
            pairs[x["group"], x["correct"], y["correct"]] += 1
    changed = [x["id"] for x, y in zip(plain, late, strict=True)
               if x["locale"] == "zh" and x["action"] != y["action"]]
    report = dict(plain=a["zh"], structured=b["zh"], late=c["zh"], late_changed=changed,
                  pairs=[[*k, n] for k, n in pairs.items()])
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
