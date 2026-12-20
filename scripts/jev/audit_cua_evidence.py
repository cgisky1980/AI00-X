"""Audit CUA evidence chain and deterministic-skill shadow telemetry (P0/P1).

Reads island_cua_telemetry.ndjson (new runs carry audit fields: toolStatus/goalStatus/
evidenceKind/evidenceRef/eligibleForTraining/failureStage/selection/shadow) and prints:
  * evidence-kind distribution (legacy records without fields are reported as legacy-unknown)
  * per-skill rollout categories: calculator read, Chrome next-tab / reload-tab, Notepad write
  * deterministic-skill shadow stats (wouldBind / wouldSkipGeneration / bindingMismatch)

Run from client/:
  uv run python scripts/jev/audit_cua_evidence.py
  uv run python scripts/jev/audit_cua_evidence.py --telemetry path/to/island_cua_telemetry.ndjson
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

CLIENT = Path(__file__).resolve().parents[2]
DEFAULT_TELEMETRY = CLIENT / "target" / "release" / "data" / "data" / "island_cua" / "island_cua_telemetry.ndjson"


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.is_file():
        raise SystemExit(f"telemetry not found: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def learning_of(record: dict) -> dict:
    value = record.get("learning")
    return value if isinstance(value, dict) else {}


def text_of(record: dict) -> str:
    return str(learning_of(record).get("text") or "")


def has_cmd(record: dict, names: set[str]) -> bool:
    commands = [str(item).lower() for item in (learning_of(record).get("commands") or [])]
    return any(command in names for command in commands)


CATEGORIES = {
    "calculator_read": lambda r: (
        "3cc345eb" in str(learning_of(r).get("appId") or "")
        and has_cmd(r, {"inspect"})
        and "计算器" in text_of(r)
    ),
    "chrome_next_tab": lambda r: has_cmd(r, {"next-tab"}) or "下一个标签页" in text_of(r),
    "chrome_reload_tab": lambda r: has_cmd(r, {"reload-tab"})
    or "刷新当前标签页" in text_of(r)
    or "重新加载当前标签页" in text_of(r),
    "notepad_write": lambda r: str(learning_of(r).get("appId") or "") == "notepad-type-last"
    and has_cmd(r, {"input-text", "clear-document"})
    and bool(text_of(r)),
}


def numeric_spans(rows: list[dict], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        spans = row.get("spans")
        value = spans.get(key) if isinstance(spans, dict) else None
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry", type=Path, default=DEFAULT_TELEMETRY)
    args = parser.parse_args()

    records = load_records(args.telemetry)
    runs = [r for r in records if r.get("kind") != "routing" and r.get("at")]
    audited = [r for r in runs if r.get("validatorVersion") == "cua-audit-v1"]
    print(f"runs={len(runs)} audited={len(audited)}")
    print("evidence_kind=" + json.dumps(dict(Counter(r.get("evidenceKind", "legacy-unknown") for r in runs)), ensure_ascii=False))
    print("goal_status=" + json.dumps(dict(Counter(r.get("goalStatus", "legacy-unknown") for r in runs)), ensure_ascii=False))
    print("tool_status=" + json.dumps(dict(Counter(r.get("toolStatus", "legacy-unknown") for r in runs)), ensure_ascii=False))

    for name, predicate in CATEGORIES.items():
        rows = [r for r in runs if predicate(r)]
        if not rows:
            print(f"\n[{name}] none")
            continue
        verified = [r for r in rows if r.get("outcome") == "verified"]
        verify_ms = numeric_spans(verified, "verify_ms")
        total_ms = numeric_spans(rows, "total_ms")
        print(f"\n[{name}] runs={len(rows)} verified={len(verified)}")
        print("  evidence_kind=" + json.dumps(dict(Counter(str(r.get("evidenceKind", "legacy-unknown")) for r in rows)), ensure_ascii=False))
        print("  teacher=" + json.dumps(dict(Counter("teacher" if r.get("teacher") else "none" for r in rows)), ensure_ascii=False))
        print("  eligible_for_training=" + json.dumps(dict(Counter(str(r.get("eligibleForTraining", "legacy-unknown")) for r in rows)), ensure_ascii=False))
        selections = Counter(
            (r.get("selection") or {}).get("selectedCommand") for r in rows if isinstance(r.get("selection"), dict)
        )
        if selections:
            print("  selected_command=" + json.dumps(dict(selections), ensure_ascii=False))
        if verify_ms:
            print(f"  verify_ms median={statistics.median(verify_ms):.0f} min={min(verify_ms):.0f} max={max(verify_ms):.0f}")
        if total_ms:
            print(f"  total_ms median={statistics.median(total_ms):.0f}")
        shadows = [r.get("shadow") for r in rows if isinstance(r.get("shadow"), dict)]
        if shadows:
            would_bind = sum(1 for item in shadows if item.get("wouldBind"))
            mismatch = sum(1 for item in shadows if item.get("bindingMismatch"))
            print(
                f"  shadow n={len(shadows)} would_bind={would_bind} "
                f"would_skip_generation={sum(1 for item in shadows if item.get('wouldSkipGeneration'))} "
                f"mismatch={mismatch} independent="
                + json.dumps(dict(Counter(str(item.get("independentVerify")) for item in shadows)), ensure_ascii=False)
            )

    shadows_all = [r.get("shadow") for r in runs if isinstance(r.get("shadow"), dict)]
    print("\n[shadow_total] " + json.dumps({
        "n": len(shadows_all),
        "wouldBind": sum(1 for item in shadows_all if item.get("wouldBind")),
        "wouldSkipGeneration": sum(1 for item in shadows_all if item.get("wouldSkipGeneration")),
        "mismatch": sum(1 for item in shadows_all if item.get("bindingMismatch")),
        "independent": dict(Counter(str(item.get("independentVerify")) for item in shadows_all)),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
