"""Evolve the CUA JEV heads with real trajectories and optional remote teacher help.

Inputs:
  --episodes <jsonl>     real CUA episodes ({"text", "outcome", "command", "argsComplete"})
  --telemetry <ndjson>   island_cua_telemetry.ndjson records carrying ``learning`` blocks
  --remote-generate N    ask an OpenAI-compatible remote model for N extra labeled examples.
                         Uses AI00_EVOLVE_BASE_URL/AI00_EVOLVE_API_KEY/AI00_EVOLVE_MODEL when set;
                         otherwise falls back to the running desktop AI gateway
                         (http://127.0.0.1:2100/ai00-internal/llm/v1; AI00_EVOLVE_GATEWAY=0 disables,
                         AI00_EVOLVE_GATEWAY_MODEL overrides its model choice).
  --auto                 accumulate verified telemetry samples, train only when enough new
                         samples arrive, and optionally auto-install a gate-passing release
  --install              after gates pass, package the three CUA heads into the next
                         ``jev-zh-01b-rN`` production release (backs up the old manifest)
  --min-new N            --auto threshold for new unique verified samples (default 8)
  --models <dir>         models root for --install (default ``client/.ai00-x-dev/models``)

The default mode never overwrites production weights; it writes a new candidate under
``client/.ai00-x-dev/models/jev/candidates/<version>/`` with calibration gates.
Run from client/:
  JEV_BACKBONE=01b uv run --with torch --with numpy --with pyarrow scripts/jev/evolve_cua_heads.py --episodes x.jsonl
  JEV_BACKBONE=01b uv run --with torch --with numpy --with pyarrow scripts/jev/evolve_cua_heads.py --auto --install
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

from train_cua_heads import train_all

CLIENT = Path(__file__).resolve().parents[2]
MODELS = CLIENT / ".ai00-x-dev" / "models"
CANDIDATES = MODELS / "jev" / "candidates"
DEFAULT_TELEMETRY = CLIENT / "target" / "release" / "data" / "data" / "island_cua" / "island_cua_telemetry.ndjson"
EVOLVE_DIR = CANDIDATES / "cua-evolve"
SAMPLES_FILE = EVOLVE_DIR / "samples.jsonl"
STATE_FILE = EVOLVE_DIR / "state.json"
CUA_HEADS = ("island-cua-route-head.json", "island-cua-action-head.json", "island-cua-args-head.json")

WRITE_COMMANDS = {"send-chat", "send", "type", "reply"}
READ_COMMANDS = {"readgroup", "group-mentions", "read", "list", "inspect"}

REMOTE_PROMPT = """你是 Ai00-X 电脑操作（Computer Use）JEV 路由头的教学数据生成器。
请生成 {count} 条中文用户口语指令样本，必须覆盖多种桌面软件类别、不要只写聊天软件：
浏览器、文件资源管理器、Word/WPS/Excel/PPT/PDF 等办公文档、邮件、日历、
音乐/视频播放器、看图工具、终端/IDE、系统设置与窗口控制；
聊天软件（QQ/微信/钉钉/飞书等）只占少量比例。
覆盖以下意图，类型尽量均衡，句式多样（8~30字，可含语音转写口吻）：
- cua_read：查看桌面应用窗口里的内容（网页、文件、表格、文档、邮件、当前窗口等）
- cua_write：在桌面应用里发送/回复、输入或填写文字、修改表单或单元格内容
- cua_control：切换/打开/调整桌面窗口、应用操作或系统控制（切窗口、开应用、调音量、排序/复制文件）
- qa：询问软件用法、概念、常识（例如“Chrome怎么清除缓存”“Excel怎么冻结第一行”）
- search：需要联网检索的公开信息（例如“查一下Chrome最新版本公告”）
- delegate：需要生成文档/交付物的任务（例如“写一份项目周报”）
每条样本给字段：
  "text": 指令文本；
  "intent": cua_read / cua_write / cua_control / qa / search / delegate；
  "args": 若为 cua_*，判断是否缺少关键信息（缺文件名/应用名/收件人/具体目标为 missing，否则 complete）；非 cua 填 null。
只输出 JSON 数组，不要解释。示例：[{{"text":"在文件资源管理器里看看下载文件夹有什么","intent":"cua_read","args":"complete"}}]
已用过的种子句式（避免重复）：{seeds}
"""


def _gateway_token() -> str:
    """桌面端本地 AI 网关的默认内部令牌（env 优先，缺省从 Rust 常量读取，避免重复写死密钥）。"""
    token = os.environ.get("AI00_S_INTERNAL_TOKEN", "").strip()
    if token:
        return token
    source = CLIENT / "src/crates/core/src/infrastructure/ai/client_factory.rs"
    try:
        match = re.search(
            r"DEFAULT_AI00_S_INTERNAL_TOKEN\s*:\s*&str\s*=\s*\"([^\"]+)\"",
            source.read_text(encoding="utf-8"),
        )
        if match:
            return match.group(1)
    except OSError:
        pass
    return ""


def _read_chat_content(response) -> str:
    """Read OpenAI-compatible JSON or SSE (local AI gateway streams ``text`` chunks)."""
    raw = response.read().decode("utf-8", "replace")
    content_type = (response.headers.get("Content-Type") or "").lower()
    stripped = raw.lstrip()
    if "text/event-stream" not in content_type and stripped.startswith("{"):
        body = json.loads(raw)
        return str(body["choices"][0]["message"]["content"])
    parts: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        if isinstance(chunk.get("text"), str):
            parts.append(chunk["text"])
            continue
        if isinstance(chunk.get("content"), str):
            parts.append(chunk["content"])
            continue
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0] if isinstance(choices[0], dict) else {}
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            piece = delta.get("content") or message.get("content")
            if isinstance(piece, str):
                parts.append(piece)
    return "".join(parts)


def _gateway_model_candidates(base: str, key: str) -> list[str]:
    """Pick gateway models likely to emit JSON without burning the budget on reasoning."""
    configured = os.environ.get("AI00_EVOLVE_GATEWAY_MODEL", "").strip()
    if configured:
        return [configured]
    candidates: list[str] = []
    try:
        request = urllib.request.Request(f"{base}/models", headers={"X-Ai00-Internal-Token": key})
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read().decode("utf-8", "replace"))
        ids = [str(item.get("id", "")) for item in body.get("data", []) if isinstance(item, dict)]
        # 实测 deepseek flash 在长 JSON 采样提示上会把预算耗在 reasoning 上；优先非思考型 qwen。
        for preferred in ("ai00s:qwen4-35b-a3b",):
            if preferred in ids:
                candidates.append(preferred)
        candidates.extend(item for item in ids if item.startswith("ai00s:") and item not in candidates)
        if "ai00-api" in ids:
            candidates.append("ai00-api")
    except Exception:
        pass
    if not candidates:
        candidates = ["ai00s:qwen4-35b-a3b", "ai00-api"]
    return candidates[:3]


def remote_examples(count: int, seeds: list[str]) -> list[dict]:
    if count <= 0:
        return []
    env_base = os.environ.get("AI00_EVOLVE_BASE_URL", "").rstrip("/")
    env_key = os.environ.get("AI00_EVOLVE_API_KEY", "")
    env_model = os.environ.get("AI00_EVOLVE_MODEL", "")
    if env_base or env_key or env_model:
        if not (env_base and env_key and env_model):
            print("remote-generate skipped: AI00_EVOLVE_BASE_URL/API_KEY/MODEL incomplete", flush=True)
            return []
        base, key, model, source = env_base, env_key, env_model, "env"
    elif os.environ.get("AI00_EVOLVE_GATEWAY", "1").strip() != "0":
        # 未配独立远端教师时，走正在运行的桌面端本地 AI 网关（复用用户已配置的远端模型）。
        token = _gateway_token()
        if not token:
            print("remote-generate skipped: no gateway token (set AI00_EVOLVE_BASE_URL/API_KEY/MODEL)", flush=True)
            return []
        base = os.environ.get("AI00_EVOLVE_GATEWAY_BASE", "http://127.0.0.1:2100/ai00-internal/llm/v1").rstrip("/")
        key = token
        model = os.environ.get("AI00_EVOLVE_GATEWAY_MODEL", "ai00-api")
        source = "local-gateway"
    else:
        print("remote-generate skipped: gateway disabled and AI00_EVOLVE_* not set", flush=True)
        return []
    prompt = REMOTE_PROMPT.format(count=count, seeds="；".join(seeds[:20]))
    headers = {"Content-Type": "application/json"}
    if source == "local-gateway":
        headers["X-Ai00-Internal-Token"] = key
        models = _gateway_model_candidates(base, key)
    else:
        headers["Authorization"] = f"Bearer {key}"
        models = [model]
    items: list | None = None
    used_model = models[0]
    for candidate in models:
        payload = json.dumps({
            "model": candidate,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.8,
            "stream": False,
            "max_tokens": max(1600, count * 140),
        }).encode("utf-8")
        request = urllib.request.Request(f"{base}/chat/completions", data=payload, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                content = _read_chat_content(response)
        except Exception as error:
            # 网关/远端不可用不能让自动进化训练失败：跳过远端补样，仍用本地已验证样本重训。
            print(f"remote-generate unavailable ({source}, {candidate}): {type(error).__name__}: {str(error)[:160]}", flush=True)
            continue
        start, end = content.find("["), content.rfind("]")
        if start < 0 or end <= start:
            print(f"remote-generate empty/non-JSON response ({source}, {candidate}); trying next model", flush=True)
            continue
        try:
            parsed = json.loads(content[start:end + 1])
        except json.JSONDecodeError as error:
            print(f"remote-generate invalid JSON ({source}, {candidate}): {error}; trying next model", flush=True)
            continue
        if not isinstance(parsed, list):
            print(f"remote-generate JSON root is not an array ({source}, {candidate}); trying next model", flush=True)
            continue
        items, used_model = parsed, candidate
        break
    if items is None:
        print("remote-generate got 0 rows; continue without remote samples", flush=True)
        return []
    model = used_model
    rows = []
    for index, item in enumerate(items):
        text = str(item.get("text", "")).strip()
        intent = str(item.get("intent", "")).strip()
        if not text or intent not in ("cua_read", "cua_write", "cua_control", "qa", "search", "delegate"):
            continue
        if intent == "cua_read":
            action, route = "read", "cua"
        elif intent == "cua_write":
            action, route = "write", "cua"
        elif intent == "cua_control":
            action, route = "control", "cua"
        else:
            action, route = None, "other"
        args = item.get("args") if action else None
        rows.append({
            "text": text, "route": route, "action": action,
            "args": args if args in ("complete", "missing") else None,
            "split": "train", "group": f"remote-gen-{index // 4}", "source": "remote",
        })
    print(f"remote-generate got {len(rows)} rows via {source} model={model}", flush=True)
    return rows


def command_action(command: str) -> str | None:
    # 旧遥测里命令名可能带模型输出的参数片段（如 readGroup<arg_key>…）：只取命令名本身。
    cmd = command.strip().split("<", 1)[0].strip().split()
    name = cmd[0].lower() if cmd else ""
    if not name:
        return None
    if name in WRITE_COMMANDS or any(token in name for token in ("send", "type", "reply", "input", "write")):
        return "write"
    if name in READ_COMMANDS or any(token in name for token in ("read", "mention", "list", "inspect", "get", "view", "show")):
        return "read"
    return "control"


def combined_action(commands: list[str]) -> str | None:
    kinds = {command_action(command) for command in commands if command.strip()}
    kinds.discard(None)
    if not kinds:
        return None
    if "write" in kinds:
        return "write"
    if kinds == {"read"}:
        return "read"
    return "control"


def episode_examples(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        verified = item.get("verified")
        outcome = str(item.get("outcome", "")).lower()
        ok = verified is True or outcome in ("verified", "ok", "success")
        if not ok:
            continue
        action = combined_action([str(item.get("command", ""))])
        args = item.get("argsComplete")
        rows.append({
            "text": text, "route": "cua", "action": action,
            "args": "complete" if args is True else ("missing" if args is False else None),
            "split": item.get("split", "train"), "group": item.get("group", f"episode-{len(rows) // 4}"),
            "source": "episode",
        })
    print(f"episodes loaded {len(rows)} verified rows from {path}", flush=True)
    return rows


def telemetry_examples(path: Path) -> list[dict]:
    """Read island_cua_telemetry.ndjson records carrying the local ``learning`` block."""
    rows = []
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        learn = record.get("learning")
        if not isinstance(learn, dict) or learn.get("verified") is not True:
            continue
        text = str(learn.get("text", "")).strip()
        commands = [str(c) for c in learn.get("commands", []) if str(c).strip()] if isinstance(learn.get("commands"), list) else []
        if not text or not commands:
            continue
        action = combined_action(commands)
        rows.append({
            "text": text, "route": "cua", "action": action, "args": None,
            "split": "train", "group": f"telemetry-{str(record.get('ticketId', ''))[:8] or len(rows) // 4}",
            "source": "telemetry",
        })
    print(f"telemetry loaded {len(rows)} verified learning rows from {path}", flush=True)
    return rows


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dedup(rows: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for row in rows:
        key = str(row.get("text", "")).strip().lower()
        if key and key not in seen:
            seen[key] = row
    return list(seen.values())


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and str(item.get("text", "")).strip():
            rows.append(item)
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _unique_version(base: str) -> str:
    version, suffix = base, 2
    while (CANDIDATES / version).exists():
        version = f"{base}-{suffix}"
        suffix += 1
    return version


def regression_guard(report: dict, current_manifest: dict) -> list[str]:
    """Reject candidates that regress calibration metrics of the active release by >1pp."""
    previous = current_manifest.get("cua_heads")
    if not isinstance(previous, dict):
        return []
    problems: list[str] = []
    old_calibration = previous.get("calibration") or {}
    for name in CUA_HEADS:
        cand = (report.get("heads") or {}).get(name, {}).get("calibration") or {}
        old = old_calibration.get(name) or {}
        if not cand.get("n") or not old.get("n"):
            continue
        cand_rate = cand["correct"] / cand["n"]
        old_rate = old["correct"] / old["n"]
        if cand_rate < old_rate - 0.01:
            problems.append(f"{name} accuracy {cand_rate:.3f} < {old_rate:.3f} - 0.01")
    old_scan = previous.get("route_threshold_scan") or {}
    new_scan = report.get("route_threshold_scan") or {}
    for threshold in ("0.9", "0.95"):
        old = old_scan.get(threshold) or {}
        new = new_scan.get(threshold) or {}
        if not old or not new:
            continue
        if new.get("recall", 0) < old.get("recall", 0) - 0.01:
            problems.append(f"route@{threshold} recall {new.get('recall')} < {old.get('recall')} - 0.01")
        if new.get("precision", 0) < old.get("precision", 0) - 0.01:
            problems.append(f"route@{threshold} precision {new.get('precision')} < {old.get('precision')} - 0.01")
    return problems


def install_release(candidate: Path, version: str, models_root: Path, allow_regression: bool = False) -> str:
    """Package gate-passing CUA heads into the next jev-zh-01b-rN release atomically."""
    report = json.loads((candidate / "report.json").read_text(encoding="utf-8"))
    if report.get("model_version") != version:
        raise ValueError(f"candidate report version mismatch: {report.get('model_version')} != {version}")
    if not all(report.get("gates", {}).values()):
        raise ValueError(f"candidate gates not passed: {report.get('gates')}")
    jev = models_root / "jev"
    manifest_path = jev / "manifest.json"
    current_bytes = manifest_path.read_bytes()
    current = json.loads(current_bytes)
    regressions = regression_guard(report, current)
    if regressions and not allow_regression:
        raise ValueError("candidate regression: " + "; ".join(regressions))
    old_version = current["model_version"]
    match = re.fullmatch(r"(.+-r)(\d+)", old_version)
    if not match:
        raise ValueError(f"cannot derive next release version from {old_version}")
    old_release = jev / "releases" / old_version
    if not old_release.is_dir():
        raise ValueError(f"missing active release directory: {old_release}")
    for name, expected in current["files"].items():
        if _sha256(old_release / name) != expected:
            raise ValueError(f"active release drift: {name}")
    number = int(match.group(2)) + 1
    while (jev / "releases" / f"{match.group(1)}{number}").exists():
        number += 1
    new_version = f"{match.group(1)}{number}"
    new_release = jev / "releases" / new_version
    new_release.mkdir(parents=True)
    files = dict(current["files"])
    for name in files:
        shutil.copy2(old_release / name, new_release / name)
    for name in CUA_HEADS:
        expected = report["heads"][name]["sha256"]
        if _sha256(candidate / name) != expected:
            raise ValueError(f"candidate hash mismatch: {name}")
        shutil.copy2(candidate / name, new_release / name)
        files[name] = expected
    package = dict(current)
    package["model_version"] = new_version
    package["files"] = files
    package["cua_heads"] = {
        "candidate": version,
        "candidate_report_sha256": _sha256(candidate / "report.json"),
        "gates": report["gates"],
        "calibration": {name: report["heads"][name]["calibration"] for name in CUA_HEADS},
        "route_threshold_scan": report["route_threshold_scan"],
        "evolved_at": datetime.now(timezone.utc).isoformat(),
    }
    payload = (json.dumps(package, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (new_release / "manifest.json").write_bytes(payload)
    previous = jev / f"previous-{hashlib.sha256(current_bytes).hexdigest()}.json"
    if not previous.exists():
        previous.write_bytes(current_bytes)
    with tempfile.NamedTemporaryFile(dir=jev, delete=False) as handle:
        handle.write(payload)
        temp = Path(handle.name)
    try:
        os.replace(temp, manifest_path)
    finally:
        temp.unlink(missing_ok=True)
    return new_version


def auto_evolve(args) -> None:
    telemetry = Path(args.telemetry) if args.telemetry else Path(
        os.environ.get("AI00_X_CUA_TELEMETRY", "") or DEFAULT_TELEMETRY)
    fresh_rows: list[dict] = []
    if args.episodes:
        fresh_rows += episode_examples(Path(args.episodes))
    if telemetry.is_file():
        fresh_rows += telemetry_examples(telemetry)
    else:
        print(f"auto: telemetry not found: {telemetry}", flush=True)
    previous_rows = _read_jsonl(SAMPLES_FILE) if SAMPLES_FILE.is_file() else []
    merged = _dedup(previous_rows + fresh_rows)
    now = datetime.now(timezone.utc).isoformat()
    state = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.is_file() else {}
    # 按「距上次训练的累计新增样本」计数：定时任务每 6 小时跑一次，
    # 不能让未达阈值的样本在下一次检查时被当成旧样本清零，否则永远攒不够。
    trained_count = min(len(merged), max(0, int(state.get("trained_sample_count", 0) or 0)))
    new_count = max(0, len(merged) - trained_count)
    if merged:
        _write_jsonl(SAMPLES_FILE, merged)
    state.update(last_check=now, sample_count=len(merged), last_new=new_count, untrained_samples=new_count)
    print(f"auto samples total={len(merged)} trained={trained_count} new={new_count} min_new={args.min_new}", flush=True)
    if new_count < args.min_new and not args.force:
        state["last_skipped"] = f"new={new_count} < min_new={args.min_new} (total={len(merged)}, trained={trained_count})"
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        print("auto: not enough new verified samples; skip training", flush=True)
        return
    remote_rows: list[dict] = []
    if args.remote_generate > 0:
        remote_rows = remote_examples(args.remote_generate, [r["text"] for r in merged[:20]])
    extra_rows = _dedup(list(merged) + remote_rows)
    print("extra rows", len(extra_rows), Counter((r["route"], r["action"]) for r in extra_rows), flush=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_version = args.version or _unique_version(f"cua-heads-auto-{stamp}")

    def train_candidate(candidate_version: str, rows: list[dict]) -> tuple[Path, dict]:
        candidate_dir = CANDIDATES / candidate_version
        candidate_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(candidate_dir / "evolved_inputs.jsonl", rows)
        print(f"auto training {candidate_version} with {len(rows)} extra rows", flush=True)
        candidate_report = train_all(candidate_version, extra=rows)
        print("auto gates", candidate_report["gates"], "candidate", candidate_dir, flush=True)
        return candidate_dir, candidate_report

    version = base_version
    dest, report = train_candidate(version, extra_rows)
    gates = report["gates"]
    installed = None
    blocked = None
    models_root = Path(args.models) if args.models else MODELS
    if all(gates.values()) and args.install:
        try:
            installed = install_release(dest, version, models_root, allow_regression=args.allow_regression)
            print(f"auto installed {installed} restart required", flush=True)
        except ValueError as error:
            blocked = str(error)
            print(f"auto install blocked: {blocked}", flush=True)
    elif not all(gates.values()):
        print("auto: gates failed; candidate kept, production unchanged", flush=True)

    # 远端教师样本是合成数据：若它导致 gates 失败或防回归门拦截，自动退回「仅真实遥测」再训一次，
    # 防止合成噪声长期把真实数据带来的改进挡在门外；真实样本候选仍须通过同样的 gates/防回归门。
    if remote_rows and args.install and (not all(gates.values()) or (blocked and "regression" in blocked.lower())):
        real_version = _unique_version(f"{base_version}-real")
        print(f"auto: retrying real-only without {len(remote_rows)} remote samples -> {real_version}", flush=True)
        real_dest, real_report = train_candidate(real_version, list(merged))
        version, dest, report, gates = real_version, real_dest, real_report, real_report["gates"]
        blocked = None
        if all(gates.values()):
            try:
                installed = install_release(dest, version, models_root, allow_regression=args.allow_regression)
                print(f"auto installed {installed} (real-only) restart required", flush=True)
            except ValueError as error:
                blocked = str(error)
                print(f"auto install blocked (real-only): {blocked}", flush=True)
        else:
            print("auto: real-only gates failed; candidates kept, production unchanged", flush=True)

    state.update(last_trained=now, last_version=version, last_gates=gates,
                 trained_sample_count=len(merged), untrained_samples=0)
    if installed:
        state.update(installed_version=installed, installed_at=now)
        state.pop("last_install_blocked", None)
    elif blocked:
        state["last_install_blocked"] = blocked
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=None)
    parser.add_argument("--episodes", default="")
    parser.add_argument("--telemetry", default="")
    parser.add_argument("--remote-generate", type=int, default=0)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--min-new", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--models", default="")
    parser.add_argument("--allow-regression", action="store_true")
    args = parser.parse_args()
    if args.auto:
        auto_evolve(args)
        return

    rows: list[dict] = []
    if args.episodes:
        rows += episode_examples(Path(args.episodes))
    if args.telemetry:
        rows += telemetry_examples(Path(args.telemetry))
    if args.remote_generate > 0:
        seeds = [row["text"] for row in rows[:30]]
        rows += remote_examples(args.remote_generate, seeds)
    rows = _dedup(rows)
    print("extra rows", len(rows), Counter((r["route"], r["action"]) for r in rows), flush=True)

    version = args.version or _unique_version(f"cua-heads-evolve-{len(rows)}")
    dest = CANDIDATES / version
    if args.episodes or rows:
        dest.mkdir(parents=True, exist_ok=True)
        _write_jsonl(dest / "evolved_inputs.jsonl", rows)
    report = train_all(version, extra=rows)
    gates = report["gates"]
    print("gates", gates, "candidate", dest, flush=True)
    if args.install:
        if all(gates.values()):
            models_root = Path(args.models) if args.models else MODELS
            installed = install_release(dest, version, models_root, allow_regression=args.allow_regression)
            print("installed", installed, "restart required", flush=True)
        else:
            print("gates failed; production unchanged", flush=True)


if __name__ == "__main__":
    main()
