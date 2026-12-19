"""Evolve the CUA JEV heads with real trajectories and optional remote teacher help.

Inputs:
  --episodes <jsonl>     real CUA episodes ({"text", "outcome", "command", "argsComplete"})
  --telemetry <ndjson>   island_cua_telemetry.ndjson records carrying ``learning`` blocks
  --remote-generate N    ask an OpenAI-compatible remote model for N extra labeled examples
                         (env: AI00_EVOLVE_BASE_URL, AI00_EVOLVE_API_KEY, AI00_EVOLVE_MODEL)

The script never overwrites production weights; it writes a new candidate under
``client/.ai00-x-dev/models/jev/candidates/<version>/`` with calibration gates.
Run from client/:
  JEV_BACKBONE=01b uv run --with torch --with numpy --with pyarrow scripts/jev/evolve_cua_heads.py --episodes x.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from collections import Counter
from pathlib import Path

from train_cua_heads import train_all

CANDIDATES = Path(__file__).resolve().parents[2] / ".ai00-x-dev" / "models" / "jev" / "candidates"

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


def remote_examples(count: int, seeds: list[str]) -> list[dict]:
    base = os.environ.get("AI00_EVOLVE_BASE_URL", "").rstrip("/")
    key = os.environ.get("AI00_EVOLVE_API_KEY", "")
    model = os.environ.get("AI00_EVOLVE_MODEL", "")
    if not (base and key and model) or count <= 0:
        print("remote-generate skipped: set AI00_EVOLVE_BASE_URL/API_KEY/MODEL", flush=True)
        return []
    prompt = REMOTE_PROMPT.format(count=count, seeds="；".join(seeds[:20]))
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.8,
        "max_tokens": max(800, count * 80),
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    start, end = content.find("["), content.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("remote response did not contain a JSON array")
    items = json.loads(content[start:end + 1])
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
    print(f"remote-generate got {len(rows)} rows", flush=True)
    return rows


def command_action(command: str) -> str | None:
    cmd = command.strip().lower()
    if not cmd:
        return None
    if cmd in WRITE_COMMANDS or any(token in cmd for token in ("send", "type", "reply", "input", "write")):
        return "write"
    if cmd in READ_COMMANDS or any(token in cmd for token in ("read", "mention", "list", "inspect", "get", "view", "show")):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default=None)
    parser.add_argument("--episodes", default="")
    parser.add_argument("--telemetry", default="")
    parser.add_argument("--remote-generate", type=int, default=0)
    args = parser.parse_args()

    rows: list[dict] = []
    if args.episodes:
        rows += episode_examples(Path(args.episodes))
    if args.telemetry:
        rows += telemetry_examples(Path(args.telemetry))
    if args.remote_generate > 0:
        seeds = [row["text"] for row in rows[:30]]
        rows += remote_examples(args.remote_generate, seeds)
    # Deduplicate by text (keep first); count groups for split isolation hygiene.
    seen: dict[str, dict] = {}
    for row in rows:
        key = row["text"].strip().lower()
        if key and key not in seen:
            seen[key] = row
    rows = list(seen.values())
    print("extra rows", len(rows), Counter((r["route"], r["action"]) for r in rows), flush=True)

    version = args.version or f"cua-heads-evolve-{len(rows)}"
    if args.episodes or rows:
        dest = CANDIDATES / version
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "evolved_inputs.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    report = train_all(version, extra=rows)
    print("gates", report["gates"], "candidate", CANDIDATES / version, flush=True)


if __name__ == "__main__":
    main()
