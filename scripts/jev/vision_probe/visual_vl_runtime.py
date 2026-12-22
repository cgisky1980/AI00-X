"""Qwen3.5 / Qwen3-VL / DeskForge 视觉定位运行时（CUA sidecar）：ground / remember / status。

与 visual_jev_runtime.py 使用相同的 JSON-lines 协议（stdin 一行 JSON，stdout 一行 JSON），
后端为 llama.cpp 的 OpenAI 兼容 llama-server（/v1/chat/completions），已验证模型：
  DeskForge-Qwen3.5-4B Q4_K_M（默认；桌面 GUI grounding，输出 pyautogui.click(x=0..1, y=0..1)）
  Qwen3.5-2B / 0.8B / 4B Q8 GGUF + F16 mmproj（需 enable_thinking=false）
  Qwen3-VL-4B-Instruct Q4_K_M + Q8 mmproj（本地 E:\\models\\flux3-klein\\text_encoders）
  Qwen4-35B-A3B UD-Q3_K_XL 分片 + mmproj（E:\\models\\qwen4-35b-a3b-gguf；engram PLE 10.7GB 张量
  默认 lazy mmap 逐 token 读盘极慢，启动需 --load-mode none --lazy-mode off 常驻内存）

配置（优先级 CLI 参数 > 环境变量 CUA_RSI_VL_* > 配置文件 > 内置默认）：
  配置文件默认 ~/.cua/visual/vl_config.json（可用 --config / CUA_RSI_VL_CONFIG 覆盖），字段：
    url / llama_server / model / mmproj / profile("deskforge"|"generic"|"auto") / system_prompt /
    ngl / ctx / np / image_min_tokens / image_max_tokens / mmproj_offload / jinja / reasoning /
    extra_args / confidence / threshold / request_timeout
  profile=deskforge（模型路径含 deskforge 时 auto 自动选中）：system=system_prompt.txt，
  user=截图 + "Task: ... Actions already taken: ... Next action:"，输出 pyautogui 坐标（0~1）。
  profile=generic：要求模型输出 0-1000 整数 bbox/点，兼容 Qwen3.5/Qwen3-VL/Qwen4。

行为：
  ground   整张截图发给 VL 模型，解析预测框/点并折算归一化 bbox / 像素 bbox / 中心点；
           若请求带 candidates，则把预测中心吸附到覆盖它的候选（无覆盖时取 IoU 最大的候选），
           返回与 JEV 运行时兼容的字段。
  remember VL 后端无样例记忆（状态在模型权重内），返回 stored=false 的同构响应。
  status   返回后端 URL、profile、服务健康状态、模型信息。

自动启动：/health 不通且解析出 llama_server + model 时，按配置参数拉起 llama-server
（退出时关闭）；也可外部常驻服务，用 url（默认 http://127.0.0.1:18080）连接；
未配置 llama_server 时会自动查找 client/target/release/runtime/llama/*/llama-server.exe。

效率提示（client/ 下）：
  uv run --no-project --with pillow --default-index https://pypi.org/simple \
    python scripts/jev/vision_probe/visual_vl_runtime.py --serve
"""
from __future__ import annotations

import argparse
import atexit
import base64
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

from PIL import Image

HERE = Path(__file__).resolve().parent
CLIENT = Path(__file__).resolve().parents[3]


def norm_l2_key(text: str) -> str:
    return str(text).strip().lower().replace("_", " ")


def discover_llama_server() -> str:
    cands = sorted(CLIENT.glob("target/release/runtime/llama/*/llama-server.exe"))
    if not cands:
        cands = sorted(CLIENT.glob("target/release/runtime/llama/*/llama-server"))
    if not cands:
        return ""
    cands.sort(key=lambda p: ("cuda" in str(p).lower(), p.parent.name), reverse=True)
    return str(cands[0])


def load_config_file(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        print(f"[visual-vl] ignore config {path}: not a JSON object", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"[visual-vl] ignore invalid config {path}: {exc}", file=sys.stderr, flush=True)
    return {}


def pick_value(cli_value, env_name: str, cfg: dict, key: str, default):
    if cli_value is not None:
        return cli_value
    env_val = os.environ.get(env_name) if env_name else None
    if env_val not in (None, ""):
        return env_val
    cfg_val = cfg.get(key) if isinstance(cfg, dict) else None
    if cfg_val not in (None, ""):
        return cfg_val
    return default


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def as_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class VisualVlRuntime:
    def __init__(self, url: str = "http://127.0.0.1:18080", llama_server: str = "",
                 model: str = "", mmproj: str = "", port: int = 0, ngl: int = 99, ctx: int = 16384,
                 image_min_tokens: int = 1024, image_max_tokens: int = 0, n_parallel: int = 0,
                 jinja: bool = False, reasoning: str = "", mmproj_offload: bool = False,
                 extra_args: list | None = None, profile: str = "auto",
                 system_prompt_path: str = "", confidence: float = 0.8,
                 default_threshold: float = 0.6, request_timeout: float = 180.0,
                 config_path: str = ""):
        self.url = url.rstrip("/")
        self.llama_server = llama_server
        self.model = model
        self.mmproj = mmproj
        self.port = int(port or self._url_port())
        self.ngl = int(ngl)
        self.ctx = int(ctx)
        self.image_min_tokens = int(image_min_tokens)
        self.image_max_tokens = int(image_max_tokens)
        self.n_parallel = int(n_parallel)
        self.jinja = bool(jinja)
        self.reasoning = str(reasoning or "")
        self.mmproj_offload = bool(mmproj_offload)
        self.extra_args = [str(a) for a in (extra_args or [])]
        self.confidence = float(confidence)
        self.default_threshold = float(default_threshold)
        self.request_timeout = float(request_timeout)
        self.config_path = config_path
        self._proc: subprocess.Popen | None = None

        prof = str(profile or "auto").strip().lower()
        if prof not in ("deskforge", "generic"):
            prof = "deskforge" if ("deskforge" in str(model).lower() or
                                   (system_prompt_path and Path(system_prompt_path).exists())) else "generic"
        self.profile = prof
        self.system_prompt_path = Path(system_prompt_path) if system_prompt_path else None
        if self.profile == "deskforge" and not self.system_prompt_path and model:
            near = Path(model).parent / "system_prompt.txt"
            if near.exists():
                self.system_prompt_path = near
        self.system_prompt = ""
        if self.profile == "deskforge":
            if not (self.system_prompt_path and self.system_prompt_path.exists()):
                raise RuntimeError(
                    f"DeskForge profile 需要 system_prompt.txt（当前：{self.system_prompt_path or '未指定'}）")
            self.system_prompt = self.system_prompt_path.read_text(encoding="utf-8").strip()
        self._log(f"ready url={self.url} profile={self.profile} auto_start={bool(llama_server and model)} "
                  f"model={Path(model).name if model else ''} config={config_path or '(none)'} "
                  f"confidence={self.confidence} threshold={self.default_threshold}")

    @staticmethod
    def _log(msg: str) -> None:
        print(f"[visual-vl] {msg}", file=sys.stderr, flush=True)

    def _url_port(self) -> int:
        m = re.search(r":(\d+)(?:/|$)", self.url)
        return int(m.group(1)) if m else 18080

    # ---------- server management ----------
    def health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=2) as resp:
                data = json.loads(resp.read().decode() or "{}")
            return str(data.get("status", "")).lower() == "ok"
        except Exception:
            return False

    def server_args(self) -> list[str]:
        argv = [self.llama_server, "-m", self.model]
        if self.mmproj:
            argv += ["--mmproj", self.mmproj]
        argv += ["-ngl", str(self.ngl), "-c", str(self.ctx)]
        if self.n_parallel > 0:
            argv += ["-np", str(self.n_parallel)]
        if self.jinja:
            argv += ["--jinja"]
        if self.reasoning:
            argv += ["--reasoning", self.reasoning]
        if self.image_min_tokens > 0:
            argv += ["--image-min-tokens", str(self.image_min_tokens)]
        if self.image_max_tokens > 0:
            argv += ["--image-max-tokens", str(self.image_max_tokens)]
        if self.mmproj_offload:
            argv += ["--mmproj-offload"]
        argv += ["--host", "127.0.0.1", "--port", str(self.port)]
        argv += self.extra_args
        return argv

    def ensure_server(self) -> None:
        if self.health():
            return
        if not (self.llama_server and self.model):
            raise RuntimeError(
                f"VL 后端不可用：{self.url}/health 不通，且未解析出 llama_server / model（配置 {self.config_path or '默认'} 或 CUA_RSI_VL_* 环境变量）")
        if self._proc is not None and self._proc.poll() is None:
            self._wait_health()
            return
        if not Path(self.llama_server).exists():
            raise RuntimeError(f"VL 后端 llama-server 不存在：{self.llama_server}")
        if not Path(self.model).exists():
            raise RuntimeError(f"VL 后端模型文件不存在：{self.model}")
        if self.mmproj and not Path(self.mmproj).exists():
            raise RuntimeError(f"VL 后端 mmproj 文件不存在：{self.mmproj}")
        argv = self.server_args()
        self._log(f"starting llama-server: {' '.join(argv)}")
        self._proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        atexit.register(self.shutdown_server)
        self._wait_health()

    def _wait_health(self, timeout: float = 180.0) -> None:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"VL 后端 llama-server 启动后退出，exit={self._proc.returncode}")
            if self.health():
                self._log(f"llama-server ready in {time.perf_counter() - t0:.1f}s")
                return
            time.sleep(0.5)
        raise RuntimeError(f"VL 后端 llama-server 在 {timeout:.0f}s 内未就绪：{self.url}")

    def shutdown_server(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    # ---------- VL call ----------
    def _chat(self, prompt: str, image_bytes: bytes, max_tokens: int = 64,
              system_prompt: str | None = None, disable_thinking: bool = True) -> tuple[str, float]:
        b64 = base64.b64encode(image_bytes).decode()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
            {"type": "text", "text": prompt},
        ]})
        payload = {
            "model": "qwen3.5",
            "temperature": 0,
            "max_tokens": int(max_tokens),
            "messages": messages,
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(f"{self.url}/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                out = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise RuntimeError(f"VL 后端 HTTP {exc.code}: {detail}") from exc
        msg = (out.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
        return str(content).strip(), time.perf_counter() - t0

    @staticmethod
    def _parse_box_or_point(resp: str) -> tuple[list[float] | None, str]:
        """解析模型输出的 0-1000 坐标（bbox 或点），返回归一化 bbox 与解析模式。"""
        # 忽略紧贴字母/下划线的数字（如 Qwen4 返回 {"bbox_2d": [..]} 里的 2）
        nums = [float(v) for v in re.findall(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?", resp)]
        if len(nums) < 2:
            return None, "unparsed"
        scale = 1.0 if max(nums[:4]) <= 1.5 else 1000.0
        if len(nums) >= 4:
            x1, y1, x2, y2 = [v / scale for v in nums[:4]]
            if x2 <= x1 and y2 <= y1 and abs(x2 - x1) < 1e-6 and abs(y2 - y1) < 1e-6:
                # 退化框（模型把点写成 [x,y,x,y]）：按点处理
                px, py = min(max(x1, 0.0), 1.0), min(max(y1, 0.0), 1.0)
                return [max(0.0, px - 0.01), max(0.0, py - 0.01), min(1.0, px + 0.01), min(1.0, py + 0.01)], "point"
            x1, y1, x2, y2 = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
            x1, y1 = min(max(x1, 0.0), 1.0), min(max(y1, 0.0), 1.0)
            x2, y2 = min(max(x2, 0.0), 1.0), min(max(y2, 0.0), 1.0)
            if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
                return None, "degenerate"
            return [x1, y1, x2, y2], "bbox"
        px, py = min(max(nums[0] / scale, 0.0), 1.0), min(max(nums[1] / scale, 0.0), 1.0)
        return [max(0.0, px - 0.01), max(0.0, py - 0.01), min(1.0, px + 0.01), min(1.0, py + 0.01)], "point"

    @staticmethod
    def _parse_deskforge(resp: str) -> tuple[list[float] | None, str]:
        """解析 DeskForge 输出的 pyautogui 调用（x=, y= 为 0~1 小数，必要时兼容 0~1000）。"""
        mx = re.search(r"(?<![A-Za-z0-9_])x\s*=\s*(-?\d+(?:\.\d+)?)", resp, re.I)
        my = re.search(r"(?<![A-Za-z0-9_])y\s*=\s*(-?\d+(?:\.\d+)?)", resp, re.I)
        if mx and my:
            x, y = float(mx.group(1)), float(my.group(1))
            if max(abs(x), abs(y)) > 1.5:
                x, y = x / 1000.0, y / 1000.0
            x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
            act = re.match(r"\s*(?:pyautogui|computer)\.(\w+)", resp)
            mode = f"deskforge:{act.group(1)}" if act else "deskforge"
            return [max(0.0, x - 0.01), max(0.0, y - 0.01), min(1.0, x + 0.01), min(1.0, y + 0.01)], mode
        return VisualVlRuntime._parse_box_or_point(resp)

    @staticmethod
    def _iou(a, b) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        aa = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
        bb = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / max(1e-9, aa + bb - inter)

    def _decode_image(self, req: dict) -> tuple[Image.Image, bytes]:
        if req.get("image_path"):
            data = Path(req["image_path"]).read_bytes()
        else:
            raw = req.get("image_base64")
            if not raw:
                raise ValueError("需要 image_path 或 image_base64")
            if isinstance(raw, str) and raw.startswith("data:"):
                raw = raw.split(",", 1)[1]
            data = base64.b64decode(raw)
        with Image.open(io.BytesIO(data)) as im:
            return im.convert("RGB"), data

    @staticmethod
    def _target_text(req: dict) -> tuple[str, str]:
        if req.get("target_text"):
            raw = str(req["target_text"])
        else:
            instruction = str(req.get("instruction", ""))
            m = re.search(r"「(.+?)」", instruction)
            raw = m.group(1) if m else instruction
        raw = raw.strip()
        return raw, norm_l2_key(raw)

    @staticmethod
    def _candidates(req: dict, W: int, H: int) -> list[dict]:
        out = []
        for item in req.get("candidates") or []:
            if isinstance(item, (list, tuple)) and len(item) == 4:
                bbox, text = [float(v) for v in item], ""
            elif isinstance(item, dict):
                if "box_px" in item:
                    x0, y0, x1, y1 = [float(v) for v in item["box_px"]]
                    bbox, text = [x0 / W, y0 / H, x1 / W, y1 / H], str(item.get("text") or "")
                elif "bbox" in item:
                    bbox, text = [float(v) for v in item["bbox"]], str(item.get("text") or "")
                else:
                    continue
            else:
                continue
            if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                out.append({"bbox": [max(0.0, min(1.0, v)) for v in bbox], "text": text})
        return out

    # ---------- actions ----------
    def status(self, req=None):
        healthy = self.health()
        return {
            "ok": True, "action": "status", "backend": "vl",
            "model": {"backend": "llama.cpp llama-server", "url": self.url, "model": self.model,
                      "mmproj": self.mmproj, "profile": self.profile,
                      "managed": self._proc is not None, "config": self.config_path},
            "server_healthy": healthy, "device": "llama-server",
            "memory_exemplars": 0, "memory_names": 0, "memory_path": "",
            "ocr_enabled": False, "default_threshold": self.default_threshold,
            "parse_confidence": self.confidence,
            "profile": self.profile,
            "system_prompt": str(self.system_prompt_path) if self.system_prompt_path else "",
            "llama_args": self.server_args() if (self.llama_server and self.model) else [],
        }

    def ground(self, req: dict):
        req = req or {}
        img, img_bytes = self._decode_image(req)
        W, H = img.size
        instruction = str(req.get("instruction") or "")
        target_text, target_key = self._target_text(req)
        if not target_text and not instruction:
            raise ValueError("ground 需要 instruction 或 target_text")
        self.ensure_server()
        if self.profile == "deskforge":
            task = instruction or f"点击「{target_text}」"
            prompt = (f"Task: {task}\n\nActions already taken:\n"
                      "(none -- this is the first step)\n\nNext action:")
            resp, dt = self._chat(prompt, img_bytes, 128, system_prompt=self.system_prompt,
                                  disable_thinking=False)
            vl_bbox, parse_mode = self._parse_deskforge(resp)
        else:
            if instruction and target_text and target_text not in instruction:
                instr = f"{instruction}（目标控件：{target_text}）"
            else:
                instr = instruction or f"点击「{target_text}」"
            prompt = (f"用户指令：{instr}\n请在截图中找到用户指令要操作的控件，输出该控件的边界框 [x1,y1,x2,y2]，"
                      "x1,y1,x2,y2 为 0 到 1000 的整数（左上为原点，x 向右，y 向下）。只输出坐标，不要输出其他内容。")
            resp, dt = self._chat(prompt, img_bytes, 64)
            vl_bbox, parse_mode = self._parse_box_or_point(resp)
        if vl_bbox is None:
            raise ValueError(f"VL 未返回可解析坐标（{parse_mode}）: {resp[:120]}")
        candidates = self._candidates(req, W, H)
        selected = -1
        out_cands = []
        bbox = vl_bbox
        snap_mode = "vl_direct"
        if candidates:
            vcx, vcy = (vl_bbox[0] + vl_bbox[2]) / 2, (vl_bbox[1] + vl_bbox[3]) / 2
            best_i, best_iou = -1, 0.0
            for idx, c in enumerate(candidates):
                bb = c["bbox"]
                if bb[0] <= vcx <= bb[2] and bb[1] <= vcy <= bb[3]:
                    best_i, best_iou = idx, 1.0
                    break
                iou = self._iou(vl_bbox, bb)
                if iou > best_iou:
                    best_i, best_iou = idx, iou
            if best_i >= 0 and best_iou > 0:
                selected = best_i
                bbox = candidates[best_i]["bbox"]
                snap_mode = "vl_direct+snap"
            for idx, c in enumerate(candidates):
                x0, y0, x1, y1 = c["bbox"]
                out_cands.append({
                    "index": idx, "bbox": [round(float(v), 5) for v in c["bbox"]],
                    "center_px": [round((x0 + x1) / 2 * W, 1), round((y0 + y1) / 2 * H, 1)],
                    "bbox_px": [round(x0 * W, 1), round(y0 * H, 1), round(x1 * W, 1), round(y1 * H, 1)],
                    "prob": self.confidence if idx == selected else 0.0,
                    "ocr_text": c["text"][:160], "evidence": {"source": "vl"},
                })
            if selected < 0:
                out_cands = sorted(out_cands, key=lambda c: -self._iou(vl_bbox, c["bbox"]))[:8]
        x0, y0, x1, y1 = bbox
        center_px = [round((x0 + x1) / 2 * W, 1), round((y0 + y1) / 2 * H, 1)]
        threshold = float(req.get("threshold", self.default_threshold))
        confidence = self.confidence
        return {
            "ok": True, "action": "ground", "backend": "vl", "profile": self.profile,
            "target_text": target_text or instruction, "target_key": target_key,
            "selected": selected, "bbox": [round(float(v), 5) for v in bbox],
            "center_px": center_px,
            "bbox_px": [round(x0 * W, 1), round(y0 * H, 1), round(x1 * W, 1), round(y1 * H, 1)],
            "confidence": round(confidence, 4), "margin": 0.0,
            "threshold": threshold, "needs_teacher": bool(confidence < threshold),
            "image_size": [W, H], "num_candidates": len(candidates),
            "candidate_info": {"source": snap_mode, "vl_bbox": [round(v, 5) for v in vl_bbox],
                               "parse_mode": parse_mode, "raw_response": resp[:160],
                               "elapsed_ms": int(dt * 1000)},
            "vl_bbox": [round(v, 5) for v in vl_bbox],
            "memory": {"seen": False, "exemplars": 0, "names": 0},
            "candidates": out_cands[: min(len(out_cands), 8)],
            "model": {"backend": "llama.cpp llama-server", "url": self.url, "profile": self.profile,
                      "model": Path(self.model).name if self.model else ""},
            "raw_response": resp[:200], "elapsed_ms": int(dt * 1000),
        }

    def remember(self, req: dict):
        req = req or {}
        target_text, target_key = self._target_text(req)
        if not target_text:
            raise ValueError("remember 需要 target_text 或 instruction")
        return {
            "ok": True, "action": "remember", "backend": "vl", "profile": self.profile,
            "stored": False, "key": target_key, "display": target_text,
            "deduplicated": False, "exemplars_for_name": 0,
            "memory_exemplars": 0, "memory_names": 0, "memory_path": "",
            "note": "VL 后端无样例记忆（依赖模型本身泛化）；remember 不存储，继续使用 ground 即可。",
        }

    def dispatch(self, req: dict) -> dict:
        action = str((req or {}).get("action") or "").lower()
        if action == "status":
            return self.status(req)
        if action == "ground":
            return self.ground(req)
        if action == "remember":
            return self.remember(req)
        return {"ok": False, "error": f"unknown action: {action or '(empty)'}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true", help="persistent JSON-lines mode")
    parser.add_argument("--config",
                        default=os.environ.get("CUA_RSI_VL_CONFIG") or
                        str(Path.home() / ".cua" / "visual" / "vl_config.json"))
    parser.add_argument("--url", default=None)
    parser.add_argument("--llama-server", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--mmproj", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--ngl", type=int, default=None)
    parser.add_argument("--ctx", type=int, default=None)
    parser.add_argument("--np", type=int, default=None)
    parser.add_argument("--jinja", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--reasoning", default=None)
    parser.add_argument("--image-min-tokens", type=int, default=None)
    parser.add_argument("--image-max-tokens", type=int, default=None)
    parser.add_argument("--mmproj-offload", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--request-timeout", type=float, default=None)
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config_file(cfg_path)
    llama_server = str(pick_value(args.llama_server, "CUA_RSI_VL_LLAMA_SERVER", cfg, "llama_server", "")
                       or discover_llama_server())
    runtime = VisualVlRuntime(
        url=str(pick_value(args.url, "CUA_RSI_VL_URL", cfg, "url", "http://127.0.0.1:18080")),
        llama_server=llama_server,
        model=str(pick_value(args.model, "CUA_RSI_VL_MODEL", cfg, "model", "")),
        mmproj=str(pick_value(args.mmproj, "CUA_RSI_VL_MMPROJ", cfg, "mmproj", "")),
        port=as_int(pick_value(args.port, "CUA_RSI_VL_PORT", cfg, "port", 0), 0),
        ngl=as_int(pick_value(args.ngl, "CUA_RSI_VL_NGL", cfg, "ngl", 99), 99),
        ctx=as_int(pick_value(args.ctx, "CUA_RSI_VL_CTX", cfg, "ctx", 16384), 16384),
        image_min_tokens=as_int(pick_value(args.image_min_tokens, "CUA_RSI_VL_IMAGE_MIN_TOKENS", cfg,
                                           "image_min_tokens", 1024), 1024),
        image_max_tokens=as_int(pick_value(args.image_max_tokens, "CUA_RSI_VL_IMAGE_MAX_TOKENS", cfg,
                                           "image_max_tokens", 0), 0),
        n_parallel=as_int(pick_value(args.np, "CUA_RSI_VL_NP", cfg, "np", 0), 0),
        jinja=as_bool(pick_value(args.jinja, "CUA_RSI_VL_JINJA", cfg, "jinja", False)),
        reasoning=str(pick_value(args.reasoning, "CUA_RSI_VL_REASONING", cfg, "reasoning", "")),
        mmproj_offload=as_bool(pick_value(args.mmproj_offload, "CUA_RSI_VL_MMPROJ_OFFLOAD", cfg,
                                          "mmproj_offload", False)),
        extra_args=cfg.get("extra_args") if isinstance(cfg.get("extra_args"), list) else [],
        profile=str(pick_value(args.profile, "CUA_RSI_VL_PROFILE", cfg, "profile", "auto")),
        system_prompt_path=str(pick_value(args.system_prompt, "CUA_RSI_VL_SYSTEM_PROMPT", cfg,
                                          "system_prompt", "")),
        confidence=as_float(pick_value(args.confidence, "CUA_RSI_VL_CONFIDENCE", cfg, "confidence", 0.8), 0.8),
        default_threshold=as_float(pick_value(args.threshold, "CUA_RSI_VISUAL_THRESHOLD", cfg,
                                              "threshold", 0.6), 0.6),
        request_timeout=as_float(pick_value(args.request_timeout, "CUA_RSI_VL_TIMEOUT", cfg,
                                            "request_timeout", 180), 180),
        config_path=str(cfg_path) if cfg_path.exists() else "",
    )

    if args.serve:
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                req_id = None
                try:
                    req = json.loads(line)
                    req_id = req.get("id") if isinstance(req, dict) else None
                    res = runtime.dispatch(req if isinstance(req, dict) else {})
                except Exception as exc:
                    res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                if req_id is not None:
                    res["id"] = req_id
                sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        finally:
            runtime.shutdown_server()
        return

    try:
        req = json.loads(sys.stdin.read() or "{}")
        res = runtime.dispatch(req)
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        runtime.shutdown_server()
    sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
