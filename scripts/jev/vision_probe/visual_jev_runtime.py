"""视觉 JEV 本地推理运行时（CUA sidecar）：ground / remember / status。

模型 = SigLIP2-base 视觉塔 + 文本塔 + 视觉样例记忆（按目标名检索，无 RWKV 依赖）+ OCR 匹配 +
几何 + 融合 MLP 头（checkpoint 由 train_jev_fusion.py 产出，feature_names 动态对齐）。

输入协议（一行 JSON）：
  {"action":"status"}
  {"action":"ground","instruction":"点击保存按钮","target_text":"保存",
   "image_path":"...png" | "image_base64":"...",
   "candidates":[{"bbox":[x0,y0,x1,y1] 归一化} | {"box_px":[..]}],   # 省略则用全图 OCR 文本框自动作候选
   "threshold":0.6, "max_candidates":24}
  {"action":"remember","target_text":"Save","instruction":"点击保存",
   "image_path":... , "bbox":[..] | "box_px":[..] | "click":{"x":..,"y":..,"width":48,"height":48},
   "source":"teacher"}
运行模式：
  单次：stdin 读一个 JSON，stdout 输出一个 JSON。
  常驻：`--serve`（stdout 每行一个 JSON 响应，带原样 id；stderr 为日志）。
默认路径（可用 --vision-dir/--checkpoint/--memory 或环境变量 CUA_RSI_VISUAL_* 覆盖）：
  vision_dir = client/.ai00-x-dev/eval/vision-probe/weights/siglip2-base-patch16-384
  checkpoint = client/.ai00-x-dev/eval/vision-probe/jev/fusion_osatlas_all_ocr_check/fusion_head.pt
  memory     = ~/.cua/visual/memory.npz
效率提示：在 client/ 下用 uv 运行：
  uv run --no-project --with torch --with torchvision --with transformers --with safetensors \
    --with pillow --with numpy --with rapidocr-onnxruntime --default-index https://pypi.org/simple \
    --index https://download.pytorch.org/whl/cu128 python scripts/jev/vision_probe/visual_jev_runtime.py --serve
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
CLIENT = Path(__file__).resolve().parents[3]
BASE = CLIENT / ".ai00-x-dev" / "eval" / "vision-probe"
sys.path.insert(0, str(HERE))

from eval_ocr_features import candidate_ocr_text, ocr_parts_score, text_sim  # noqa: E402
from extract_jev_crops import crop_with_margin  # noqa: E402


def norm_l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def name_key(text: str) -> str:
    return str(text).strip().lower().replace("_", " ")


class FusionHeadRuntime(nn.Module):
    """与 train_jev_fusion.FusionHead 完全一致的结构（不依赖训练脚本的额外参数）。"""
    def __init__(self, d_in: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 32), nn.GELU(), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class VisualJevRuntime:
    def __init__(self, vision_dir: Path, checkpoint: Path, memory_path: Path,
                 device: str | None = None, max_side: int = 2560, ocr_max_side: int = 1024,
                 crop_margin: float = 0.15, use_ocr: bool = True, default_threshold: float = 0.6):
        from transformers import AutoImageProcessor, AutoTokenizer, SiglipModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.max_side = int(max_side)
        self.ocr_max_side = int(ocr_max_side)
        self.crop_margin = float(crop_margin)
        self.default_threshold = float(default_threshold)
        self.memory_path = Path(memory_path)
        self.vision_dir = Path(vision_dir)
        self.checkpoint_path = Path(checkpoint)

        t0 = time.perf_counter()
        self.processor = AutoImageProcessor.from_pretrained(str(self.vision_dir))
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.vision_dir))
        self.model = SiglipModel.from_pretrained(str(self.vision_dir)).to(self.device).eval()
        self.model.to(dtype=self.dtype)
        self.text_model = self.model.text_model

        ck = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.feature_names = list(ck["feature_names"])
        cargs = ck.get("args", {}) or {}
        self.temperature = float(ck.get("temperature", 1.0))
        self.head = FusionHeadRuntime(len(self.feature_names), hidden=int(cargs.get("hidden", 64)),
                                      dropout=float(cargs.get("dropout", 0.2))).to(self.device)
        self.head.load_state_dict(ck["state_dict"])
        self.head.eval()
        self.feat_mean = np.asarray(ck["feat_mean"], dtype=np.float32)
        self.feat_std = np.asarray(ck["feat_std"], dtype=np.float32)
        self.model_meta = {"checkpoint": str(self.checkpoint_path), "best_epoch": ck.get("best_epoch"),
                           "temperature": self.temperature, "features": len(self.feature_names)}

        self._ocr = None
        self.ocr_enabled = bool(use_ocr)
        self._name = []          # list[str] normalized key per exemplar
        self._display = []       # list[str] original display text per exemplar
        self._crops = np.zeros((0, 0), dtype=np.float16)  # (M,D) l2-normalized
        self._sources = []
        self._bank: dict[str, np.ndarray] = {}
        self._bank_display: dict[str, str] = {}
        self._name_emb: dict[str, np.ndarray] | None = None
        self._load_memory()
        self._log(f"ready device={self.device} load={time.perf_counter() - t0:.1f}s "
                  f"feat={len(self.feature_names)} memory_ex={len(self._name)} names={len(self._bank)}")

    @staticmethod
    def _log(msg: str) -> None:
        print(f"[visual-jev] {msg}", file=sys.stderr, flush=True)

    # ---------- models ----------
    def _get_ocr(self):
        if not self.ocr_enabled:
            return None
        if self._ocr is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._ocr = RapidOCR(intra_op_num_threads=8, inter_op_num_threads=1, use_cls=False)
            except Exception as exc:  # pragma: no cover - optional dependency
                self._log(f"ocr disabled: {exc}")
                self.ocr_enabled = False
        return self._ocr

    def encode_texts(self, texts: list[str], batch: int = 64) -> np.ndarray:
        torch = self.torch
        F = torch.nn.functional
        embs = []
        with torch.no_grad():
            for off in range(0, len(texts), batch):
                enc = self.tokenizer(texts[off:off + batch], padding=True, truncation=True,
                                     max_length=64, return_tensors="pt")
                ids = enc["input_ids"].to(self.device)
                mask = (ids != self.tokenizer.pad_token_id).long()
                hidden = self.text_model(input_ids=ids, attention_mask=mask).last_hidden_state
                pos = mask.sum(dim=1) - 1
                pooled = self.text_model.head(hidden[torch.arange(ids.shape[0], device=self.device), pos])
                embs.append(F.normalize(pooled.float(), dim=-1).cpu())
        return torch.cat(embs, dim=0).numpy().astype(np.float32)

    def encode_crops(self, img: Image.Image, bboxes_norm: list[list[float]]) -> np.ndarray:
        torch = self.torch
        crops = [crop_with_margin(img, b, self.crop_margin) for b in bboxes_norm]
        outs = []
        with torch.inference_mode():
            for off in range(0, len(crops), 64):
                pixel = self.processor(images=crops[off:off + 64], return_tensors="pt")["pixel_values"]
                pixel = pixel.to(self.device, dtype=self.dtype)
                pooled = self.model.vision_model(pixel_values=pixel).pooler_output
                outs.append(pooled.float().cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    def _ocr_boxes(self, img: Image.Image) -> list[dict]:
        ocr = self._get_ocr()
        if ocr is None:
            return []
        work = img.copy()
        if self.ocr_max_side:
            work.thumbnail((self.ocr_max_side, self.ocr_max_side))
        arr = np.asarray(work)
        res, _ = ocr(arr)
        W, H = work.size
        boxes = []
        for box, txt, score in (res or []):
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            boxes.append({"box": [min(xs) / W, min(ys) / H, max(xs) / W, max(ys) / H],
                          "text": str(txt), "score": float(score)})
        return boxes

    # ---------- memory ----------
    def _load_memory(self) -> None:
        p = self.memory_path
        if not p.exists():
            self._name, self._display, self._crops, self._sources = [], [], np.zeros((0, 0), np.float16), []
            self._rebuild_bank()
            return
        z = np.load(p, allow_pickle=False)
        names = [str(x) for x in z["names"].tolist()]
        display = [str(x) for x in z["display"].tolist()] if "display" in z else names
        crops = z["crops"].astype(np.float16)
        sources = [str(x) for x in z["sources"].tolist()] if "sources" in z else ["memory"] * len(names)
        if len(names) != len(crops):
            raise ValueError(f"memory file corrupt: names {len(names)} != crops {len(crops)}")
        self._name, self._display, self._crops, self._sources = names, display, crops, sources
        self._rebuild_bank()

    def _rebuild_bank(self) -> None:
        self._bank = {}
        self._bank_display = {}
        self._name_emb = None
        if not len(self._name):
            return
        crops = norm_l2(self._crops.astype(np.float32))
        tmp: dict[str, list[int]] = {}
        for idx, key in enumerate(self._name):
            tmp.setdefault(key, []).append(idx)
            self._bank_display.setdefault(key, self._display[idx])
        for key, idxs in tmp.items():
            self._bank[key] = crops[idxs]

    def _save_memory(self) -> None:
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.memory_path.with_name(self.memory_path.name + ".tmp.npz")
        np.savez(tmp, names=np.array(self._name, dtype=str),
                 display=np.array(self._display, dtype=str),
                 crops=self._crops.astype(np.float16),
                 sources=np.array(self._sources, dtype=str))
        os.replace(tmp, self.memory_path)

    def _ensure_name_emb(self) -> None:
        if self._name_emb is not None:
            return
        keys = [k for k in self._bank.keys() if k]
        if not keys:
            self._name_emb = {}
            return
        displays = [self._bank_display.get(k, k) for k in keys]
        embs = self.encode_texts(displays)
        self._name_emb = {k: embs[i] for i, k in enumerate(keys)}

    # ---------- helpers ----------
    def _decode_image(self, req: dict) -> Image.Image:
        if req.get("image_path"):
            with Image.open(req["image_path"]) as im:
                return im.convert("RGB")
        raw = req.get("image_base64")
        if not raw:
            raise ValueError("需要 image_path 或 image_base64")
        if isinstance(raw, str) and raw.startswith("data:"):
            raw = raw.split(",", 1)[1]
        data = base64.b64decode(raw)
        with Image.open(io.BytesIO(data)) as im:
            return im.convert("RGB")

    @staticmethod
    def _target_text(req: dict) -> tuple[str, str]:
        if req.get("target_text"):
            raw = str(req["target_text"])
        else:
            instruction = str(req.get("instruction", ""))
            m = re.search(r"「(.+?)」", instruction)
            raw = m.group(1) if m else instruction
        raw = raw.strip()
        return raw, name_key(raw)

    @staticmethod
    def _candidate_bboxes(req: dict, W: int, H: int, ocr_boxes: list[dict], max_candidates: int):
        cands = req.get("candidates")
        out = []
        if cands:
            for item in cands:
                if isinstance(item, (list, tuple)) and len(item) == 4:
                    bbox = [float(v) for v in item]
                    text = ""
                elif isinstance(item, dict):
                    if "box_px" in item:
                        x0, y0, x1, y1 = [float(v) for v in item["box_px"]]
                        bbox = [x0 / W, y0 / H, x1 / W, y1 / H]
                    elif "bbox" in item:
                        bbox = [float(v) for v in item["bbox"]]
                    else:
                        continue
                    text = str(item.get("text") or "")
                else:
                    continue
                if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                    out.append({"bbox": [max(0.0, min(1.0, v)) for v in bbox], "text": text})
        else:
            rows = [b for b in ocr_boxes if b["text"].strip()]
            rows.sort(key=lambda b: (round(b["box"][1], 3), b["box"][0]))
            for b in rows[:max(0, int(max_candidates))]:
                out.append({"bbox": [max(0.0, min(1.0, v)) for v in b["box"]], "text": b["text"]})
        return out

    def _feature_vector(self, cands, crop_norm, target_text, target_key, instruction,
                        ocr_boxes, tsq, tsf, ocr_scores):
        K = len(cands)
        mem = np.zeros(K, np.float32)
        top3 = np.zeros(K, np.float32)
        n_ex = 0
        seen = target_key in self._bank
        if seen:
            bank = self._bank[target_key]
            s = crop_norm @ bank.T
            mem = s.max(axis=1)
            kk = min(3, s.shape[1])
            top3 = np.sort(s, axis=1)[:, -kk:].mean(axis=1)
            n_ex = int(len(bank))
        sem = np.zeros(K, np.float32)
        if self._bank and self._name_emb:
            names = [k for k in self._bank.keys() if k in self._name_emb]
            if names:
                E = np.stack([self._name_emb[k] for k in names])
                q = self.encode_texts([target_text])[0]
                sims = E @ q
                if target_key in names:
                    sims[names.index(target_key)] = -1e9
                order = np.argsort(-sims)[:5]
                order = [j for j in order if sims[j] > 0]
                if order:
                    w = np.array([float(sims[j]) ** 2 for j in order], dtype=np.float32)
                    w = w / max(float(w.sum()), 1e-9)
                    for j, wj in zip(order, w):
                        sb = crop_norm @ self._bank[names[j]].T
                        sem += wj * sb.max(axis=1)

        ocr = np.asarray(ocr_scores, dtype=np.float32)
        geom = []
        for c in cands:
            x0, y0, x1, y1 = c["bbox"]
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            geom.append([cx, cy, w, h, w * h])
        geom = np.asarray(geom, dtype=np.float32)

        def rel(x):
            return x - x.mean(axis=1, keepdims=True) if x.ndim == 2 else x

        mem_rel = mem - mem.mean()
        sem_rel = sem - sem.mean()
        tsq_rel = tsq - tsq.mean()
        tsf_rel = tsf - tsf.mean()
        ocr_rel = ocr - ocr.mean()
        mem_z = mem_rel / (mem.std() + 1e-3)

        row = {
            "seen": 1.0 if seen else 0.0,
            "mem_row_max": float(mem.max()), "mem_row_mean": float(mem.mean()), "mem_row_std": float(mem.std()),
            "log_n_ex": float(np.log1p(n_ex)),
            "sem_row_max": float(sem.max()), "sem_row_std": float(sem.std()),
            "rsem_row_max": 0.0, "rsem_row_std": 0.0,
            "tsq_row_max": float(tsq.max()), "tsq_row_std": float(tsq.std()),
            "ocr_row_max": float(ocr.max()), "ocr_row_std": float(ocr.std()),
        }
        rows = []
        probs = {"mem": mem, "mem_top3": top3, "mem_rel": mem_rel, "mem_z": mem_z,
                 "sem": sem, "sem_rel": sem_rel, "tsq": tsq, "tsq_rel": tsq_rel,
                 "tsf": tsf, "tsf_rel": tsf_rel, "ocr": ocr, "ocr_rel": ocr_rel,
                 "ocr_hit": (ocr > 0.5).astype(np.float32)}
        for j in range(K):
            d = dict(row)
            for key, arr in probs.items():
                d[key] = float(arr[j])
            d["rsem"] = d["rsem_rel"] = 0.0
            d["cx"], d["cy"], d["w"], d["h"], d["area"] = [float(v) for v in geom[j]]
            rows.append(d)
        X = np.asarray([[d.get(name, 0.0) for name in self.feature_names] for d in rows], dtype=np.float32)
        return X, rows, {"seen": seen, "n_ex": n_ex}

    # ---------- actions ----------
    def status(self, req=None):
        return {
            "ok": True, "action": "status",
            "model": self.model_meta, "device": self.device,
            "vision_dir": str(self.vision_dir), "memory_path": str(self.memory_path),
            "memory_exemplars": len(self._name), "memory_names": len(self._bank),
            "ocr_enabled": bool(self.ocr_enabled), "default_threshold": self.default_threshold,
            "feature_names": self.feature_names,
        }

    def ground(self, req: dict):
        torch = self.torch
        req = req or {}
        img = self._decode_image(req)
        W, H = img.size
        instruction = str(req.get("instruction") or "")
        target_text, target_key = self._target_text(req)
        if not target_text:
            raise ValueError("ground 需要 instruction 或 target_text")
        work = img.copy()
        work.thumbnail((self.max_side, self.max_side))
        ocr_boxes = self._ocr_boxes(img)
        max_candidates = int(req.get("max_candidates", 24) or 24)
        cands = self._candidate_bboxes(req, W, H, ocr_boxes, max_candidates)
        if not cands:
            raise ValueError("没有候选框：请提供 candidates 或确保截图 OCR 能识别文本")
        bboxes = [c["bbox"] for c in cands]
        crop_raw = self.encode_crops(work, bboxes)
        crop_norm = norm_l2(crop_raw)
        tq = self.encode_texts([target_text])[0]
        tf = self.encode_texts([instruction or target_text])[0]
        tsq = crop_norm @ tq
        tsf = crop_norm @ tf

        ocr_scores = []
        cand_ocr_texts = []
        for c in cands:
            parts, _ = candidate_ocr_text(c["bbox"], ocr_boxes, pad=0.15)
            if c.get("text"):
                parts = list(parts) + [c["text"]]
            cand_ocr_texts.append(" | ".join(parts))
            score = ocr_parts_score(target_text, parts) if parts else 0.0
            if c.get("text"):
                score = max(score, text_sim(target_text, c["text"]))
            ocr_scores.append(score)

        self._ensure_name_emb()
        X, debug_rows, mem_info = self._feature_vector(
            cands, crop_norm, target_text, target_key, instruction, ocr_boxes, tsq, tsf, ocr_scores)
        Xn = (X - self.feat_mean[None, :]) / np.maximum(self.feat_std[None, :], 1e-6)
        with torch.no_grad():
            logits = self.head(torch.from_numpy(Xn.astype(np.float32)).to(self.device)).float().cpu().numpy()
        logits = logits * self.temperature
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        best = int(probs.argmax())
        margin = float(probs[best] - (np.sort(probs)[-2] if len(probs) > 1 else 0.0))
        threshold = float(req.get("threshold", self.default_threshold))
        needs_teacher = bool(probs[best] < threshold)
        out_cands = []
        order = np.argsort(-probs)
        for j in order:
            bb = cands[int(j)]["bbox"]
            x0, y0, x1, y1 = bb
            out_cands.append({
                "index": int(j), "bbox": [round(float(v), 5) for v in bb],
                "center_px": [round(float((x0 + x1) / 2 * W), 1), round(float((y0 + y1) / 2 * H), 1)],
                "bbox_px": [round(float(x0 * W), 1), round(float(y0 * H), 1), round(float(x1 * W), 1), round(float(y1 * H), 1)],
                "prob": round(float(probs[int(j)]), 4),
                "ocr_text": cand_ocr_texts[int(j)][:160],
                "evidence": {"mem": round(float(debug_rows[int(j)]["mem"]), 4),
                             "ocr": round(float(debug_rows[int(j)]["ocr"]), 4),
                             "textsim_q": round(float(debug_rows[int(j)]["tsq"]), 4)},
            })
        bb = cands[best]["bbox"]
        x0, y0, x1, y1 = bb
        center_px = [round(float((x0 + x1) / 2 * W), 1), round(float((y0 + y1) / 2 * H), 1)]
        return {
            "ok": True, "action": "ground",
            "target_text": target_text, "target_key": target_key,
            "selected": best, "bbox": [round(float(v), 5) for v in bb],
            "center_px": center_px,
            "bbox_px": [round(float(x0 * W), 1), round(float(y0 * H), 1), round(float(x1 * W), 1), round(float(y1 * H), 1)],
            "confidence": round(float(probs[best]), 4), "margin": round(margin, 4),
            "threshold": threshold, "needs_teacher": needs_teacher,
            "image_size": [W, H], "num_candidates": len(cands),
            "memory": {"seen": bool(mem_info["seen"]), "exemplars": int(mem_info["n_ex"]),
                       "names": len(self._bank)},
            "candidates": out_cands[: min(len(out_cands), 8)],
            "model": self.model_meta,
        }

    def remember(self, req: dict):
        req = req or {}
        img = self._decode_image(req)
        W, H = img.size
        target_text, target_key = self._target_text(req)
        if not target_text:
            raise ValueError("remember 需要 target_text 或 instruction")
        if req.get("box_px"):
            x0, y0, x1, y1 = [float(v) for v in req["box_px"]]
            bbox = [x0 / W, y0 / H, x1 / W, y1 / H]
        elif req.get("bbox"):
            bbox = [float(v) for v in req["bbox"]]
        elif req.get("click"):
            click = req["click"]
            cx, cy = float(click.get("x", click.get("0", 0))), float(click.get("y", click.get("1", 0)))
            bw, bh = float(req.get("width", click.get("width", 48))), float(req.get("height", click.get("height", 48)))
            bbox = [(cx - bw / 2) / W, (cy - bh / 2) / H, (cx + bw / 2) / W, (cy + bh / 2) / H]
        elif req.get("x") is not None and req.get("y") is not None:
            cx, cy = float(req["x"]), float(req["y"])
            bw, bh = float(req.get("width", 48)), float(req.get("height", 48))
            bbox = [(cx - bw / 2) / W, (cy - bh / 2) / H, (cx + bw / 2) / W, (cy + bh / 2) / H]
        else:
            raise ValueError("remember 需要 bbox / box_px / click{x,y} / x+y")
        bbox = [max(0.0, min(1.0, v)) for v in bbox]
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError("bbox 无效（需正宽高）")
        work = img.copy()
        work.thumbnail((self.max_side, self.max_side))
        vec = norm_l2(self.encode_crops(work, [bbox]))[0]
        dup = False
        if target_key in self._bank:
            s = self._bank[target_key] @ vec
            if float(s.max()) > 0.9999:
                dup = True
        if not dup:
            self._name.append(target_key)
            self._display.append(target_text)
            self._sources.append(str(req.get("source") or "teacher"))
            if self._crops.size == 0:
                self._crops = vec.astype(np.float16)[None, :]
            else:
                self._crops = np.concatenate([self._crops, vec.astype(np.float16)[None, :]], axis=0)
            self._rebuild_bank()
            self._save_memory()
        return {
            "ok": True, "action": "remember", "key": target_key, "display": target_text,
            "deduplicated": dup, "exemplars_for_name": int(len(self._bank.get(target_key, []))),
            "memory_exemplars": len(self._name), "memory_names": len(self._bank),
            "memory_path": str(self.memory_path),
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
    parser.add_argument("--vision-dir", type=Path,
                        default=Path(os.environ.get("CUA_RSI_VISUAL_VISION_DIR") or
                                     str(BASE / "weights" / "siglip2-base-patch16-384")))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(os.environ.get("CUA_RSI_VISUAL_CHECKPOINT") or
                                     str(BASE / "jev" / "fusion_osatlas_all_ocr_check" / "fusion_head.pt")))
    parser.add_argument("--memory", type=Path,
                        default=Path(os.environ.get("CUA_RSI_VISUAL_MEMORY") or
                                     str(Path.home() / ".cua" / "visual" / "memory.npz")))
    parser.add_argument("--device", default=os.environ.get("CUA_RSI_VISUAL_DEVICE") or None)
    parser.add_argument("--max-side", type=int, default=2560)
    parser.add_argument("--ocr-max-side", type=int, default=1024)
    parser.add_argument("--crop-margin", type=float, default=0.15)
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--threshold", type=float,
                        default=float(os.environ.get("CUA_RSI_VISUAL_THRESHOLD") or 0.6))
    args = parser.parse_args()

    runtime = VisualJevRuntime(
        args.vision_dir, args.checkpoint, args.memory, device=args.device,
        max_side=args.max_side, ocr_max_side=args.ocr_max_side, crop_margin=args.crop_margin,
        use_ocr=not args.no_ocr, default_threshold=args.threshold)

    if args.serve:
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
        return

    try:
        req = json.loads(sys.stdin.read() or "{}")
        res = runtime.dispatch(req)
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
