"""视觉 JEV 本地推理运行时（CUA sidecar）：ground / remember / status。

模型 = SigLIP2-base 视觉塔 + 文本塔 + 视觉样例记忆（按目标名检索，无 RWKV 依赖）+ OCR 匹配 +
几何 + 融合 MLP 头（checkpoint 由 train_jev_fusion.py 产出，feature_names 动态对齐）。

输入协议（一行 JSON）：
  {"action":"status"}
  {"action":"ground","instruction":"点击保存按钮","target_text":"保存",
   "image_path":"...png" | "image_base64":"...",
   "candidates":[{"bbox":[x0,y0,x1,y1] 归一化} | {"box_px":[..]}],   # 省略则全图 OCR 过滤+同线合并后自动作候选
   "threshold":0.6, "max_candidates":8}
  说明：自动 OCR 候选会过滤低置信/单字/长段落(>28 字)并按同一行近邻合并；候选数 > max_candidates（默认 8，
  与训练 K=8 对齐）时按目标文本 OCR 相似度收窄（显式传入的 UIA/bbox 候选同样适用）。
  {"action":"remember","target_text":"Save","instruction":"点击保存",
   "image_path":... , "bbox":[..] | "box_px":[..] | "click":{"x":..,"y":..,"width":48,"height":48},
   "source":"teacher"}
  {"action":"list","filter":"可选子串","limit":200}                      # 列出记忆条目（按目标名聚合）
  {"action":"forget","target_text":"Save" | "key":"save" | "all":true}    # 删除某目标/全部记忆
  {"action":"export","path":"backup.npz"}                               # 导出记忆副本（原子写）
  {"action":"import","path":"backup.npz","mode":"merge"|"replace"}      # 导入记忆（默认 merge 去重）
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
    def _iou(a, b) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        aa = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
        bb = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / max(1e-9, aa + bb - inter)

    @classmethod
    def _merge_ocr_boxes(cls, ocr_boxes: list[dict], min_score: float = 0.2,
                         min_text_len: int = 2, max_text_len: int = 28):
        """过滤低置信/单字/长段落后，按同一行近邻规则合并被切碎的 OCR 文本片段（如图标+标签、多词按钮）。"""
        rows = []
        for b in ocr_boxes:
            txt = str(b.get("text") or "").strip()
            if not txt or float(b.get("score", 0.0)) < min_score:
                continue
            box = [max(0.0, min(1.0, float(v))) for v in b["box"]]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if len(txt) < min_text_len or len(txt) > max_text_len:  # 单字噪声/长段落正文不是控件候选
                continue
            rows.append({"box": box, "text": txt, "score": float(b.get("score", 0.0))})
        rows.sort(key=lambda r: (-r["score"], r["box"][1], r["box"][0]))
        kept = []
        for r in rows:
            if any(cls._iou(r["box"], k["box"]) > 0.75 for k in kept):
                continue
            kept.append(r)
        n = len(kept)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n):
            xi0, yi0, xi1, yi1 = kept[i]["box"]
            hi, wi, cyi = yi1 - yi0, xi1 - xi0, (yi0 + yi1) / 2
            for j in range(i + 1, n):
                xj0, yj0, xj1, yj1 = kept[j]["box"]
                hj, wj, cyj = yj1 - yj0, xj1 - xj0, (yj0 + yj1) / 2
                inter_h = max(0.0, min(yi1, yj1) - max(yi0, yj0))
                if inter_h / max(1e-9, min(hi, hj)) < 0.45:
                    continue
                if min(hi, hj) / max(hi, hj, 1e-9) < 0.4:
                    continue
                if abs(cyi - cyj) > 0.45 * max(hi, hj):
                    continue
                gap = max(0.0, max(xi0, xj0) - min(xi1, xj1))
                if gap > 0.9 * max(hi, hj):
                    continue
                union(i, j)
        groups: dict[int, list[dict]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(kept[i])
        merged = []
        for items in groups.values():
            items.sort(key=lambda r: r["box"][0])
            x0 = min(r["box"][0] for r in items)
            y0 = min(r["box"][1] for r in items)
            x1 = max(r["box"][2] for r in items)
            y1 = max(r["box"][3] for r in items)
            txt = ""
            for it in items:
                t = it["text"]
                if not txt:
                    txt = t
                elif re.search(r"[A-Za-z0-9]$", txt) and re.match(r"[A-Za-z0-9]", t):
                    txt += " " + t
                else:
                    txt += t
            merged.append({"box": [x0, y0, x1, y1], "text": txt.strip(),
                           "score": max(it["score"] for it in items)})
        merged.sort(key=lambda b: (round(b["box"][1], 3), b["box"][0]))
        return merged

    @staticmethod
    def _cand_ocr_hint(target_text: str, bbox: list[float], cand_text: str, ocr_boxes: list[dict]) -> float:
        parts, _ = candidate_ocr_text(bbox, ocr_boxes, pad=0.15)
        if cand_text:
            parts = list(parts) + [cand_text]
        return ocr_parts_score(target_text, parts) if parts else 0.0

    @classmethod
    def _narrow(cls, cands: list[dict], target_text: str, ocr_boxes: list[dict], max_candidates: int):
        """候选数 > max_candidates 时按目标文本相关度收窄（默认 8，匹配训练 K=8；同分保留原顺序）。"""
        if len(cands) <= max_candidates:
            return cands
        scored = [(cls._cand_ocr_hint(target_text, c["bbox"], c.get("text", ""), ocr_boxes), idx, c)
                  for idx, c in enumerate(cands)]
        scored.sort(key=lambda t: (-t[0], t[1]))
        keep = sorted(scored[:max_candidates], key=lambda t: t[1])
        return [c for _, _, c in keep]

    def _candidate_bboxes(self, req: dict, W: int, H: int, ocr_boxes: list[dict],
                          target_text: str, max_candidates: int):
        max_candidates = max(1, int(max_candidates))
        cands = req.get("candidates")
        out = []
        if cands:
            for item in cands:
                source = ""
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
                    # 候选来源（如 uia / ocr）：原样透传，区分 UIA 控件 bounds 与 OCR 文本框。
                    source = str(item.get("source") or item.get("kind") or "").strip()[:24]
                else:
                    continue
                if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                    out.append({"bbox": [max(0.0, min(1.0, v)) for v in bbox], "text": text, "source": source})
            narrowed = self._narrow(out, target_text, ocr_boxes, max_candidates)
            meta = {"source": "provided", "raw": len(cands), "merged": len(out), "selected": len(narrowed)}
            return narrowed, meta
        merged = self._merge_ocr_boxes(ocr_boxes)
        auto = [{"bbox": b["box"], "text": b["text"], "source": "ocr_auto"} for b in merged]
        narrowed = self._narrow(auto, target_text, ocr_boxes, max_candidates)
        meta = {"source": "ocr_auto", "ocr_boxes": len(ocr_boxes),
                "filtered_len": sum(1 for b in ocr_boxes
                                    if len(str(b.get("text") or "").strip()) < 2
                                    or len(str(b.get("text") or "").strip()) > 28),
                "merged": len(auto), "selected": len(narrowed)}
        return narrowed, meta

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
        max_candidates = int(req.get("max_candidates", 8) or 8)
        cands, cand_meta = self._candidate_bboxes(req, W, H, ocr_boxes, target_text, max_candidates)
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
            cand_source = cands[int(j)].get("source") or ""
            out_cands.append({
                "index": int(j), "bbox": [round(float(v), 5) for v in bb],
                "center_px": [round(float((x0 + x1) / 2 * W), 1), round(float((y0 + y1) / 2 * H), 1)],
                "bbox_px": [round(float(x0 * W), 1), round(float(y0 * H), 1), round(float(x1 * W), 1), round(float(y1 * H), 1)],
                "prob": round(float(probs[int(j)]), 4),
                "ocr_text": cand_ocr_texts[int(j)][:160],
                **({"source": cand_source} if cand_source else {}),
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
            "candidate_info": cand_meta,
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

    # ---------- memory management (P2: list / forget / export / import) ----------
    def _memory_entries(self) -> list[dict]:
        counts: dict[str, int] = {}
        displays: dict[str, str] = {}
        sources: dict[str, list[str]] = {}
        for key, display, source in zip(self._name, self._display, self._sources):
            counts[key] = counts.get(key, 0) + 1
            displays.setdefault(key, display)
            bucket = sources.setdefault(key, [])
            if source not in bucket:
                bucket.append(source)
        return [
            {"key": key, "name": displays.get(key, key), "exemplars": count, "sources": sources.get(key, [])}
            for key, count in sorted(counts.items())
        ]

    def list_memory(self, req: dict) -> dict:
        req = req or {}
        entries = self._memory_entries()
        needle = str(req.get("filter") or "").strip().lower()
        if needle:
            entries = [e for e in entries if needle in e["key"] or needle in e["name"].lower()]
        total = len(entries)
        limit = req.get("limit")
        if limit is not None:
            try:
                limit = max(1, int(limit))
            except (TypeError, ValueError):
                limit = None
        return {
            "ok": True, "action": "list",
            "memory_path": str(self.memory_path),
            "memory_exemplars": len(self._name), "memory_names": len(self._bank),
            "total": total, "items": entries[:limit] if limit else entries,
        }

    def forget_memory(self, req: dict) -> dict:
        req = req or {}
        if req.get("all"):
            removed = len(self._name)
            self._name, self._display, self._sources = [], [], []
            self._crops = np.zeros((0, 0), np.float16)
        else:
            if req.get("key"):
                target_key = str(req["key"]).strip()
            else:
                target_text, target_key = self._target_text(req)
                if not target_text:
                    raise ValueError("forget 需要 target_text / instruction / key 或 all:true")
            keep = [i for i, key in enumerate(self._name) if key != target_key]
            removed = len(self._name) - len(keep)
            if removed:
                self._name = [self._name[i] for i in keep]
                self._display = [self._display[i] for i in keep]
                self._sources = [self._sources[i] for i in keep]
                self._crops = self._crops[keep] if keep else np.zeros((0, 0), np.float16)
        if removed:
            self._rebuild_bank()
            self._save_memory()
        return {
            "ok": True, "action": "forget", "removed": removed,
            "memory_exemplars": len(self._name), "memory_names": len(self._bank),
            "memory_path": str(self.memory_path),
        }

    def export_memory(self, req: dict) -> dict:
        req = req or {}
        out = str(req.get("path") or "").strip()
        if not out:
            raise ValueError("export 需要 path（导出目标 npz 路径）")
        out_path = Path(out).expanduser()
        if out_path.resolve() == self.memory_path.resolve():
            raise ValueError("export path 不能与当前记忆文件相同")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp.npz")
        np.savez(tmp, names=np.array(self._name, dtype=str),
                 display=np.array(self._display, dtype=str),
                 crops=self._crops.astype(np.float16),
                 sources=np.array(self._sources, dtype=str))
        os.replace(tmp, out_path)
        return {
            "ok": True, "action": "export", "path": str(out_path),
            "memory_exemplars": len(self._name), "memory_names": len(self._bank),
        }

    def import_memory(self, req: dict) -> dict:
        req = req or {}
        src = str(req.get("path") or "").strip()
        if not src:
            raise ValueError("import 需要 path（要导入的 npz 路径）")
        src_path = Path(src).expanduser()
        if not src_path.is_file():
            raise ValueError(f"import 文件不存在：{src_path}")
        mode = str(req.get("mode") or "merge").strip().lower()
        if mode not in ("merge", "replace"):
            raise ValueError("import mode 只能是 merge 或 replace")
        z = np.load(src_path, allow_pickle=False)
        names = [str(x) for x in z["names"].tolist()]
        display = [str(x) for x in z["display"].tolist()] if "display" in z else names
        crops = z["crops"].astype(np.float16)
        sources = [str(x) for x in z["sources"].tolist()] if "sources" in z else ["import"] * len(names)
        if len(names) != len(crops):
            raise ValueError(f"import 文件损坏：names {len(names)} != crops {len(crops)}")
        added, skipped = 0, 0
        if mode == "replace" or not len(self._name):
            self._name, self._display, self._crops, self._sources = names, display, crops, sources
            added = len(names)
        else:
            if crops.ndim != 2 or self._crops.ndim != 2 or crops.shape[1] != self._crops.shape[1]:
                raise ValueError(f"import 维度不匹配：{crops.shape[1] if crops.ndim == 2 else 0} != {self._crops.shape[1] if self._crops.ndim == 2 else 0}")
            existing_norm = norm_l2(self._crops.astype(np.float32))
            by_key: dict[str, list[np.ndarray]] = {}
            for idx, key in enumerate(self._name):
                by_key.setdefault(key, []).append(existing_norm[idx])
            new_names, new_display, new_sources, new_crops = [], [], [], []
            for idx, key in enumerate(names):
                vec = norm_l2(crops[idx:idx + 1].astype(np.float32))[0]
                bank = by_key.setdefault(key, [])
                if any(float(prev @ vec) > 0.9999 for prev in bank):
                    skipped += 1
                    continue
                bank.append(vec)
                new_names.append(key)
                new_display.append(display[idx])
                new_sources.append(sources[idx])
                new_crops.append(crops[idx])
                added += 1
            if added:
                self._name.extend(new_names)
                self._display.extend(new_display)
                self._sources.extend(new_sources)
                self._crops = np.concatenate([self._crops, np.stack(new_crops).astype(np.float16)], axis=0)
        if added or mode == "replace":
            self._rebuild_bank()
            self._save_memory()
        return {
            "ok": True, "action": "import", "mode": mode, "added": added, "skipped": skipped,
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
        if action == "list":
            return self.list_memory(req)
        if action == "forget":
            return self.forget_memory(req)
        if action == "export":
            return self.export_memory(req)
        if action == "import":
            return self.import_memory(req)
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
