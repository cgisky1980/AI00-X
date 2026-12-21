"""提取判别式视觉 JEV 特征：候选序列化 → 对齐后 0.1B hidden + 候选区域视觉特征。

prompt（官方模板 + <img> 包裹 + 候选 bbox，候选文本故意不放入避免文本匹配捷径）：
  User: <img><image></img>
  {instruction}
  候选列表：
  1. (x0, y0, x1, y1)
  ...
  8. (x0, y0, x1, y1)
  请从上面 8 个候选中选出正确的一项，只输出序号。

  Assistant:
取 `Assistant:` 末位 hidden h（768）；候选视觉特征 = 对齐后视觉 token（grid_out=12 → 144 个）
按候选 bbox 与网格单元重叠权重加权池化（768）；候选几何特征 [cx,cy,w,h,area]（5）。

输出 npz：h(N,768) f16、cand_vis(N,8,768) f16、cand_bbox(N,8,5) f32、target_idx(N,)、
          source(N,)、split(N,)、ids(N,) + meta json。
用法（在 client/ 下）：
  uv run --no-project --with torch --with torchvision --with transformers --with safetensors \
    --with pillow --with numpy --with pyarrow scripts/jev/vision_probe/extract_jev_feats.py \
    --data-json .ai00-x-dev/eval/vision-probe/jev/data_jev.json \
    --vision-dir .ai00-x-dev/eval/vision-probe/weights/siglip2-base-patch16-384 \
    --rwkv-ckpt .ai00-x-dev/eval/vision-probe/weights/rwkv7-g1d-0.1b-20260129-ctx8192.pth \
    --vocab .ai00-x-dev/eval/vision-probe/vendor_tok/rwkv_vocab_v20230424.txt \
    --checkpoint .ai00-x-dev/eval/vision-probe/ablation/linear_nora_b10/stage2_final.pt \
    --out .ai00-x-dev/eval/vision-probe/jev/feats_aligned.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
CLIENT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HERE))

from rwkv_x070 import RWKV7, VocabTrie  # noqa: E402
from train_align import IMAGE_TOKEN_ID, clean_txt, embed_with_image, precompute_vis  # noqa: E402
from adapters import load_nora, make_projector  # noqa: E402

PROMPT_TAIL = "请从上面 8 个候选中选出正确的一项，只输出序号。"


def build_prompt(instruction: str, candidates: list[dict], decimals: int = 2) -> str:
    lines = [f"{j + 1}. ({c['bbox'][0]:.{decimals}f}, {c['bbox'][1]:.{decimals}f}, "
             f"{c['bbox'][2]:.{decimals}f}, {c['bbox'][3]:.{decimals}f})" for j, c in enumerate(candidates)]
    body = (f"</img>\n{clean_txt(instruction)}\n候选列表：\n" + "\n".join(lines) +
            f"\n{PROMPT_TAIL}\n\nAssistant:")
    return body


def grid_overlap_weights(bboxes: torch.Tensor, g: int) -> torch.Tensor:
    """bboxes (K,4) normalized x0y0x1y1 -> weights (K,g*g) 非负归一化。"""
    x0, y0, x1, y1 = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
    xs = torch.linspace(0, 1, g + 1, device=bboxes.device)
    ys = torch.linspace(0, 1, g + 1, device=bboxes.device)
    cx0, cx1 = xs[:-1][None, :], xs[1:][None, :]  # (1,g)
    cy0, cy1 = ys[:-1][None, :], ys[1:][None, :]
    ox = torch.clamp(torch.minimum(x1[:, None], cx1) - torch.maximum(x0[:, None], cx0), min=0.0)  # (K,g)
    oy = torch.clamp(torch.minimum(y1[:, None], cy1) - torch.maximum(y0[:, None], cy0), min=0.0)
    w = (oy[:, :, None] * ox[:, None, :]).reshape(bboxes.shape[0], g * g)  # row-major (y,x)
    zero = w.sum(dim=1) <= 1e-8
    if zero.any():
        cxs = ((x0 + x1) * 0.5 * g).clamp(0, g - 1).long()
        cys = ((y0 + y1) * 0.5 * g).clamp(0, g - 1).long()
        idx = cys * g + cxs
        for k in torch.nonzero(zero).flatten().tolist():
            w[k, idx[k]] = 1.0
    return w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path, required=True)
    parser.add_argument("--rwkv-ckpt", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid-out", type=int, default=0)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--decimals", type=int, default=2)
    args = parser.parse_args()

    from extract_siglip_features import load_tower

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tower, processor, _ = load_tower(args.vision_dir, device)
    tower = tower.to(device=device, dtype=torch.float16).eval()
    rwkv = RWKV7().to(device=device, dtype=torch.float32)
    rwkv.load_checkpoint(args.rwkv_ckpt, verbose=False)
    rwkv.freeze()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    grid_out = args.grid_out or int(ck.get("grid_out", 12))
    named = dict(rwkv.named_parameters())
    for k, v in ck.get("rwkv_partial", {}).items():
        if k in named:
            named[k].data.copy_(v.to(device=named[k].device, dtype=named[k].dtype))
    manager = load_nora(rwkv, ck, device)
    projector = make_projector(ck.get("projector_type", "mlp")).to(device)
    projector.load_state_dict(ck["projector"])
    projector.eval()
    rwkv.eval()
    tok = VocabTrie(args.vocab)

    rows = json.loads(args.data_json.read_text(encoding="utf-8"))
    paths, path_idx = [], {}
    for r in rows:
        if r["image"] not in path_idx:
            path_idx[r["image"]] = len(paths)
            paths.append(r["image"])
    imgs = []
    for rel in paths:
        with Image.open(CLIENT / rel) as im:
            imgs.append(im.convert("RGB"))
    t0 = time.perf_counter()
    vis_all = precompute_vis(imgs, processor, tower, device, grid_out, batch=32)
    print(f"vision cache: {len(paths)} images grid={grid_out} sec={time.perf_counter() - t0:.0f}", flush=True)
    del imgs

    prefix = tok.encode("User: <img>")
    prompts = [prefix + [IMAGE_TOKEN_ID] + tok.encode(build_prompt(r["instruction"], r["candidates"], args.decimals))
               for r in rows]
    lens = [len(p) for p in prompts]
    order = sorted(range(len(rows)), key=lambda i: lens[i])
    N = len(rows)
    D = 768
    H = np.zeros((N, D), dtype=np.float16)
    CV = np.zeros((N, 8, D), dtype=np.float16)
    CB = np.zeros((N, 8, 5), dtype=np.float32)

    t1 = time.perf_counter()
    done = 0
    with torch.no_grad():
        for off in range(0, N, args.batch):
            idxs = order[off:off + args.batch]
            B = len(idxs)
            width = max(lens[i] for i in idxs)
            input_ids = torch.zeros(B, width, dtype=torch.long)
            for b, i in enumerate(idxs):
                input_ids[b, :lens[i]] = torch.tensor(prompts[i], dtype=torch.long)
            input_ids = input_ids.to(device)
            label_ids = torch.full_like(input_ids, -100)
            vis = vis_all[torch.tensor([path_idx[rows[i]["image"]] for i in idxs])].to(device=device, dtype=torch.float32)
            vis_emb = projector(vis)  # (B,144,768)
            x, _ = embed_with_image(rwkv, input_ids, label_ids, vis_emb)
            v_first = torch.zeros_like(x)
            for block in rwkv.blocks:
                x, v_first = block(x, v_first)
            hidden = rwkv.ln_out(x)
            bboxes = torch.tensor([[c["bbox"] for c in rows[i]["candidates"]] for i in idxs],
                                  dtype=torch.float32, device=device)
            weights = grid_overlap_weights(bboxes.reshape(B * 8, 4), grid_out).reshape(B, 8, grid_out * grid_out)
            pooled = torch.bmm(weights, vis_emb)  # (B,8,768)
            for b, i in enumerate(idxs):
                H[i] = hidden[b, lens[i] - 1].float().cpu().numpy().astype(np.float16)
                CV[i] = pooled[b].float().cpu().numpy().astype(np.float16)
                bb = bboxes[b]
                cx, cy = (bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2
                w, h = bb[:, 2] - bb[:, 0], bb[:, 3] - bb[:, 1]
                CB[i] = torch.stack([cx, cy, w, h, w * h], dim=1).cpu().numpy()
            done += B
            if done % 240 < args.batch or done == N:
                el = time.perf_counter() - t1
                print(f"extracted {done}/{N} elapsed={el:.0f}s ({done / max(el, 1e-6):.1f}/s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, h=H, cand_vis=CV, cand_bbox=CB,
             target_idx=np.array([r["target_idx"] for r in rows], dtype=np.int64),
             ids=np.array([r["id"] for r in rows]),
             source=np.array([r["source"] for r in rows]),
             split=np.array([r["split"] for r in rows]))
    meta = {"rows": N, "grid_out": grid_out, "vis_tokens": grid_out * grid_out,
            "h_dim": D, "prompt_tail": PROMPT_TAIL, "decimals": args.decimals,
            "checkpoint": str(args.checkpoint), "projector_type": ck.get("projector_type", "mlp"),
            "nora_rank": int(ck.get("nora_rank", 0) or 0),
            "seconds": round(time.perf_counter() - t1, 1)}
    (args.out.with_suffix(".meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
