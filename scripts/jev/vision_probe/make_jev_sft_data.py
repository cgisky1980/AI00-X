"""构造 0.1B 候选列表 SFT 数据（官方 G1x 模板 + <img></img> 占位 + 候选列表 → 序号）。

把 JEV 候选数据集（OS-Atlas 桌面 + ScreenParse 网页）转成 train_stage2.py 能吃的
{image, question, answer, split, task} 行：
  question = "{instruction}\n候选列表：\n1. (x0, y0, x1, y1)\n...\n8. (...)\n请从上面 8 个候选中选出正确的一项，只输出序号。"
  answer   = "{target_idx+1}"
这样 train_stage2.build_qa_examples 生成的 prompt 与 extract_jev_feats.build_prompt 的 token 序列完全一致，
训练监督 = " {序号}\n\nUser:"（数字位为单 token：1→284 ... 8→291）。

用法（在 client/ 下）：
  uv run --no-project --with numpy scripts/jev/vision_probe/make_jev_sft_data.py \
    --osatlas-json .ai00-x-dev/eval/vision-probe/jev/data_jev_osatlas_all_csplit.json \
    --screenparse-json .ai00-x-dev/eval/vision-probe/jev/data_jev.json \
    --out .ai00-x-dev/eval/vision-probe/jev/sft_jev_candidate.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROMPT_TAIL = "请从上面 8 个候选中选出正确的一项，只输出序号。"


def clean_txt(text: str) -> str:
    return " ".join(str(text).replace("\r\n", "\n").split("\n")).strip()


def build_question(row: dict, decimals: int = 2) -> str:
    lines = [f"{j + 1}. ({c['bbox'][0]:.{decimals}f}, {c['bbox'][1]:.{decimals}f}, "
             f"{c['bbox'][2]:.{decimals}f}, {c['bbox'][3]:.{decimals}f})"
             for j, c in enumerate(row["candidates"])]
    return (f"{clean_txt(row['instruction'])}\n候选列表：\n" + "\n".join(lines) +
            f"\n{PROMPT_TAIL}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--osatlas-json", type=Path, required=True)
    parser.add_argument("--screenparse-json", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decimals", type=int, default=2)
    args = parser.parse_args()

    out = []
    for src_name, path, task in [
        ("osatlas", args.osatlas_json, "jev_candidate_osatlas"),
        ("screenparse", args.screenparse_json, "jev_candidate_screenparse"),
    ]:
        if path is None:
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        if src_name == "screenparse":
            rows = [r for r in rows if r.get("source") == "screenparse"]
        for r in rows:
            out.append({
                "id": r["id"], "image": r["image"],
                "question": build_question(r, args.decimals),
                "answer": str(int(r["target_idx"]) + 1),
                "split": r["split"], "task": task,
                "target_idx": int(r["target_idx"]),
                "target_text": r.get("target_text", ""),
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    by = {}
    for r in out:
        key = f"{r['task']}/{r['split']}"
        by[key] = by.get(key, 0) + 1
    summary = {"rows": len(out), "by_split": by,
               "unique_images": len({r["image"] for r in out}),
               "answer_unique": sorted({r["answer"] for r in out})}
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
