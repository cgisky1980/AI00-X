"""生成灵动岛助手回复情绪的 RWKV 特征提取输入（emotion-base-seedq）。

输出行是 `{"text": prompt, "tier": label_index}`，由
`rwkv-rsv/examples/extract_router_features` 消费；同时写 labels.json 保留
行序 -> (id, label) 映射。提示词与运行时 Rust 侧保持逐字一致。

用法（仓库根）：
  uv run --no-project rwkv-router/training/.venv/Scripts/python.exe \
      client/scripts/jev/build_rwkv_emotion_features.py \
      --out client/.ai00-x-dev/jev/rwkv-emotion
"""

import argparse
import json
from pathlib import Path

LABELS = ("neutral", "happy", "excited", "curious", "thinking", "concerned", "sad", "surprised")
PREFIX = (
    "System: Classify the assistant reply's emotional tone for the desktop avatar. "
    "Labels: neutral, happy, excited, curious, thinking, concerned, sad, surprised. "
    "Choose the closest one.\n\nUser: "
)
SUFFIX = '\n\nAssistant: {"emotion": "'


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def emit(rows, out_dir: Path, name: str) -> None:
    features = [
        {"text": PREFIX + json.dumps({"text": row["text"]}, ensure_ascii=False, separators=(",", ":")) + SUFFIX,
         "tier": LABELS.index(row["label"])}
        for row in rows
    ]
    (out_dir / f"{name}-emotion-base-seedq.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in features), encoding="utf-8"
    )
    (out_dir / f"{name}.labels.json").write_text(
        json.dumps([{"id": row["id"], "label": row["label"], "source": row.get("source", "synthetic"),
                     "lang": row.get("lang", "zh")} for row in rows], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{name}: {len(features)} rows -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = Path(__file__).resolve().parent / "data"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    train = read_jsonl(data / "island-emotion-train-v1.jsonl") + read_jsonl(data / "island-emotion-real-train-v1.jsonl")
    evaluation = read_jsonl(data / "island-emotion-eval-v1.jsonl") + read_jsonl(data / "island-emotion-real-eval-v1.jsonl")
    supplement = {"concerned", "thinking", "excited", "sad", "surprised"}
    synthetic_train = [row for row in read_jsonl(data / "island-emotion-train-v1.jsonl") if row["label"] in supplement]
    real_train = read_jsonl(data / "island-emotion-real-train-v1.jsonl")
    manual_train = read_jsonl(data / "island-emotion-manual-train-v1.jsonl")
    real_eval = read_jsonl(data / "island-emotion-real-eval-v1.jsonl")
    manual_eval = read_jsonl(data / "island-emotion-manual-eval-v1.jsonl")
    covered = {row["label"] for row in real_eval}
    synthetic_eval = [row for row in read_jsonl(data / "island-emotion-eval-v1.jsonl") if row["label"] not in covered]
    emit(real_train + synthetic_train + manual_train, out, "train-v1")
    emit(real_eval + synthetic_eval + manual_eval, out, "eval-v1")


if __name__ == "__main__":
    main()
