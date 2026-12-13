"""Reproducible public training subset. No validation/test partitions.

MASSIVE by Amazon and contributors, CC BY 4.0.
https://huggingface.co/datasets/qanastek/MASSIVE
https://creativecommons.org/licenses/by/4.0/
Changes: deterministic sampling, intent mapping and removal of annotator fields.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from semantic_features import extract, reserved, unique

SNAPSHOT = "1c751a4df74336b5dc8c30342aeddc973cb37a98"
ROOT = Path.home() / ".cache/huggingface/hub/datasets--qanastek--MASSIVE/snapshots" / SNAPSHOT
LIMITS = {
    "qa": {"general_joke": 45, "qa_definition": 90, "qa_maths": 40, "general_greet": 20},
    "search": {"news_query": 90, "weather_query": 100, "qa_stock": 50, "qa_currency": 40,
               "transport_traffic": 30},
}


def examples(root=ROOT):
    import pyarrow.parquet as pq
    for locale in ("zh-CN", "en-US", "ja-JP"):
        table = pq.read_table(root / locale / "train/0000.parquet")
        names = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
        samples = table.select(["id", "intent", "utt", "partition", "locale"]).to_pylist()
        samples.sort(key=lambda r: sha256(("jev-massive-v1-" + r["id"]).encode()).digest())
        count = Counter()
        for r in samples:
            if r["locale"] != locale or r["partition"] != "train":
                raise ValueError("Unexpected MASSIVE partition")
            intent = names[r["intent"]]
            for action, limits in LIMITS.items():
                if count[intent] < limits.get(intent, 0):
                    count[intent] += 1
                    yield dict(text=r["utt"], locale=locale[:2], action=action,
                               group="massive-" + r["id"], source_intent=intent)


if __name__ == "__main__":
    data = unique(examples(), reserved())
    print(Counter((r["locale"], r["action"]) for r in data), flush=True)
    print(extract([r["text"] for r in data])[1])
