"""JEV backbone profile (3B default / 0.1B experiment).

Set ``JEV_BACKBONE=01b`` to extract features and train heads on the small
``router-0.1B-int8.st`` model (hidden 768). Defaults to the production 3B
backbone so existing acceptance/release commands are unchanged.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # client/
BACKBONE = os.environ.get("JEV_BACKBONE", "3b").strip().lower()

if BACKBONE in {"01b", "0.1b"}:
    BACKBONE = "01b"
    MODEL_NAME = "router-0.1B-int8.st"
    MODEL_SHA = "d6f7507f3ab62f8ca66de55e27d37455b7ea739141cc73810ef38b2ac9d5e483"
    HIDDEN_DIM = 768
    FEATURE = "spec-base-seedq"
    CACHE = ROOT / ".ai00-x-dev/eval/jev-semantic-01b"
    ROUTE_CACHE = ROOT / ".ai00-x-dev/eval/route-aligned-01b"
    MULTIDIM_DIR = "zh-01b"
    HEADS_DIR = "multidim-01b"
else:
    BACKBONE = "3b"
    MODEL_NAME = "rwkv-3B-int8.st"
    MODEL_SHA = "576bde4ebe053a7a2a2e8979bf1295a4f477c73210c115f4a3da3e341ccfc785"
    HIDDEN_DIM = 2560
    FEATURE = "spec-base-seedq"
    CACHE = ROOT / ".ai00-x-dev/eval/jev-semantic"
    ROUTE_CACHE = ROOT / ".ai00-x-dev/eval/m0-a09d3298/route-aligned"
    MULTIDIM_DIR = "zh"
    HEADS_DIR = "multidim-g1n-zh-v1"

MODEL = ROOT / ".ai00-x-dev/models/rwkv" / MODEL_NAME
VOCAB = MODEL.with_name("vocab.json")
VOCAB_SHA = "d0240333485ed4e21265d76a1b053dd3837f56c6f86f3a11202c7452803a6ed0"
