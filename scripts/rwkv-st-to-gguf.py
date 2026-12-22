#!/usr/bin/env python3
"""Convert an rwkv-rsv `.st` (safetensors, RWKV-7 int8/f16/f32) checkpoint to an
`rwkv7` GGUF that `ai00-engine` loads (see 参考/2026-12-22-自研Rust推理引擎ai00-engine-阶段2-RWKV7实施记录.md).

Usage (uv):
  uv run python scripts/rwkv-st-to-gguf.py \
      --input models/rwkv/router-0.1B-int8.st \
      --vocab models/rwkv/vocab.json \
      --output models/rwkv/router-0.1B.gguf \
      [--context 8192] [--big-dtype f16|q8_0|f32]

The `.st` layout differs from the GGUF `rwkv-pth-to-gguf` layout:
  * names: blocks.N.att.* / blocks.N.ffn.* / blocks.N.ln{0,1,2} -> blk.N.time_mix_* / channel_mix_* / attn_norm*
  * low-rank weights are [in, out] in `.st` and must be transposed to [out, in] rows
  * int8 weights are asymmetric per-128-column groups (`int8_idx` u8 [M, K], `int8_sz` u32 [M, K/128])
"""
import argparse
import json
import mmap
import struct
import sys
from pathlib import Path

import numpy as np
import gguf

DTYPES = {"F16": np.float16, "F32": np.float32, "U8": np.uint8, "U32": np.uint32}


class StFile:
    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        header_len = struct.unpack("<Q", self.mm[:8])[0]
        self.header = json.loads(self.mm[8 : 8 + header_len])
        self.data = self.mm[8 + header_len :]

    def info(self, name):
        if name not in self.header or name == "__metadata__":
            raise KeyError(name)
        return self.header[name]

    def raw(self, name):
        meta = self.info(name)
        start, end = meta["data_offsets"]
        return self.data[start:end]

    def tensor(self, name):
        meta = self.info(name)
        dtype = DTYPES[meta["dtype"]]
        return np.frombuffer(self.raw(name), dtype=dtype).reshape(meta["shape"])

    def has(self, name):
        return name in self.header and name != "__metadata__"

    def linear_float32(self, name):
        """Read a linear weight as f32 row-major [out, in] (int8 dequant or f16/f32)."""
        key = f"{name}.weight"
        if self.has(key):
            return self.tensor(key).astype(np.float32)
        idx_t = self.info(f"{key}.int8_idx")
        m = idx_t["shape"][0]
        k = int(np.prod(idx_t["shape"][1:], dtype=np.int64))
        q = np.frombuffer(self.raw(f"{key}.int8_idx"), dtype=np.uint8).reshape(m, k)
        sz = np.frombuffer(self.raw(f"{key}.int8_sz"), dtype="<u4").reshape(m, k // 128)
        scale = (sz & 0xFFFF).astype("<u2").view("<f2").astype(np.float32)
        zero = (sz >> 16).astype("<u2").view("<f2").astype(np.float32)
        w = q.reshape(m, k // 128, 128).astype(np.float32) * scale[:, :, None] + zero[:, :, None]
        return w.reshape(m, k)


def escape_token(b: bytes) -> str:
    """Render bytes so ai00-engine's `unescape_rwkv_token` (World tokenizer) recovers them exactly."""
    out = []
    for c in b:
        if c == 0x5C:
            out.append("\\\\")
        elif c == 0x0A:
            out.append("\\n")
        elif c == 0x0D:
            out.append("\\r")
        elif c == 0x09:
            out.append("\\t")
        elif 0x20 <= c <= 0x7E:
            out.append(chr(c))
        else:
            out.append(f"\\x{c:02x}")
    return "".join(out)


def load_vocab(path: Path, vocab_size: int) -> list[str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    tokens = [""] * vocab_size
    for key, value in raw.items():
        idx = int(key)
        if idx <= 0 or idx >= vocab_size:
            continue
        b = bytes(value) if isinstance(value, list) else str(value).encode("utf-8")
        tokens[idx] = escape_token(b)
    return tokens


def add_matrix(writer, name, arr, big_dtype):
    arr = np.ascontiguousarray(arr)
    if big_dtype == "f32":
        writer.add_tensor(name, arr.astype(np.float32))
    elif big_dtype == "f16":
        writer.add_tensor(name, arr.astype(np.float16))
    elif big_dtype == "q8_0":
        q = gguf.quants.quantize(arr.astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
        writer.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    else:
        raise ValueError(big_dtype)


def add_vec(writer, name, arr):
    v = np.ascontiguousarray(arr).astype(np.float32).reshape(-1)
    writer.add_tensor(name, v)


def convert(input_path: Path, vocab_path: Path, output_path: Path, context: int, big_dtype: str):
    st = StFile(input_path)
    emb = st.tensor("emb.weight")
    n_vocab, n_embd = int(emb.shape[0]), int(emb.shape[1])
    r_k = st.tensor("blocks.0.att.r_k")
    n_head, head_size = int(r_k.shape[0]), int(r_k.shape[1])
    assert n_head * head_size == n_embd, (n_head, head_size, n_embd)
    ffn_key = "blocks.0.ffn.key.weight"
    ffn_info = st.info(ffn_key if st.has(ffn_key) else ffn_key + ".int8_idx")
    n_ff = int(ffn_info["shape"][0])
    layers = 0
    while st.has(f"blocks.{layers}.ln1.weight"):
        layers += 1
    assert layers > 0, "no blocks found"

    def rank(name):
        shape = st.info(f"blocks.0.att.{name}")["shape"]
        return int(shape[1] if shape[0] == n_embd else shape[0])

    w_mid, a_mid, v_mid, g_mid = rank("w1"), rank("a1"), rank("v1"), rank("g1")
    print(f"rwkv7: layers={layers} embd={n_embd} vocab={n_vocab} ff={n_ff} heads={n_head}x{head_size} "
          f"ranks=w{w_mid}/a{a_mid}/v{v_mid}/g{g_mid} ctx={context} big={big_dtype}")

    out = gguf.GGUFWriter(str(output_path), "rwkv7")
    out.add_name(input_path.stem)
    out.add_uint32("rwkv7.context_length", context)
    out.add_uint32("rwkv7.embedding_length", n_embd)
    out.add_uint32("rwkv7.block_count", layers)
    out.add_uint32("rwkv7.feed_forward_length", n_ff)
    out.add_float32("rwkv7.attention.layer_norm_epsilon", 1e-5)
    out.add_uint32("rwkv7.wkv.head_size", head_size)
    out.add_uint32("rwkv7.attention.decay_lora_rank", w_mid)
    out.add_uint32("rwkv7.attention.iclr_lora_rank", a_mid)
    out.add_uint32("rwkv7.attention.value_residual_mix_lora_rank", v_mid)
    out.add_uint32("rwkv7.attention.gate_lora_rank", g_mid)
    out.add_tokenizer_model("rwkv")
    out.add_eos_token_id(0)
    out.add_bos_token_id(0)
    out.add_token_list(load_vocab(vocab_path, n_vocab))

    # Shared tensors.
    add_matrix(out, "token_embd.weight", emb, "f16")
    add_vec(out, "token_embd_norm.weight", st.tensor("blocks.0.ln0.weight"))
    add_vec(out, "token_embd_norm.bias", st.tensor("blocks.0.ln0.bias"))
    add_vec(out, "output_norm.weight", st.tensor("ln_out.weight"))
    add_vec(out, "output_norm.bias", st.tensor("ln_out.bias"))
    add_matrix(out, "output.weight", st.linear_float32("head"), big_dtype)

    for i in range(layers):
        p = f"blocks.{i}."
        q = f"blk.{i}."
        add_vec(out, q + "attn_norm.weight", st.tensor(p + "ln1.weight"))
        add_vec(out, q + "attn_norm.bias", st.tensor(p + "ln1.bias"))
        add_vec(out, q + "attn_norm_2.weight", st.tensor(p + "ln2.weight"))
        add_vec(out, q + "attn_norm_2.bias", st.tensor(p + "ln2.bias"))
        add_vec(out, q + "time_mix_ln.weight", st.tensor(p + "att.ln_x.weight"))
        add_vec(out, q + "time_mix_ln.bias", st.tensor(p + "att.ln_x.bias"))
        lerp = np.stack([st.tensor(p + f"att.x_{n}").reshape(-1) for n in ("r", "w", "k", "v", "a", "g")])
        out.add_tensor(q + "time_mix_lerp_fused.weight", np.ascontiguousarray(lerp.astype(np.float32)))
        add_vec(out, q + "time_mix_w0.weight", st.tensor(p + "att.w0"))
        add_vec(out, q + "time_mix_r_k.weight", st.tensor(p + "att.r_k"))
        add_vec(out, q + "time_mix_k_k.weight", st.tensor(p + "att.k_k"))
        add_vec(out, q + "time_mix_k_a.weight", st.tensor(p + "att.k_a"))
        add_vec(out, q + "time_mix_a0.weight", st.tensor(p + "att.a0"))
        add_vec(out, q + "time_mix_v0.weight", st.tensor(p + "att.v0"))
        for name in ("w1", "a1", "v1", "g1", "w2", "a2", "v2", "g2"):
            w = st.tensor(p + f"att.{name}").astype(np.float32)
            add_matrix(out, q + f"time_mix_{name}.weight", w.T, big_dtype)
        for name in ("receptance", "key", "value", "output"):
            add_matrix(out, q + f"time_mix_{name}.weight", st.linear_float32(p + f"att.{name}"), big_dtype)
        add_vec(out, q + "channel_mix_lerp_k.weight", st.tensor(p + "ffn.x_k"))
        add_matrix(out, q + "channel_mix_key.weight", st.linear_float32(p + "ffn.key"), big_dtype)
        add_matrix(out, q + "channel_mix_value.weight", st.linear_float32(p + "ffn.value"), big_dtype)
        if (i + 1) % 8 == 0 or i + 1 == layers:
            print(f"  layer {i + 1}/{layers}")

    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    print(f"wrote {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--vocab", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--big-dtype", choices=["f16", "q8_0", "f32"], default="f16")
    args = ap.parse_args()
    convert(args.input, args.vocab, args.output, args.context, args.big_dtype)


if __name__ == "__main__":
    sys.exit(main())
