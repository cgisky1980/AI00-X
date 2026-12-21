"""RWKV-7 (x070) 纯 PyTorch 实现：可微 WKV7 递推（按官方 cuda kernel forward 语义移植）。

对齐 BlinkDL `rwkv7-g1d-0.1b-20260129-ctx8192.pth`（12 层 / n_embd 768 / head 64 / ffn 3072）。
用于 projector 对齐训练（冻结 RWKV，仅取 hidden / logits；反向传播经 RWKV 到达图像 token 嵌入）。
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def wkv7_recurrence(r: torch.Tensor, w: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    a: torch.Tensor, b: torch.Tensor, head_size: int) -> torch.Tensor:
    """RWKV-7 WKV 前向（可微，float32）：(B,T,C) → (B,T,C)。语义同 wkv7_cuda.cu forward_kernel。"""
    B, T, C = r.shape
    H = C // head_size
    r = r.view(B, T, H, head_size)
    w = w.view(B, T, H, head_size)
    k = k.view(B, T, H, head_size)
    v = v.view(B, T, H, head_size)
    a = a.view(B, T, H, head_size)
    b = b.view(B, T, H, head_size)
    w_decay = torch.exp(-torch.exp(w))
    state = r.new_zeros(B, H, head_size, head_size)
    out = []
    for t in range(T):
        at = a[:, t]
        sa = (at.unsqueeze(-2) * state).sum(dim=-1)
        state = (state * w_decay[:, t].unsqueeze(-2)
                 + sa.unsqueeze(-1) * b[:, t].unsqueeze(-2)
                 + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2))
        out.append((state * r[:, t].unsqueeze(-2)).sum(dim=-1))
    return torch.stack(out, dim=1).reshape(B, T, C)


class RWKV_Tmix_x070(nn.Module):
    def __init__(self, layer_id: int, n_embd: int = 768, n_head: int = 12, head_size: int = 64,
                 head_size_divisor: int = 8):
        super().__init__()
        self.layer_id = layer_id
        self.head_size = head_size
        self.n_head = n_head
        C = n_embd
        self.x_r = nn.Parameter(torch.zeros(1, 1, C))
        self.x_w = nn.Parameter(torch.zeros(1, 1, C))
        self.x_k = nn.Parameter(torch.zeros(1, 1, C))
        self.x_v = nn.Parameter(torch.zeros(1, 1, C))
        self.x_a = nn.Parameter(torch.zeros(1, 1, C))
        self.x_g = nn.Parameter(torch.zeros(1, 1, C))
        d_decay = max(32, int(round((1.8 * (C ** 0.5)) / 32) * 32))
        self.w1 = nn.Parameter(torch.zeros(C, d_decay))
        self.w2 = nn.Parameter(torch.zeros(d_decay, C))
        self.w0 = nn.Parameter(torch.zeros(1, 1, C))
        d_aaa = max(32, int(round((1.8 * (C ** 0.5)) / 32) * 32))
        self.a1 = nn.Parameter(torch.zeros(C, d_aaa))
        self.a2 = nn.Parameter(torch.zeros(d_aaa, C))
        self.a0 = nn.Parameter(torch.zeros(1, 1, C))
        if layer_id != 0:
            d_mv = max(32, int(round((1.3 * (C ** 0.5)) / 32) * 32))
            self.v1 = nn.Parameter(torch.zeros(C, d_mv))
            self.v2 = nn.Parameter(torch.zeros(d_mv, C))
            self.v0 = nn.Parameter(torch.zeros(1, 1, C))
        d_gate = max(32, int(round((0.6 * (C ** 0.8)) / 32) * 32))
        self.g1 = nn.Parameter(torch.zeros(C, d_gate))
        self.g2 = nn.Parameter(torch.zeros(d_gate, C))
        self.k_k = nn.Parameter(torch.zeros(1, 1, C))
        self.k_a = nn.Parameter(torch.zeros(1, 1, C))
        self.r_k = nn.Parameter(torch.zeros(n_head, head_size))
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        self.receptance = nn.Linear(C, C, bias=False)
        self.key = nn.Linear(C, C, bias=False)
        self.value = nn.Linear(C, C, bias=False)
        self.output = nn.Linear(C, C, bias=False)
        self.ln_x = nn.GroupNorm(n_head, C, eps=(1e-5) * (head_size_divisor ** 2))

    def forward(self, x: torch.Tensor, v_first: torch.Tensor | None):
        B, T, C = x.size()
        H = self.n_head
        xx = self.time_shift(x) - x
        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g
        r = self.receptance(xr)
        w = -F.softplus(-(self.w0 + torch.tanh(xw @ self.w1) @ self.w2)) - 0.5
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2
        kk = k * self.k_k
        kk = F.normalize(kk.view(B, T, H, -1), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * self.k_a)
        x = wkv7_recurrence(r, w, k, v, -kk, kk * a, self.head_size)
        x = self.ln_x(x.reshape(B * T, C)).view(B, T, C)
        x = x + ((r.view(B, T, H, -1) * k.view(B, T, H, -1) * self.r_k).sum(dim=-1, keepdim=True)
                 * v.view(B, T, H, -1)).view(B, T, C)
        x = self.output(x * g)
        return x, v_first


class RWKV_CMix_x070(nn.Module):
    def __init__(self, n_embd: int = 768, dim_ffn: int = 3072):
        super().__init__()
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        self.x_k = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.key = nn.Linear(n_embd, dim_ffn, bias=False)
        self.value = nn.Linear(dim_ffn, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xx = self.time_shift(x) - x
        k = x + xx * self.x_k
        k = torch.relu(self.key(k)) ** 2
        return self.value(k)


class RWKVBlock(nn.Module):
    def __init__(self, layer_id: int, n_embd: int = 768, dim_ffn: int = 3072):
        super().__init__()
        self.layer_id = layer_id
        if layer_id == 0:
            self.ln0 = nn.LayerNorm(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.att = RWKV_Tmix_x070(layer_id, n_embd=n_embd)
        self.ffn = RWKV_CMix_x070(n_embd=n_embd, dim_ffn=dim_ffn)

    def forward(self, x: torch.Tensor, v_first: torch.Tensor | None):
        if self.layer_id == 0:
            x = self.ln0(x)
        xx, v_first = self.att(self.ln1(x), v_first)
        x = x + xx
        x = x + self.ffn(self.ln2(x))
        return x, v_first


class RWKV7(nn.Module):
    def __init__(self, vocab_size: int = 65536, n_layer: int = 12, n_embd: int = 768, dim_ffn: int = 3072):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList([RWKVBlock(i, n_embd=n_embd, dim_ffn=dim_ffn) for i in range(n_layer)])
        self.ln_out = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

    def load_checkpoint(self, path: Path, verbose: bool = True) -> dict:
        state = torch.load(path, map_location="cpu", weights_only=True)
        result = self.load_state_dict(state, strict=False)
        info = {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys)}
        if verbose:
            print(f"rwkv checkpoint keys={len(state)} missing={len(info['missing'])} unexpected={len(info['unexpected'])}", flush=True)
            if info["missing"]:
                print("  missing:", info["missing"][:6], flush=True)
            if info["unexpected"]:
                print("  unexpected:", info["unexpected"][:6], flush=True)
        return info

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        v_first = None
        for block in self.blocks:
            x, v_first = block(x, v_first)
        return self.ln_out(x)

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)


class VocabTrie:
    """RWKV world 分词器包装（vendor_tok/rwkv_tokenizer.py 的 TRIE_TOKENIZER）。"""

    def __init__(self, vocab_path: Path):
        import sys
        sys.path.insert(0, str(vocab_path.parent))
        from rwkv_tokenizer import TRIE_TOKENIZER
        self._tok = TRIE_TOKENIZER(str(vocab_path))

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text))

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids)
