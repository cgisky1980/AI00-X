"""阶段二适配器：多档 Projector + RWKV-7 NoRA（Normalized Low-Rank Adaptation）。

NoRA（与 rwkv_lightning_cuda src/nora/README.md 一致）：
  对 6 个投影目标（att.receptance/key/value/output、ffn.key/value）：
    Y = base(X) + ((X @ A.T) @ B.T)，alpha = rank，scale = 1
    A[rank, in] 随机均匀初始化后按列沿 rank 维做 L2 归一化（unit-column）；B[out, rank] 置零；
    A、B 均可训练；基座权重冻结。合并时 W' = W + B @ A。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NORA_TARGETS = ("att.receptance", "att.key", "att.value", "att.output", "ffn.key", "ffn.value")


class IdentityProjector(nn.Module):
    def forward(self, x):
        return x


class LinearProjector(nn.Module):
    def __init__(self, d: int = 768):
        super().__init__()
        self.proj = nn.Linear(d, d)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.proj(x)


def make_projector(kind: str) -> nn.Module:
    """mlp(默认, 与阶段一相同) | linear(768->768) | affine(LayerNorm) | none(直接用视觉塔 token)"""
    from train_align import Projector  # 768 -> 1024 -> 768 MLP

    if kind == "mlp":
        return Projector()
    if kind == "linear":
        return LinearProjector()
    if kind == "affine":
        return nn.LayerNorm(768)
    if kind == "none":
        return IdentityProjector()
    raise ValueError(f"unknown projector type: {kind}")


class NoRAAdapter(nn.Module):
    def __init__(self, out_features: int, in_features: int, rank: int, seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        a = torch.empty(rank, in_features).uniform_(-1.0, 1.0, generator=g)
        a = a / a.norm(dim=0, keepdim=True).clamp_min(1e-6)  # 每列沿 rank 维 L2 归一化（unit-column）
        self.A = nn.Parameter(a)
        self.B = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A), self.B)


class NoRAManager(nn.Module):
    """把 NoRAAdapter 挂到冻结 RWKV 的 6 个线性投影目标上（不改基座 state_dict 键名）。"""

    def __init__(self):
        super().__init__()
        self.adapters = nn.ModuleDict()
        self.target_paths: list[str] = []
        self.rank = 0

    def install(self, rwkv, rank: int, seed: int = 1234, targets=NORA_TARGETS) -> "NoRAManager":
        self.rank = rank
        self.targets = list(targets)
        idx = 0
        for i, block in enumerate(rwkv.blocks):
            for target in targets:
                parts = target.split(".")
                parent = block
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                linear = getattr(parent, parts[-1])
                if not isinstance(linear, nn.Linear):
                    raise TypeError(f"NoRA target {target} on block {i} is not nn.Linear")
                key = f"b{i}_" + "_".join(parts)
                self.adapters[key] = NoRAAdapter(linear.out_features, linear.in_features, rank, seed + idx * 17)
                self.target_paths.append(f"blocks.{i}.{target}")
                mgr_adapters = self.adapters
                orig_forward = linear.forward
                def forward(x, _orig=orig_forward, _key=key, _adapters=mgr_adapters):
                    return _orig(x) + _adapters[_key](x)
                linear.forward = forward
                idx += 1
        return self


def load_nora(rwkv, ckpt: dict, device: str) -> NoRAManager | None:
    rank = int(ckpt.get("nora_rank", 0) or 0)
    if rank <= 0:
        return None
    mgr = NoRAManager().install(rwkv, rank, targets=tuple(ckpt.get("nora_targets", NORA_TARGETS)))
    mgr.adapters.load_state_dict(ckpt["nora"])
    mgr.to(device)
    return mgr


@torch.no_grad()
def merge_nora_weights(rwkv, mgr: NoRAManager) -> dict[str, torch.Tensor]:
    """返回 { 'blocks.i.att.receptance.weight': W + B@A }，可直接并入基座权重导出。"""
    out = {}
    for key, path in zip(mgr.adapters.keys(), mgr.target_paths):
        ad = mgr.adapters[key]
        delta = (ad.B @ ad.A).detach()
        parts = path.split(".")
        mod = rwkv
        for p in parts:
            mod = getattr(mod, p)
        out[path + ".weight"] = (mod.weight.detach() + delta.to(mod.weight.device, mod.weight.dtype)).cpu()
    return out
