"""Block-causal local attention for the tree/local hybrid (reviewer idea #4).

Dense causal attention inside non-overlapping blocks (default 64), no cross-block
attention. The tree supplies the global path. RoPE is applied within each block.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalAttention(nn.Module):
    def __init__(self, d: int, n_heads: int, block: int):
        super().__init__()
        assert d % n_heads == 0
        self.block = block
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        freqs = torch.outer(torch.arange(block).float(), inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def _rope(self, x):
        # x: [B*num_blocks, heads, block, head_dim]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        cos = self.cos.view(1, 1, self.block, -1)
        sin = self.sin.view(1, 1, self.block, -1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        pad = (-T) % self.block
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        Tp = x.shape[1]
        nb = Tp // self.block
        qkv = self.qkv(x).reshape(B, nb, self.block, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(3, 0, 1, 4, 2, 5).reshape(3, B * nb, self.n_heads, self.block, self.head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self._rope(q), self._rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.reshape(B, nb, self.n_heads, self.block, self.head_dim)
        y = y.permute(0, 1, 3, 2, 4).reshape(B, Tp, D)
        return self.proj(y)[:, :T]
