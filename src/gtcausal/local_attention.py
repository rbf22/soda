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


class SlidingWindowAttention(nn.Module):
    """Causal attention over the previous ``window`` tokens (the current token included).

    Unlike :class:`LocalAttention` the window overlaps and slides token by token, so every
    position sees exactly its last ``window`` tokens with RoPE relative positions. The
    forward pass is computed in chunks of ``window`` queries with one look-back chunk of
    keys, so attention memory is ``O(T * window)`` rather than ``O(T^2)``. Decoding keeps
    only the last ``window - 1`` keys/values per layer (``step`` mirrors ``forward``).
    """

    def __init__(self, d: int, n_heads: int, window: int, max_len: int):
        super().__init__()
        assert d % n_heads == 0
        assert window >= 1
        self.window = window
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        freqs = torch.outer(torch.arange(max_len).float(), inv_freq)          # [max_len, head_dim//2]
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def _rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: [B, H, n, head_dim]; positions: [n] absolute positions."""
        cos = self.cos[positions].to(x.dtype).view(1, 1, -1, x.shape[-1] // 2)
        sin = self.sin[positions].to(x.dtype).view(1, 1, -1, x.shape[-1] // 2)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def qkv_heads(self, x: torch.Tensor, positions: torch.Tensor) -> tuple:
        """Project [B, T, D] to rotated q, k and v of shape [B, H, T, hd] at ``positions``."""
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return self._rope(qkv[0], positions), self._rope(qkv[1], positions), qkv[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        W = self.window
        pos = torch.arange(T, device=x.device)
        q, k, v = self.qkv_heads(x, pos)                                       # [B, H, T, hd]
        outs = []
        for start in range(0, T, W):
            end = min(T, start + W)
            kstart = max(0, start - W + 1)                                    # keys any query here can see
            tpos = pos[start:end]
            kpos = pos[kstart:end]
            allowed = (kpos[None, :] <= tpos[:, None]) & (kpos[None, :] > tpos[:, None] - W)  # [qs, ks]
            y = F.scaled_dot_product_attention(q[:, :, start:end], k[:, :, kstart:end], v[:, :, kstart:end],
                                               attn_mask=allowed[None, None])
            outs.append(y)
        y = torch.cat(outs, dim=2)                                             # [B, H, T, hd]
        y = y.transpose(1, 2).reshape(B, T, D)
        return self.proj(y)

    def step(self, x: torch.Tensor, cache: list, position: int) -> torch.Tensor:
        """One decode step. ``cache`` is a list holding the last ``window - 1`` (k, v) pairs
        (rotated keys); ``position`` is the absolute index of the current token."""
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(1)
        B, _, D = x.shape
        pos = torch.tensor([position], device=x.device)
        q, k, v = self.qkv_heads(x, pos)
        if cache:
            keys = torch.cat([c[0] for c in cache] + [k], dim=2)
            vals = torch.cat([c[1] for c in cache] + [v], dim=2)
        else:
            keys, vals = k, v
        # every cached key is within the window by construction, so no mask is needed
        y = F.scaled_dot_product_attention(q, keys, vals)
        cache.append((k, v))
        if len(cache) > self.window - 1:
            del cache[0]
        y = y.transpose(1, 2).reshape(B, 1, D)
        y = self.proj(y)
        return y.squeeze(1) if squeeze else y
