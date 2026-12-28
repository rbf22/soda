"""B1 baseline: Transformer++ (RoPE, RMSNorm, SwiGLU, causal SDPA attention)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import RMSNorm, SwiGLU, apply_rope, precompute_rope


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ctx: int, window: int | None = None):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        cos, sin = precompute_rope(self.head_dim, ctx)
        self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)),
                             persistent=False)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        if window is not None:
            mask = torch.full((ctx, ctx), float("-inf"))
            for i in range(ctx):
                lo = max(0, i - window + 1)
                mask[i, lo : i + 1] = 0.0
            self.register_buffer("mask", mask, persistent=False)
        else:
            self.register_buffer("mask", None, persistent=False)

    def _rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: [B, H, n, hd]; absolute positions [n] (dynamic RoPE beyond precompute)."""
        if int(positions.max().item()) < self.cos.shape[0]:
            cos = self.cos[positions].to(x.dtype)
            sin = self.sin[positions].to(x.dtype)
        else:
            fr = torch.outer(positions.float(), self.inv_freq.to(x.device))
            cos, sin = fr.cos().to(x.dtype), fr.sin().to(x.dtype)
        cos = cos.view(1, 1, -1, x.shape[-1] // 2)
        sin = sin.view(1, 1, -1, x.shape[-1] // 2)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        pos = torch.arange(T, device=x.device)
        q = self._rope(q, pos)
        k = self._rope(k, pos)
        if self.window is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask[:T, :T], is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, D)
        return self.proj(y)

    def forward_chunk(self, x: torch.Tensor, cache=None, position: int = 0):
        """Streaming chunk forward with KV cache; supports sliding-window or full attention."""
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        pos = torch.arange(position, position + T, device=x.device)
        q = self._rope(q, pos)
        k = self._rope(k, pos)
        if cache is not None:
            keys = torch.cat([cache[0], k], dim=2)
            vals = torch.cat([cache[1], v], dim=2)
        else:
            keys, vals = k, v
        Lc = keys.shape[2] - T
        key_origin = position - Lc
        if self.window is not None:
            W = self.window
            kpos_all = torch.arange(key_origin, position + T, device=x.device)
            outs = []
            for s0 in range(0, T, W):
                s1 = min(T, s0 + W)
                qpos = pos[s0:s1]
                ki0 = max(0, (position + s0 - W + 1) - key_origin)
                ki1 = Lc + s1
                kpos = kpos_all[ki0:ki1]
                allowed = (kpos[None, :] <= qpos[:, None]) & (kpos[None, :] > qpos[:, None] - W)
                outs.append(F.scaled_dot_product_attention(
                    q[:, :, s0:s1], keys[:, :, ki0:ki1], vals[:, :, ki0:ki1],
                    attn_mask=allowed[None, None]))
            y_cat = torch.cat(outs, dim=2) if outs else q.new_zeros((B, self.n_heads, 0, self.head_dim))
            keep = W - 1
            new_cache = None if keep <= 0 else (keys[:, :, -keep:].clone(), vals[:, :, -keep:].clone())
            if W == 1:
                y_cat = F.scaled_dot_product_attention(q, k, v)  # only current token
                new_cache = None
        else:
            kpos = torch.arange(key_origin, position + T, device=x.device)
            allowed = kpos[None, :] <= pos[:, None]
            y_cat = F.scaled_dot_product_attention(q, keys, vals, attn_mask=allowed[None, None])
            new_cache = (keys, vals)
        y = y_cat.transpose(1, 2).reshape(B, T, D)
        return self.proj(y), new_cache


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ctx: int, mlp_ratio: float, window: int | None):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, ctx, window)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_chunk(self, x: torch.Tensor, cache=None, position: int = 0):
        out, new_cache = self.attn.forward_chunk(self.norm1(x), cache, position)
        x = x + out
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, ctx: int, mlp_ratio: float = 4.0, window: int | None = None):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, ctx, mlp_ratio, window) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))

    def init_stream_state(self) -> dict:
        return {"position": 0, "caches": [None] * len(self.blocks)}

    def forward_chunk(self, ids: torch.Tensor, state=None):
        """Chunked prefill with KV-cache carry; returns (logits, new_state)."""
        if state is None:
            state = self.init_stream_state()
        position = state["position"]
        x = self.emb(ids)
        new_caches = []
        for block, cache in zip(self.blocks, state["caches"]):
            x, nc = block.forward_chunk(x, cache, position)
            new_caches.append(nc)
        logits = self.lm_head(self.norm(x))
        return logits, {"position": position + ids.shape[1], "caches": new_caches}
