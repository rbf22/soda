"""B2 baseline: sliding-window Transformer (local attention over a fixed window).

Reuses the Transformer++ stack with ``window`` set; a global-token variant can be
added later.
"""
from __future__ import annotations

from .transformer_pp import TransformerLM


def SlidingWindowLM(vocab_size: int, d_model: int, n_layers: int, n_heads: int, ctx: int, window: int, mlp_ratio: float = 4.0) -> TransformerLM:
    return TransformerLM(vocab_size, d_model, n_layers, n_heads, ctx, mlp_ratio=mlp_ratio, window=window)
