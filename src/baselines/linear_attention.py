"""B3 baseline: Gated Linear Attention (data-dependent decay) LM.

A chunkwise-parallel gated linear attention (GLA) peer to the SODA hybrid arms:
per-head state ``S_t = exp(-g_t) S_{t-1} + k_t v_t^T`` with a data-dependent
scalar log-decay ``g_t = softplus(gate_proj(x_t) + b_h) > 0``, exclusive readout
``o_t = q_t^T S_{t-1}``, RMSNorm, RoPE-free, SwiGLU MLP, tied embeddings.

The chunked form is numerically safe without inverse powers of the decay: within
a chunk with cumulative gates ``G_i = sum_{s<=i} g_s``,

    intra(i) = sum_{j<i} exp(-(G_{i-1} - G_j)) (q_i . k_j) v_j
    inter(i) = exp(-G_{i-1}) q_i^T S_in
    S_new    = exp(-G_L) S_in + sum_j exp(-(G_L - G_j)) k_j v_j^T

All exponents are <= 0 after masking, so ``exp`` is bounded in (0, 1].
``forward_chunk`` streams across arbitrary chunk boundaries with the same state
carry as ``forward`` (exact up to floating point).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import RMSNorm, SwiGLU


class GatedLinearAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 64,
                 half_life_min: float = 16.0, half_life_max: float = 4096.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gate = nn.Linear(d_model, n_heads, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        # Per-head gate bias -> initial log-decay a_h such that softplus(a_h)=1/HL_h,
        # with half-lives log-spaced in [half_life_min, half_life_max].
        hls = torch.logspace(
            torch.log10(torch.tensor(half_life_min)).item(),
            torch.log10(torch.tensor(half_life_max)).item(),
            n_heads,
        )
        rates = 1.0 / hls
        self.register_buffer(
            "gate_init_bias",
            torch.log(torch.expm1(torch.clamp(rates, min=1e-7, max=50.0))),
            persistent=False,
        )
        self.reset_gate_bias()

    def reset_gate_bias(self) -> None:
        with torch.no_grad():
            self.gate.bias.copy_(self.gate_init_bias)

    def _chunk(self, q, k, v, g, S_in):
        """One chunk. q,k,v: [B,T,H,d]; g: [B,T,H] >0; S_in: [B,H,d,d] or None."""
        B, T, H, d = q.shape
        qh = q.transpose(1, 2)                                    # [B,H,T,d]
        kh = k.transpose(1, 2)
        vh = v.transpose(1, 2)
        gh = g.transpose(1, 2).float()                            # [B,H,T]
        G = torch.cumsum(gh, dim=-1)                              # inclusive
        Gprev = G - gh                                            # exclusive
        if S_in is None:
            S_in = q.new_zeros((B, H, d, d), dtype=torch.float32)
        else:
            S_in = S_in.to(torch.float32)
        # intra-chunk: only j < i (exclusive readout)
        scores = torch.matmul(qh, kh.transpose(-1, -2))           # [B,H,T,T]
        diff = Gprev.unsqueeze(-1) - G.unsqueeze(-2)              # (i,j) = G_{i-1} - G_j
        causal = torch.arange(T, device=q.device).unsqueeze(-1) > \
            torch.arange(T, device=q.device).unsqueeze(0)         # [T,T] j<i
        weights = torch.exp(-diff.clamp(min=0.0)) * causal
        intra = torch.matmul(scores * weights, vh)                # [B,H,T,d]
        # inter-chunk: exp(-G_{i-1}) q_i^T S_in
        q_scale = torch.exp(-Gprev).unsqueeze(-1)
        inter = torch.matmul(qh * q_scale, S_in)                  # [B,H,T,d]
        out = (intra + inter).transpose(1, 2).reshape(B, T, H * d)
        # state update
        G_last = G[:, :, -1]                                      # [B,H]
        decay_k = torch.exp(-(G_last.unsqueeze(-1) - G))          # [B,H,T]
        kv = torch.matmul((kh.float() * decay_k.unsqueeze(-1)).transpose(-1, -2), vh.float())
        S_new = torch.exp(-G_last).unsqueeze(-1).unsqueeze(-1) * S_in + kv
        return out.to(q.dtype), S_new.to(q.dtype)

    def _run_chunks(self, x, S_in, chunk_size):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)                      # each [B,H,T,d]
        q = q.transpose(1, 2)                                     # [B,T,H,d]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        g = F.softplus(self.gate(x).float() + 1e-6)               # [B,T,H] > 0
        outs = []
        S = S_in
        for s0 in range(0, T, chunk_size):
            s1 = min(T, s0 + chunk_size)
            o, S = self._chunk(q[:, s0:s1], k[:, s0:s1], v[:, s0:s1], g[:, s0:s1], S)
            outs.append(o)
        y = torch.cat(outs, dim=1) if outs else x.new_zeros((B, 0, self.d_model))
        return self.proj(y), S

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._run_chunks(x, None, self.chunk_size)[0]

    def forward_chunk(self, x: torch.Tensor, state=None):
        return self._run_chunks(x, state, self.chunk_size)


class GLABlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, chunk_size: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = GatedLinearAttention(d_model, n_heads, chunk_size)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_chunk(self, x: torch.Tensor, state=None):
        out, new_state = self.attn.forward_chunk(self.norm1(x), state)
        x = x + out
        x = x + self.mlp(self.norm2(x))
        return x, new_state


class LinearAttentionLM(nn.Module):
    """GLA language model baseline (B3)."""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int,
                 ctx: int, mlp_ratio: float = 4.0, chunk_size: int = 64):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            GLABlock(d_model, n_heads, chunk_size, mlp_ratio) for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight
        self.apply(self._init_weights)
        self.reset_gate_biases()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def reset_gate_biases(self) -> None:
        for block in self.blocks:
            block.attn.reset_gate_bias()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))

    def init_stream_state(self) -> dict:
        return {"position": 0, "states": [None] * len(self.blocks)}

    def forward_chunk(self, ids: torch.Tensor, state=None):
        if state is None:
            state = self.init_stream_state()
        x = self.emb(ids)
        new_states = []
        for block, st in zip(self.blocks, state["states"]):
            x, ns = block.forward_chunk(x, st)
            new_states.append(ns)
        logits = self.lm_head(self.norm(x))
        return logits, {"position": state["position"] + ids.shape[1], "states": new_states}
