"""Causal per-token GTFormer language model (SODA).

Stacked ``TreeMixerLayer`` blocks: each is a tree-mixer (leaf shift -> bottom-up
contraction -> prefix broadcast -> per-token gated update) followed by a token-wise
SwiGLU MLP, pre-norm residual (spec §4.2–§4.3).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GTCausalConfig
from .associative_memory import AssociativeMemory
from .local_attention import LocalAttention, SlidingWindowAttention
from .tree import (
    Expander,
    LeafShift,
    RMSNorm,
    SwiGLU,
    TokenOutput,
    bottom_up,
    make_merge,
    next_power_of_two,
    top_down_prefix,
)


class TreeMixerLayer(nn.Module):
    def __init__(self, config: GTCausalConfig):
        super().__init__()
        d = config.d_model
        self.config = config
        self.norm1 = RMSNorm(d, eps=config.norm_eps)
        self.channel_scale = float(config.node_channels) ** 0.5
        self.leaf = LeafShift(d, config.leaf_mlp_hidden, use_shift=config.use_shift,
                              eps=config.norm_eps, n_channels=config.node_channels)

        if config.share_across_levels:
            self.merge = make_merge(config)
            self.expander = Expander(d, config.b_exp_init) if config.use_expander else None
        else:
            # per-level weights (ablation); depth = log2(max_train_len)
            Lmax = max(1, (config.max_train_len - 1).bit_length())
            self.merge = nn.ModuleList([make_merge(config) for _ in range(Lmax + 1)])
            self.expander = nn.ModuleList(
                [Expander(d, config.b_exp_init) for _ in range(Lmax)] if config.use_expander else []
            )
            self.use_expander = config.use_expander

        self.tok_out = TokenOutput(d, config.gate_mlp_hidden,
                                   context_dim=2 * d if config.block_readout else None)
        self.norm2 = RMSNorm(d, eps=config.norm_eps)
        self.swiglu = SwiGLU(d, config.mlp_ratio) if config.swiglu_mlp else None
        self.norm_local = RMSNorm(d, eps=config.norm_eps) if config.local_attn_block > 0 else None
        self.local_attn = (
            LocalAttention(d, config.local_attn_heads, config.local_attn_block)
            if config.local_attn_block > 0
            else None
        )
        self.prefix_q = (
            nn.Linear(d, d, bias=False)
            if (config.prefix_attention or config.block_readout or config.node_channels > 1)
            else None
        )
        self.prefix_k = (
            nn.Linear(d, d, bias=False)
            if (config.prefix_attention or config.block_readout or config.node_channels > 1)
            else None
        )
        self.assoc_mem = (
            AssociativeMemory(
                d, config.associative_mem_state, config.associative_mem_mode,
                normalize=config.associative_mem_normalize,
                hybrid=config.associative_mem_hybrid,
                key_feature=config.associative_mem_key_feature,
                use_count=config.associative_mem_count,
                count_mode=config.associative_mem_count_mode,
                count_readout=config.associative_mem_count_readout,
                eps=config.associative_mem_eps,
                count_init_bias=config.associative_mem_count_init_bias,
                readout_scale=config.associative_mem_readout_scale,
                qk_norm=config.associative_mem_qk_norm,
                value_norm=config.associative_mem_value_norm,
                input_norm=config.associative_mem_input_norm,
                heads=config.associative_mem_heads,
                decay=config.associative_mem_decay,
                decay_half_life_min=config.associative_mem_decay_half_life_min,
                decay_half_life_max=config.associative_mem_decay_half_life_max,
                chunk_size=config.associative_mem_chunk_size,
                rule=config.associative_mem_rule,
                delta_a_bias_init=config.associative_mem_delta_a_bias_init,
            )
            if config.associative_mem_state > 0
            else None
        )
        # optional sliding-window attention branch (own residual path, like the tree branch)
        self.norm_sliding = RMSNorm(d, eps=config.norm_eps) if config.sliding_attn_window > 0 else None
        self.sliding_attn = (
            SlidingWindowAttention(d, config.sliding_attn_heads, config.sliding_attn_window,
                                   config.max_train_len)
            if config.sliding_attn_window > 0
            else None
        )
        # tree pathway removed: the token output sees a zero prefix context instead
        self.tree_context = config.tree_context

    def forward_chunk(self, x: torch.Tensor, state=None, position: int = 0):
        """Streaming chunk forward for the tree-off configuration.

        Carries the chunkwise associative memory state and the sliding-attention KV
        cache across chunks (``state`` is ``None`` or ``(assoc_state, sliding_cache)``),
        so logits match a single parallel forward over the concatenated chunks.
        """
        if self.config.tree_context:
            raise NotImplementedError("streaming chunk prefill requires tree_context=False")
        if self.local_attn is not None:
            raise NotImplementedError("streaming chunk prefill does not support local_attn_block yet")
        assoc_state, sliding_cache, prev_norm = (None, None, None) if state is None else state
        xn = self.norm1(x)
        if self.config.use_shift:
            prev = torch.zeros_like(xn[:, :1]) if prev_norm is None else prev_norm
            x_prev = torch.cat([prev, xn[:, :-1]], dim=1)
            u_raw = self.leaf.forward_normalized(x_prev, xn)
        else:
            u_raw = self.leaf.forward_normalized(None, xn)
        if self.config.node_channels > 1:
            u = u_raw.mean(dim=-2) * self.channel_scale
        else:
            u = u_raw
        P = torch.zeros((u.shape[0], u.shape[1], self.tok_out.context_dim),
                        device=u.device, dtype=u.dtype)
        tree_out = self.tok_out(u, P)
        new_assoc = None
        if self.assoc_mem is not None:
            if self.config.associative_mem_chunk_size <= 0:
                raise NotImplementedError(
                    "streaming chunk prefill with memory requires associative_mem_chunk_size > 0")
            mem_out, new_assoc = self.assoc_mem.forward_chunk(u, assoc_state)
            tree_out = tree_out + mem_out
        x = x + tree_out
        new_sliding = None
        if self.sliding_attn is not None:
            s_out, new_sliding = self.sliding_attn.forward_chunk(
                self.norm_sliding(x), sliding_cache, position)
            x = x + s_out
        if self.swiglu is not None:
            x = x + self.swiglu(self.norm2(x))
        new_prev = xn[:, -1:]
        return x, (new_assoc, new_sliding, new_prev)

    def _merge_scalar(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.config.share_across_levels:
            return self.merge(level, a, b)
        return self.merge[level](level, a, b)

    def _merge(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.config.node_channels > 1:
            # Apply the shared merge independently to every channel (flatten leading dims:
            # [B,N,K,D] -> [B*N*K,D] or decode [B,K,D] -> [B*K,D]).
            shape = a.shape
            out = self._merge_scalar(level, a.reshape(-1, shape[-1]), b.reshape(-1, b.shape[-1]))
            return out.reshape(shape)
        return self._merge_scalar(level, a, b)

    def _expander_scalar(self, level: int, h: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        if self.config.share_across_levels:
            return self.expander(h, src)
        return self.expander[level](h, src)

    def _expander(self, level: int, h: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        if self.config.node_channels > 1:
            shape = h.shape
            out = self._expander_scalar(level, h.reshape(-1, shape[-1]), src.reshape(-1, src.shape[-1]))
            return out.reshape(shape)
        return self._expander_scalar(level, h, src)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        T_pad = next_power_of_two(T)
        L = T_pad.bit_length() - 1  # T_pad = 2**L
        if T != T_pad:
            x = F.pad(x, (0, 0, 0, T_pad - T))

        u_raw = self.leaf(self.norm1(x))
        if self.config.node_channels > 1:
            # mean of K independent channel outputs; rescale by sqrt(K) to preserve
            # the single-channel init variance (token repr + prefix gate scale)
            u = u_raw.mean(dim=-2) * self.channel_scale  # [B, T, D] token representation
        else:
            u = u_raw

        if not self.tree_context:
            # ablation: no tree. The token-output MLP still runs on u (with zero context
            # features), so parameter shapes match the full model exactly.
            P = torch.zeros((u.shape[0], u.shape[1], self.tok_out.context_dim),
                            device=u.device, dtype=u.dtype)
        else:
            # bottom-up summaries (with optional expander at each level)
            S = [u_raw]
            for l in range(1, L + 1):
                h = S[l - 1]
                if self.config.use_expander:
                    n = h.shape[1]
                    bp = self._backpointer(l - 1, n).to(h.device)
                    valid = bp >= 0
                    src = h[:, bp.clamp(min=0)]
                    mask = valid.view(1, -1, *([1] * (h.dim() - 2)))
                    h = torch.where(mask, self._expander(l - 1, h, src), h)
                S.append(self._merge(l, h[:, 0::2], h[:, 1::2]))

            if self.config.node_channels > 1:
                # K-channel nodes: content-attend over the O(K log N) live block channels;
                # fold the K-channel prefix context to D for the token-output gate.
                P_ch = top_down_prefix(S, self._merge, L)  # [B,T,K,D]
                P_fold = P_ch.mean(dim=-2) * self.channel_scale
                B_att = self._channel_block_attention(u, S, L)
                if self.config.block_readout:
                    P = torch.cat([P_fold, B_att], dim=-1)
                else:
                    P = P_fold + B_att
            else:
                P = top_down_prefix(S, self._merge, L)
                if self.config.block_readout:
                    # widen the readout: additive fold (counting/aggregate) + content-attended block summary (retrieval)
                    B = self._prefix_attention(u, S, L)
                    P = torch.cat([P, B], dim=-1)
                elif self.prefix_q is not None:
                    P = P + self._prefix_attention(u, S, L)
        tree_out = self.tok_out(u, P)
        if self.assoc_mem is not None:
            tree_out = tree_out + self.assoc_mem(u)
        x = x + tree_out

        if self.sliding_attn is not None:
            x = x + self.sliding_attn(self.norm_sliding(x))
        if self.local_attn is not None:
            x = x + self.local_attn(self.norm_local(x))
        if self.swiglu is not None:
            x = x + self.swiglu(self.norm2(x))

        if T != T_pad:
            x = x[:, :T]
        return x

    def _prefix_attention(self, u: torch.Tensor, S, L: int) -> torch.Tensor:
        """Content-based attention over the O(log T) Fenwick blocks of each prefix."""
        if L == 0:
            return torch.zeros_like(u)
        B, T, D = u.shape
        device = u.device
        t = torch.arange(T, device=device)
        levels = torch.arange(L, device=device)
        idx = (t[:, None] >> (levels[None, :] + 1)) * 2
        mask = ((t[:, None] >> levels[None, :]) & 1).bool()
        blocks = torch.stack([S[k][:, idx[:, k]] for k in range(L)], dim=2)  # [B,T,L,D]
        q = self.prefix_q(u)
        k = self.prefix_k(blocks)
        scores = (q.unsqueeze(2) * k).sum(dim=-1) / (D ** 0.5)
        scores = scores.masked_fill(~mask.unsqueeze(0), -1e4)
        weights = scores.softmax(dim=2)
        weights = weights * mask.any(dim=1).unsqueeze(0).unsqueeze(-1)  # t=0 -> zero
        return (weights.unsqueeze(-1) * blocks).sum(dim=2)

    def _channel_block_attention(self, u: torch.Tensor, S, L: int) -> torch.Tensor:
        """Content attention over the O(K log T) live Fenwick block channels.

        Each live block contributes ``node_channels`` candidate vectors; the query
        selects among all live block channels rather than one pooled vector.
        """
        if L == 0:
            return torch.zeros_like(u)
        B, T, D = u.shape
        K = self.config.node_channels
        device = u.device
        t = torch.arange(T, device=device)
        levels = torch.arange(L, device=device)
        idx = (t[:, None] >> (levels[None, :] + 1)) * 2  # [T,L]
        mask = ((t[:, None] >> levels[None, :]) & 1).bool()  # [T,L]
        # S[k] is [B, T>>k, K, D]; gather block per token -> [B,T,L,K,D]
        blocks = torch.stack([S[k][:, idx[:, k]] for k in range(L)], dim=2)
        blocks = blocks.reshape(B, T, L * K, D)
        mask = mask.unsqueeze(-1).expand(T, L, K).reshape(T, L * K)
        q = self.prefix_q(u)  # [B,T,D]
        k = self.prefix_k(blocks)  # [B,T,LK,D]
        scores = (q.unsqueeze(2) * k).sum(dim=-1) / (D ** 0.5)  # [B,T,LK]
        scores = scores.masked_fill(~mask.unsqueeze(0), -1e4)
        weights = scores.softmax(dim=2)
        weights = weights * mask.any(dim=1).unsqueeze(0).unsqueeze(-1)  # t=0 -> zero
        return (weights.unsqueeze(-1) * blocks).sum(dim=2)

    def _backpointer(self, level: int, n: int) -> torch.Tensor:
        from .backpointer import get_backpointer

        return get_backpointer(level, n, self.config.seed, self.config.expander_mode)


class GTCausalLM(nn.Module):
    def __init__(self, config: GTCausalConfig):
        super().__init__()
        self.config = config
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TreeMixerLayer(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # weight tying
        self.lm_head.weight = self.emb.weight
        # weight-tied looping: the same layer stack is applied n_loops times; with
        # loop_li_heads each loop index gets its own LM head (LoopSpec-style drafts).
        self.n_loops = config.n_loops
        if config.n_loops > 1 and config.loop_li_heads:
            self.li_heads = nn.ModuleList(
                [nn.Linear(config.d_model, config.vocab_size, bias=False) for _ in range(config.n_loops)]
            )
        else:
            self.li_heads = None
        self.apply(self._init_weights)
        if config.associative_mem_small_o_init:
            for layer in self.layers:
                if getattr(layer, "assoc_mem", None) is not None:
                    ds = layer.assoc_mem.d_state
                    nn.init.normal_(layer.assoc_mem.o_proj.weight, mean=0.0, std=0.02 / (ds ** 0.5))
        if config.associative_mem_rule == "delta":
            # Delta-rule keys are L2-normalized (norm 1) instead of RMS-normalized
            # (norm sqrt(head_dim)), so the raw recall readout is sqrt(head_dim)
            # smaller than the additive path. Scale only the recall columns of
            # o_proj in-place to match its signal (the exact count register column
            # is identical for both rules and must keep its normal scale). Without
            # this the recall contribution is too weak for MQAR at 0.02 init.
            for layer in self.layers:
                am = getattr(layer, "assoc_mem", None)
                if am is not None:
                    w = am.o_proj.weight
                    w.data[:, :am.output_width].mul_(math.sqrt(am.head_dim))
        # special bias parameters (b_exp, b_override) are nn.Parameter, not Linear,
        # so they keep their explicit initializations.

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _loop_forward_impl(self, input_ids: torch.Tensor, collect: bool = False):
        """Run the (possibly weight-tied) layers; returns final logits and optional per-LI logits."""
        B, T = input_ids.shape
        T_pad = next_power_of_two(T)
        if T != T_pad:
            input_ids = F.pad(input_ids, (0, T_pad - T), value=0)
        x = self.emb(input_ids)
        n_loops = getattr(self.config, "n_loops", 1)
        per_li = [] if collect else None
        if n_loops == 1:
            for layer in self.layers:
                x = layer(x)
            x = self.norm(x)
            logits = self.lm_head(x)
            if collect:
                per_li.append(logits[:, :T])
        else:
            for li in range(n_loops):
                for layer in self.layers:
                    x = layer(x)
                if collect:
                    h = self.norm(x)
                    head = self.li_heads[li] if self.li_heads is not None else self.lm_head
                    per_li.append(head(h)[:, :T])
            x = self.norm(x)
            logits = self.lm_head(x)
        return logits[:, :T], per_li

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self._loop_forward_impl(input_ids, collect=False)
        return logits

    def forward_loop_logits(self, input_ids: torch.Tensor):
        """Per-loop-index logits (using per-LI heads when enabled, else lm_head)."""
        _, per_li = self._loop_forward_impl(input_ids, collect=True)
        return per_li

    def forward_aux(self, input_ids: torch.Tensor):
        """Return ``(final_logits, per_li_logits)`` in one looped pass (for aux loss / probes)."""
        return self._loop_forward_impl(input_ids, collect=True)

    def init_stream_state(self) -> dict:
        """Initial state for :meth:`forward_chunk` (tree-off streaming prefill)."""
        n_loops = getattr(self.config, "n_loops", 1)
        if n_loops == 1:
            layers = [None] * self.config.n_layers
        else:
            layers = [[None] * self.config.n_layers for _ in range(n_loops)]
        return {"position": 0, "layers": layers}

    def forward_chunk(self, input_ids: torch.Tensor, state=None):
        """Process a chunk with carried cross-chunk state; returns (logits, new_state).

        Only the tree-off pathway is streamable for now (chunked/decayed memory +
        sliding-window attention). ``position`` is tracked in ``state`` so RoPE uses
        absolute positions across chunks and context can exceed ``max_train_len``.
        """
        if self.config.tree_context:
            raise NotImplementedError("streaming chunk prefill requires tree_context=False")
        if state is None:
            state = self.init_stream_state()
        position = state["position"]
        layers = state["layers"]
        x = self.emb(input_ids)
        n_loops = getattr(self.config, "n_loops", 1)
        if n_loops == 1:
            new_layers = []
            for layer, st in zip(self.layers, layers):
                x, ns = layer.forward_chunk(x, st, position)
                new_layers.append(ns)
        else:
            new_layers = []
            for li in range(n_loops):
                loop_new = []
                for layer, st in zip(self.layers, layers[li]):
                    x, ns = layer.forward_chunk(x, st, position)
                    loop_new.append(ns)
                new_layers.append(loop_new)
        logits = self.lm_head(self.norm(x))
        return logits, {"position": position + input_ids.shape[1], "layers": new_layers}
