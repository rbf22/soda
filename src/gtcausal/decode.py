"""Incremental decoding for the causal GTFormer LM (SODA).

Per layer we keep a binary-counter (Fenwick) stack of summary nodes. Appending a
token is a binary increment with carries; the prefix context for token ``t`` is a
left fold of the stack, oldest/largest first, matching ``top_down_prefix`` exactly
(``test_decode_equivalence`` verifies bit-for-bit agreement within tolerance).

With ``use_expander=True`` we additionally keep every node per level (O(T) state),
since the causal back-pointer can reference any earlier node at the same level.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backpointer import get_backpointer
from .model import GTCausalLM
from .tree import next_power_of_two


class _LayerState:
    __slots__ = ("stack", "nodes", "prev_x", "use_expander", "assoc_stack",
                 "assoc_state", "assoc_count", "sliding_cache")

    def __init__(self, use_expander: bool):
        self.stack: List[Tuple[int, Optional[int], torch.Tensor]] = []  # (level, idx, S) oldest first
        self.nodes: Optional[Dict[int, List[torch.Tensor]]] = {} if use_expander else None
        self.prev_x: Optional[torch.Tensor] = None
        self.use_expander = use_expander
        self.assoc_stack: List[Tuple[int, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        # chunkwise/decayed memory: running inclusive state (read before push) + exact token count
        self.assoc_state: Optional[torch.Tensor] = None
        self.assoc_count: int = 0
        # sliding-window attention: last (window - 1) rotated (k, v) pairs
        self.sliding_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []


class GTCausalDecoder:
    """Reference step-by-step decoder. Not optimized (intended for correctness tests)."""

    def __init__(self, model: GTCausalLM):
        self.model = model
        self.config = model.config

    def _bp_tables(self, T_pad: int) -> Dict[int, torch.Tensor]:
        tables: Dict[int, torch.Tensor] = {}
        if not self.config.use_expander:
            return tables
        for lvl in range(T_pad.bit_length()):
            n = T_pad >> lvl
            tables[lvl] = get_backpointer(lvl, n, self.config.seed, self.config.expander_mode)
        return tables

    def _expand(self, layer, st: _LayerState, lvl: int, idx: int, h: torch.Tensor, bp_tables) -> torch.Tensor:
        if idx == 0:
            return h  # no earlier node
        bp = int(bp_tables[lvl][idx].item())
        src = st.nodes[lvl][bp]
        return layer._expander(lvl, h, src)

    def _step_layer(self, layer, st: _LayerState, x: torch.Tensor, bp_tables, t: int) -> torch.Tensor:
        cfg = self.config
        x_in = x

        # leaf (LEFT-neighbour shift; zero at t=0) -- applied to pre-norm'd input
        xn = layer.norm1(x)
        if cfg.use_shift:
            prev = st.prev_x if st.prev_x is not None else torch.zeros_like(xn)
            u_raw = layer.leaf.forward_normalized(prev, xn)
        else:
            u_raw = layer.leaf.forward_normalized(None, xn)
        if cfg.node_channels > 1:
            u = u_raw.mean(dim=-2) * layer.channel_scale  # [B,D]
        else:
            u = u_raw

        if cfg.node_channels > 1:
            # prefix context: fold over Fenwick stack per channel, then fold channels for D
            P_ch = torch.zeros_like(u_raw)  # [B,K,D]
            for lvl, _idx, S in st.stack:
                P_ch = layer._merge(lvl + 1, P_ch, S)
            P_fold = P_ch.mean(dim=-2) * layer.channel_scale
            # content attention over the O(K log T) live block channels
            if st.stack:
                blocks = torch.stack([S for _lvl, _idx, S in st.stack], dim=1)  # [B,n,K,D]
                blocks = blocks.reshape(blocks.shape[0], -1, blocks.shape[-1])
                q = layer.prefix_q(u)
                k = layer.prefix_k(blocks)
                scores = (q.unsqueeze(1) * k).sum(dim=-1) / (u.shape[-1] ** 0.5)
                weights = scores.softmax(dim=1)
                B_att = (weights.unsqueeze(-1) * blocks).sum(dim=1)
            else:
                B_att = torch.zeros_like(u)
            if cfg.block_readout:
                P = torch.cat([P_fold, B_att], dim=-1)
            else:
                P = P_fold + B_att
        elif not cfg.tree_context:
            # tree pathway removed: zero prefix context (mirrors model.forward)
            P = torch.zeros((u.shape[0], layer.tok_out.context_dim), device=u.device, dtype=u.dtype)
        else:
            # prefix context: left fold over the Fenwick stack, oldest/largest first
            P = torch.zeros_like(u)
            for lvl, _idx, S in st.stack:
                P = layer._merge(lvl + 1, P, S)
            if cfg.prefix_attention or cfg.block_readout:
                if st.stack:
                    blocks = torch.stack([S for _lvl, _idx, S in st.stack], dim=1)  # [B,K,D]
                    q = layer.prefix_q(u)
                    k = layer.prefix_k(blocks)
                    scores = (q.unsqueeze(1) * k).sum(dim=-1) / (u.shape[-1] ** 0.5)
                    weights = scores.softmax(dim=1)
                    B_att = (weights.unsqueeze(-1) * blocks).sum(dim=1)
                else:
                    B_att = torch.zeros_like(u)
                if cfg.block_readout:
                    P = torch.cat([P, B_att], dim=-1)
                else:
                    P = P + B_att

        tree_out = layer.tok_out(u.unsqueeze(1), P.unsqueeze(1)).squeeze(1)
        if layer.assoc_mem is not None:
            am = layer.assoc_mem
            uu = am.input_norm_layer(u) if am.input_norm else u
            q, k, key, v = am._project(uu)
            leaf_matrix = key.unsqueeze(-1) * v.unsqueeze(-2)
            z = key if am.collect_z else None
            if not am.use_count:
                c = None
            elif am.count_mode == "unit":
                c = torch.ones(uu.shape[0], 1, device=uu.device, dtype=uu.dtype)
            else:
                c = F.softplus(am.c_proj(uu) + am.count_bias)
            if am.chunk_size > 0:
                # chunkwise/decayed memory: O(1) running state per head (mirrors _forward_chunked)
                B = u.shape[0]
                H, s = am.n_heads, am.head_dim
                q = q.reshape(B, H, s)
                key = key.reshape(B, H, s)
                v = v.reshape(B, H, s)
                if st.assoc_state is None:
                    st.assoc_state = am.init_state(B, u.device, u.dtype)
                cc = None
                if am.use_count:
                    if am.count_mode == "unit":
                        cc = torch.full((B, 1), float(st.assoc_count), device=u.device, dtype=u.dtype)
                    else:
                        cc = F.softplus(am.c_proj(uu) + am.count_bias)
                tree_out = tree_out + am.readout_state(q, st.assoc_state, cc)
                st.assoc_state = am.push_state(st.assoc_state, key, v)
            else:
                tree_out = tree_out + am.query(q, st.assoc_stack)
                am.push(st.assoc_stack, leaf_matrix, z, c)
            st.assoc_count += 1
        x = x_in + tree_out
        if layer.sliding_attn is not None:
            x = x + layer.sliding_attn.step(layer.norm_sliding(x), st.sliding_cache, t)
        if layer.swiglu is not None:
            x = x + layer.swiglu(layer.norm2(x))

        # update state: save (normalized) layer input, push leaf node, carry
        st.prev_x = xn
        if cfg.tree_context:
            self._push(layer, st, u_raw, bp_tables)
        return x

    def _push(self, layer, st: _LayerState, u: torch.Tensor, bp_tables) -> None:
        if st.nodes is not None:
            idx0 = len(st.nodes.get(0, []))
            st.nodes.setdefault(0, []).append(u)
        else:
            idx0 = None
        st.stack.append((0, idx0, u))

        while len(st.stack) >= 2 and st.stack[-1][0] == st.stack[-2][0]:
            lvl, idx_r, right = st.stack.pop()
            _lvl, idx_l, left = st.stack.pop()
            assert _lvl == lvl
            if st.nodes is not None:
                left = self._expand(layer, st, lvl, idx_l, left, bp_tables)
                right = self._expand(layer, st, lvl, idx_r, right, bp_tables)
            parent = layer._merge(lvl + 1, left, right)
            if st.nodes is not None:
                pidx = len(st.nodes.get(lvl + 1, []))
                st.nodes.setdefault(lvl + 1, []).append(parent)
            else:
                pidx = None
            st.stack.append((lvl + 1, pidx, parent))

    @torch.no_grad()
    def decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        model = self.model
        B, T = input_ids.shape
        T_pad = next_power_of_two(T)
        bp_tables = self._bp_tables(T_pad)
        states = [_LayerState(self.config.use_expander) for _ in range(model.config.n_layers)]

        logits = []
        for t in range(T):
            x = model.emb(input_ids[:, t])
            for li, layer in enumerate(model.layers):
                x = self._step_layer(layer, states[li], x, bp_tables, t)
            logits.append(model.lm_head(model.norm(x)))
        return torch.stack(logits, dim=1)


def decode_logits(model: GTCausalLM, input_ids: torch.Tensor) -> torch.Tensor:
    """Run the reference decoder over a full sequence and return logits ``[B, T, V]``."""
    return GTCausalDecoder(model).decode(input_ids)
