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
                 "assoc_state", "assoc_count", "assoc_count_value", "sliding_cache")

    def __init__(self, use_expander: bool):
        self.stack: List[Tuple[int, Optional[int], torch.Tensor]] = []  # (level, idx, S) oldest first
        self.nodes: Optional[Dict[int, List[torch.Tensor]]] = {} if use_expander else None
        self.prev_x: Optional[torch.Tensor] = None
        self.use_expander = use_expander
        self.assoc_stack: List[Tuple[int, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        # chunkwise/decayed memory: running inclusive state (read before push) + exact token count
        self.assoc_state: Optional[torch.Tensor] = None
        self.assoc_count: int = 0
        # learned_softplus chunked mode: running sum of previous count leaves [B, 1]
        self.assoc_count_value: Optional[torch.Tensor] = None
        # sliding-window attention: last (window - 1) rotated (k, v) pairs
        self.sliding_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def snapshot(self):
        """Reference-only snapshot (all state updates are functional, so tensors are shared)."""
        return (
            list(self.stack),
            None if self.nodes is None else {k: list(v) for k, v in self.nodes.items()},
            self.prev_x,
            list(self.assoc_stack),
            self.assoc_state,
            self.assoc_count,
            self.assoc_count_value,
            list(self.sliding_cache),
        )

    def restore(self, snap) -> None:
        (stack, nodes, prev_x, assoc_stack, assoc_state, assoc_count,
         assoc_count_value, sliding_cache) = snap
        self.stack = list(stack)
        self.nodes = None if nodes is None else {k: list(v) for k, v in nodes.items()}
        self.prev_x = prev_x
        self.assoc_stack = list(assoc_stack)
        self.assoc_state = assoc_state
        self.assoc_count = assoc_count
        self.assoc_count_value = assoc_count_value
        self.sliding_cache = list(sliding_cache)


class DecodeSnapshot:
    """Opaque rollback token for :class:`GTCausalDecoder` (no tensor bytes copied)."""

    __slots__ = ("t", "states")

    def __init__(self, t: int, states):
        self.t = t
        self.states = states


class GTCausalDecoder:
    """Reference step-by-step decoder. Not optimized (intended for correctness tests).

    Supports a persistent session (:meth:`reset_session`, :meth:`step`,
    :meth:`snapshot`, :meth:`restore`) so draft tokens can be rolled back without
    replaying accepted-token forward passes. All state updates are functional
    (new tensors / copied Python containers), so snapshots are reference copies.
    """

    def __init__(self, model: GTCausalLM):
        self.model = model
        self.config = model.config
        self._states = None
        self._t = 0
        self._bp_cache: Dict[int, Dict[int, torch.Tensor]] = {}

    def _allocate_states(self):
        n_loops = getattr(self.config, "n_loops", 1)
        if n_loops == 1:
            return [_LayerState(self.config.use_expander) for _ in range(self.config.n_layers)]
        return [[_LayerState(self.config.use_expander) for _ in range(self.config.n_layers)]
                for _ in range(n_loops)]

    def reset_session(self):
        """Start (or restart) a decoding session at position 0."""
        self._states = self._allocate_states()
        self._t = 0
        return self

    def _ensure_session(self):
        if self._states is None:
            self.reset_session()

    def _bp_tables_for_step(self):
        if not self.config.use_expander:
            return {}
        T_pad = next_power_of_two(max(self._t + 1, 1))
        if T_pad not in self._bp_cache:
            self._bp_cache[T_pad] = self._bp_tables(T_pad)
        return self._bp_cache[T_pad]

    @staticmethod
    def _snapshot_states(node):
        if isinstance(node, list):
            return [GTCausalDecoder._snapshot_states(x) for x in node]
        return node.snapshot()

    @staticmethod
    def _restore_states(node, snap) -> None:
        if isinstance(node, list):
            for a, b in zip(node, snap):
                GTCausalDecoder._restore_states(a, b)
        else:
            node.restore(snap)

    def snapshot(self) -> DecodeSnapshot:
        """Capture the current session state for later :meth:`restore` (zero replay)."""
        if self._states is None:
            raise RuntimeError("no active decoder session (call reset_session or step first)")
        return DecodeSnapshot(self._t, self._snapshot_states(self._states))

    def restore(self, snap: DecodeSnapshot) -> None:
        """Restore a snapshot in place (O(number of state references), no forward pass)."""
        if self._states is None:
            self._states = self._allocate_states()
        self._restore_states(self._states, snap.states)
        self._t = snap.t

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
            if am.rule == "delta":
                q, k, v, w, a = am._project_delta(uu)
                if not am.use_count:
                    c = None
                elif am.count_mode == "unit":
                    c = torch.ones(uu.shape[0], 1, device=uu.device, dtype=uu.dtype)
                else:
                    c = F.softplus(am.c_proj(uu) + am.count_bias)
                if am.chunk_size > 0:
                    B = u.shape[0]
                    if st.assoc_state is None:
                        st.assoc_state = am.init_state(B, u.device, u.dtype)
                    cc = None
                    if am.use_count:
                        if am.count_mode == "unit":
                            cc = torch.full((B, 1), float(st.assoc_count),
                                            device=u.device, dtype=u.dtype)
                        else:
                            cc = (st.assoc_count_value if st.assoc_count_value is not None
                                  else torch.zeros_like(c))
                            st.assoc_count_value = cc + c
                    tree_out = tree_out + am.readout_state(q, st.assoc_state, cc)
                    st.assoc_state = am.push_state_delta(st.assoc_state, k, v, w, a)
                else:
                    tree_out = tree_out + am.query(q, st.assoc_stack)
                    P_leaf, Q_leaf = am.delta_leaf(k, v, w, a)
                    am.push_delta(st.assoc_stack, P_leaf, Q_leaf, c)
                st.assoc_count += 1
            else:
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
                            cc = (st.assoc_count_value if st.assoc_count_value is not None
                                  else torch.zeros_like(c))
                            st.assoc_count_value = cc + c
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

    def _step_token(self, token_ids: torch.Tensor, return_all: bool = False):
        model = self.model
        cfg = self.config
        x = model.emb(token_ids)
        n_loops = getattr(cfg, "n_loops", 1)
        bp_tables = self._bp_tables_for_step()
        t = self._t
        per_li = []
        if n_loops == 1:
            for li, layer in enumerate(model.layers):
                x = self._step_layer(layer, self._states[li], x, bp_tables, t)
            logits = model.lm_head(model.norm(x))
            if return_all:
                per_li.append(logits)
        else:
            for lp in range(n_loops):
                for li, layer in enumerate(model.layers):
                    x = self._step_layer(layer, self._states[lp][li], x, bp_tables, t)
                if return_all:
                    h = model.norm(x)
                    head = model.li_heads[lp] if getattr(model, "li_heads", None) is not None else model.lm_head
                    per_li.append(head(h))
            logits = model.lm_head(model.norm(x))
        self._t = t + 1
        return (logits, per_li) if return_all else logits

    def step(self, token_ids: torch.Tensor, return_all: bool = False):
        """Advance the persistent session by one token; returns logits ``[B, V]``.

        ``token_ids`` is ``[B]`` or ``[B, 1]``. With ``return_all=True`` returns
        ``(final_logits, per_loop_logits)`` where the list is one entry per loop
        index (using per-LI heads when configured).
        """
        self._ensure_session()
        if token_ids.dim() == 2:
            if token_ids.shape[1] != 1:
                raise ValueError("step expects one token per batch row")
            token_ids = token_ids[:, 0]
        return self._step_token(token_ids, return_all=return_all)

    @torch.no_grad()
    def decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.reset_session()
        T = input_ids.shape[1]
        logits = [self.step(input_ids[:, t]) for t in range(T)]
        return torch.stack(logits, dim=1)


def decode_logits(model: GTCausalLM, input_ids: torch.Tensor) -> torch.Tensor:
    """Run the reference decoder over a full sequence and return logits ``[B, T, V]``."""
    return GTCausalDecoder(model).decode(input_ids)


@torch.no_grad()
def decode_loop_logits(model: GTCausalLM, input_ids: torch.Tensor):
    """Per-loop-index logits ``[B, T, V]`` (one per loop) via the step decoder."""
    dec = GTCausalDecoder(model).reset_session()
    T = input_ids.shape[1]
    per_step = []
    for t in range(T):
        _, per_li = dec.step(input_ids[:, t], return_all=True)
        per_step.append(per_li)
    n_loops = len(per_step[0])
    return [torch.stack([per_step[t][li] for t in range(T)], dim=1) for li in range(n_loops)]
