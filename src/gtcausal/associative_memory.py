"""Matrix-valued Fenwick associative memory with normalizer and associative count register.

Product monoid state:
    M = sum k_t outer v_t   (associative recall)
    z = sum k_t             (normalizer / key mass)
    c = sum c_t             (exactly associative; never normalized inside; in unit mode
                            c_t=1 for real tokens, c_t=0 for padding, so c=exact token count;
                            in learned_softplus mode c accumulates nonnegative learned mass)

Fenwick blocks compose by componentwise addition, so the state update is associative.
Boundedness is applied only at readout:
    recall = q^T M / (q^T z + eps)
    count_feature = phi(c)   (identity / log1p / c/(1+c))
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tree import RMSNorm, next_power_of_two

# stack entry: (level, M, z, c), where z/c may be None
AssocBlock = Tuple[int, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]


def _fenwick_prefix(leaves: torch.Tensor, L: int) -> torch.Tensor:
    """Sum the Fenwick blocks of [0,t) for every t. leaves: [B,T,...]."""
    if L == 0:
        return torch.zeros_like(leaves)
    B, T = leaves.shape[:2]
    trailing = leaves.shape[2:]
    levels = [leaves]
    for _ in range(1, L + 1):
        levels.append(levels[-1][:, 0::2] + levels[-1][:, 1::2])
    out = torch.zeros_like(leaves)
    t = torch.arange(T, device=leaves.device)
    lv = torch.arange(L, device=leaves.device)
    idx = (t[:, None] >> (lv[None, :] + 1)) * 2
    mask = ((t[:, None] >> lv[None, :]) & 1).bool()
    view_shape = (1, T) + (1,) * len(trailing)
    for l in range(L):
        gathered = levels[l][:, idx[:, l]]
        out = out + gathered * mask[:, l].view(view_shape)
    return out


def _prefix_sum(leaves: torch.Tensor, mode: str) -> torch.Tensor:
    T = leaves.shape[1]
    if mode == "global":
        return leaves.cumsum(dim=1) - leaves
    L = T.bit_length() - 1
    return _fenwick_prefix(leaves, L)


def _count_feature(c: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "identity":
        return c
    if kind == "log1p":
        return torch.log1p(c)
    if kind == "saturating":
        return c / (1.0 + c)
    raise ValueError(kind)


def _key_feature(k: torch.Tensor, kind: str) -> torch.Tensor:
    """Nonnegative key feature used by the normalized linear-attention readout."""
    if kind == "raw":
        return k
    if kind == "relu":
        return F.relu(k)
    if kind == "softplus":
        return F.softplus(k)
    raise ValueError(kind)


class AssociativeMemory(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int,
        mode: str = "fenwick",
        normalize: bool = False,
        hybrid: bool = False,
        key_feature: str = "raw",
        use_count: bool = False,
        count_mode: str = "learned_softplus",
        count_readout: str = "log1p",
        eps: float = 1e-6,
        count_init_bias: float = 0.0,
        readout_scale: bool = False,
        qk_norm: bool = False,
        value_norm: bool = False,
        input_norm: bool = False,
        heads: int = 1,
    ):
        super().__init__()
        if mode not in ("fenwick", "global"):
            raise ValueError(mode)
        if heads < 1 or d_state % heads != 0:
            raise ValueError(f"heads={heads} must divide d_state={d_state}")
        if count_readout not in ("identity", "log1p", "saturating"):
            raise ValueError(count_readout)
        if key_feature not in ("raw", "relu", "softplus"):
            raise ValueError(key_feature)
        if count_mode not in ("learned_softplus", "unit"):
            raise ValueError(count_mode)
        self.d_model = d_model
        self.d_state = d_state
        self.n_heads = heads
        self.head_dim = d_state // heads
        self.mode = mode
        self.normalize = normalize
        self.hybrid = hybrid
        self.key_feature = key_feature
        self.use_count = use_count
        self.count_mode = count_mode
        self.count_readout = count_readout
        self.eps = eps
        self.readout_scale = readout_scale
        self.qk_norm = qk_norm
        self.value_norm = value_norm
        self.input_norm = input_norm
        self.input_norm_layer = RMSNorm(d_model) if input_norm else None
        # Heads split the d_state dim into independent blocks of head_dim. Per-head QK/value
        # normalization matches the single-head unit-RMS semantics when heads > 1.
        norm_dim = self.head_dim if heads > 1 else d_state
        self.q_norm = RMSNorm(norm_dim) if qk_norm else None
        self.k_norm = RMSNorm(norm_dim) if qk_norm else None
        self.v_norm = RMSNorm(norm_dim) if value_norm else None
        self.k_proj = nn.Linear(d_model, d_state, bias=False)
        self.v_proj = nn.Linear(d_model, d_state, bias=False)
        self.q_proj = nn.Linear(d_model, d_state, bias=False)
        self.c_proj = (
            nn.Linear(d_model, 1, bias=False)
            if use_count and count_mode == "learned_softplus"
            else None
        )
        self.count_bias = (
            nn.Parameter(torch.tensor(float(count_init_bias)))
            if self.c_proj is not None
            else None
        )
        self.collect_z = normalize or hybrid
        # normalize-only emits normalized recall; hybrid emits raw + normalized.
        self.output_width = self.d_state
        if hybrid:
            self.output_width += self.d_state
        self.o_proj = nn.Linear(self.output_width + (1 if use_count else 0), d_model, bias=False)

    def _project(self, u: torch.Tensor):
        """Project ``u`` to ``(q, k, key, v)`` with optional QK/value normalization.

        ``input_norm`` is applied by the caller (so the count projection can share
        the same normalized input); this method applies only the post-projection
        ``qk_norm``/``value_norm``.
        """
        k = self.k_proj(u)
        v = self.v_proj(u)
        q = self.q_proj(u)
        if self.n_heads > 1:
            # split the total state width into independent heads (last dims: H, head_dim)
            shape = u.shape[:-1] + (self.n_heads, self.head_dim)
            k = k.reshape(shape)
            v = v.reshape(shape)
            q = q.reshape(shape)
        if self.qk_norm:
            k = self.k_norm(k)
            q = self.q_norm(q)
        if self.value_norm:
            v = self.v_norm(v)
        key = _key_feature(k, self.key_feature)
        return q, k, key, v

    def _readout(self, q: torch.Tensor, M: torch.Tensor,
                 z: Optional[torch.Tensor], c: Optional[torch.Tensor]) -> torch.Tensor:
        if self.n_heads == 1:
            # single head: q [B,T,ds] or [B,ds]; M [B,T,ds,ds] or [B,ds,ds]
            if q.dim() == 3:
                B, T, ds = q.shape
                raw = torch.bmm(q.reshape(B * T, 1, ds), M.reshape(B * T, ds, ds)).reshape(B, T, ds)
                denom_shape = (B, T, 1)
            else:
                raw = torch.bmm(q.unsqueeze(1), M).squeeze(1)
                denom_shape = (q.shape[0], 1)
            if self.readout_scale:
                raw = raw / math.sqrt(q.shape[-1])
            features = []
            # normalize-only mode emits just normalized recall; hybrid adds it to raw.
            if not self.normalize or self.hybrid:
                features.append(raw)
            if self.normalize or self.hybrid:
                assert z is not None
                denom = (q * z).sum(dim=-1, keepdim=True).reshape(denom_shape).clamp(min=self.eps)
                features.append(raw / denom)
            if self.use_count:
                assert c is not None
                features.append(_count_feature(c, self.count_readout))
            return self.o_proj(torch.cat(features, dim=-1))

        # multi-head: q [B,T,H,s] (parallel) or [B,H,s] (decode); M [...,H,s,s]
        H, s = self.n_heads, self.head_dim
        ds = H * s
        parallel = q.dim() == 4
        if parallel:
            B, T = q.shape[:2]
            N = B * T
        else:
            B = q.shape[0]
            T = None
            N = B
        qf = q.reshape(N, H, s)
        Mf = M.reshape(N, H, s, s)
        raw = torch.bmm(qf.reshape(N * H, 1, s), Mf.reshape(N * H, s, s)).reshape(N, H, s)
        if self.readout_scale:
            raw = raw / math.sqrt(s)
        features = []
        if not self.normalize or self.hybrid:
            features.append(raw.reshape(N, ds))
        if self.normalize or self.hybrid:
            assert z is not None
            zf = z.reshape(N, H, s)
            denom = (qf * zf).sum(dim=-1, keepdim=True).clamp(min=self.eps)
            features.append((raw / denom).reshape(N, ds))
        if self.use_count:
            assert c is not None
            features.append(_count_feature(c.reshape(N, -1), self.count_readout))
        out = self.o_proj(torch.cat(features, dim=-1))
        return out.reshape(B, T, self.d_model) if parallel else out

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Parallel prefix readout. u: [B,T,D]; returns [B,T,D]."""
        B, T, _ = u.shape
        Tp = next_power_of_two(T)
        if self.input_norm:
            u = self.input_norm_layer(u)
        q, k, key, v = self._project(u)
        if Tp != T:
            # pad after projection/feature map so padding contributes exactly zero
            pad = (0, 0) * (key.dim() - 2) + (0, Tp - T) + (0, 0)
            key = F.pad(key, pad)
            v = F.pad(v, pad)
            q = F.pad(q, pad)
        leaves_M = key.unsqueeze(-1) * v.unsqueeze(-2)
        M = _prefix_sum(leaves_M, self.mode)
        z = _prefix_sum(key, self.mode) if self.collect_z else None
        if not self.use_count:
            c = None
        elif self.count_mode == "unit":
            # c_t=1 for real tokens, c_t=0 for padding; no learned count projection.
            unit = torch.ones((B, T, 1), device=u.device, dtype=u.dtype)
            if Tp != T:
                unit = F.pad(unit, (0, 0, 0, Tp - T))
            c = _prefix_sum(unit, self.mode)
        else:
            count_leaves = F.softplus(self.c_proj(u) + self.count_bias)
            if Tp != T:
                count_leaves = F.pad(count_leaves, (0, 0, 0, Tp - T))
            c = _prefix_sum(count_leaves, self.mode)
        return self._readout(q, M, z, c)[:, :T]

    def query(self, q: torch.Tensor, stack: List[AssocBlock]) -> torch.Tensor:
        """Decode readout over the current Fenwick stack. q: [B,ds]."""
        if not stack:
            return torch.zeros(q.shape[0], self.d_model, device=q.device, dtype=q.dtype)
        M, z, c = stack[0][1], stack[0][2], stack[0][3]
        for _, block_M, block_z, block_c in stack[1:]:
            M = M + block_M
            if self.collect_z:
                z = z + block_z
            if self.use_count:
                c = c + block_c
        return self._readout(q, M, z, c)

    def push(self, stack: List[AssocBlock], leaf_matrix: torch.Tensor,
             z: Optional[torch.Tensor] = None, c: Optional[torch.Tensor] = None) -> None:
        """Append one token and perform binary-counter carries by componentwise addition."""
        stack.append((0, leaf_matrix, z, c))
        while len(stack) >= 2 and stack[-1][0] == stack[-2][0]:
            lvl, M_r, z_r, c_r = stack.pop()
            _lvl, M_l, z_l, c_l = stack.pop()
            stack.append((
                lvl + 1,
                M_l + M_r,
                (z_l + z_r) if self.collect_z else None,
                (c_l + c_r) if self.use_count else None,
            ))
