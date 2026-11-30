"""Matrix-valued Fenwick associative memory with normalizer and exact count register.

Product monoid state:
    M = sum k_t outer v_t   (associative recall)
    z = sum k_t             (normalizer / key mass)
    c = sum c_t             (exact additive count; gamma=1, never normalized inside)

Fenwick blocks compose by componentwise addition, so the state update is associative.
Boundedness is applied only at readout:
    recall = q^T M / (q^T z + eps)
    count_feature = phi(c)   (identity / log1p / c/(1+c))
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tree import next_power_of_two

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


class AssociativeMemory(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int,
        mode: str = "fenwick",
        normalize: bool = False,
        use_count: bool = False,
        count_readout: str = "log1p",
        eps: float = 1e-6,
    ):
        super().__init__()
        if mode not in ("fenwick", "global"):
            raise ValueError(mode)
        if count_readout not in ("identity", "log1p", "saturating"):
            raise ValueError(count_readout)
        self.d_model = d_model
        self.d_state = d_state
        self.mode = mode
        self.normalize = normalize
        self.use_count = use_count
        self.count_readout = count_readout
        self.eps = eps
        self.k_proj = nn.Linear(d_model, d_state, bias=False)
        self.v_proj = nn.Linear(d_model, d_state, bias=False)
        self.q_proj = nn.Linear(d_model, d_state, bias=False)
        self.c_proj = nn.Linear(d_model, 1, bias=False) if use_count else None
        self.o_proj = nn.Linear(d_state + (1 if use_count else 0), d_model, bias=False)

    def _readout(self, q: torch.Tensor, M: torch.Tensor,
                 z: Optional[torch.Tensor], c: Optional[torch.Tensor]) -> torch.Tensor:
        # q: [B,T,ds] or [B,ds]; M: [B,T,ds,ds] or [B,ds,ds]
        if q.dim() == 3:
            B, T, ds = q.shape
            recall = torch.bmm(q.reshape(B * T, 1, ds), M.reshape(B * T, ds, ds)).reshape(B, T, ds)
            if self.normalize:
                denom = (q * z).sum(dim=-1, keepdim=True).clamp(min=self.eps)
                recall = recall / denom
            features = [recall]
            if self.use_count:
                features.append(_count_feature(c, self.count_readout))
            return self.o_proj(torch.cat(features, dim=-1))

        recall = torch.bmm(q.unsqueeze(1), M).squeeze(1)
        if self.normalize:
            denom = (q * z).sum(dim=-1, keepdim=True).clamp(min=self.eps)
            recall = recall / denom
        features = [recall]
        if self.use_count:
            features.append(_count_feature(c, self.count_readout))
        return self.o_proj(torch.cat(features, dim=-1))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Parallel prefix readout. u: [B,T,D]; returns [B,T,D]."""
        B, T, _ = u.shape
        Tp = next_power_of_two(T)
        if Tp != T:
            u = F.pad(u, (0, 0, 0, Tp - T))
        k = self.k_proj(u)
        v = self.v_proj(u)
        q = self.q_proj(u)
        leaves_M = k.unsqueeze(-1) * v.unsqueeze(-2)
        M = _prefix_sum(leaves_M, self.mode)
        z = _prefix_sum(k, self.mode) if self.normalize else None
        c = _prefix_sum(F.softplus(self.c_proj(u)), self.mode) if self.use_count else None
        return self._readout(q, M, z, c)[:, :T]

    def query(self, q: torch.Tensor, stack: List[AssocBlock]) -> torch.Tensor:
        """Decode readout over the current Fenwick stack. q: [B,ds]."""
        if not stack:
            return torch.zeros(q.shape[0], self.d_model, device=q.device, dtype=q.dtype)
        M, z, c = stack[0][1], stack[0][2], stack[0][3]
        for _, block_M, block_z, block_c in stack[1:]:
            M = M + block_M
            if self.normalize:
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
                (z_l + z_r) if self.normalize else None,
                (c_l + c_r) if self.use_count else None,
            ))
