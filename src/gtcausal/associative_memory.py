"""Matrix-valued associative memory with Fenwick partitioning (reviewer idea #6).

Each token contributes an outer product k_t (x) v_t. Block states compose by addition
(associative), so a Fenwick partition gives O(log N) decode state and exact associative
readout: o_t = q_t^T (sum_{i<t} k_i (x) v_i). This is the matrix-state counterpart of
linear attention / Log-Linear Attention, integrated with the tree's prefix structure.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from .tree import next_power_of_two


class AssociativeMemory(nn.Module):
    def __init__(self, d_model: int, d_state: int, mode: str = "fenwick"):
        super().__init__()
        if mode not in ("fenwick", "global"):
            raise ValueError(mode)
        self.d_model = d_model
        self.d_state = d_state
        self.mode = mode
        self.k_proj = nn.Linear(d_model, d_state, bias=False)
        self.v_proj = nn.Linear(d_model, d_state, bias=False)
        self.q_proj = nn.Linear(d_model, d_state, bias=False)
        self.o_proj = nn.Linear(d_state, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Parallel prefix readout. u: [B,T,D]; returns [B,T,D]."""
        B, T, _ = u.shape
        Tp = next_power_of_two(T)
        if Tp != T:
            u = torch.nn.functional.pad(u, (0, 0, 0, Tp - T))
        k = self.k_proj(u)
        v = self.v_proj(u)
        q = self.q_proj(u)
        leaves = k.unsqueeze(-1) * v.unsqueeze(-2)  # [B,Tp,ds,ds]

        if self.mode == "global":
            prefix = leaves.cumsum(dim=1) - leaves  # strictly before each token
        else:
            L = Tp.bit_length() - 1
            levels = [leaves]
            for _ in range(1, L + 1):
                levels.append(levels[-1][:, 0::2] + levels[-1][:, 1::2])
            prefix = torch.zeros_like(leaves)
            t = torch.arange(Tp, device=u.device)
            lv = torch.arange(L, device=u.device)
            idx = (t[:, None] >> (lv[None, :] + 1)) * 2
            mask = ((t[:, None] >> lv[None, :]) & 1).bool()
            for l in range(L):
                gathered = levels[l][:, idx[:, l]]  # [B,Tp,ds,ds]
                prefix = prefix + gathered * mask[:, l].view(1, Tp, 1, 1)

        out = torch.bmm(
            q.reshape(B * Tp, 1, self.d_state),
            prefix.reshape(B * Tp, self.d_state, self.d_state),
        ).reshape(B, Tp, self.d_state)  # q^T M
        return self.o_proj(out[:, :T])

    def query(self, q: torch.Tensor, stack: List[Tuple[int, torch.Tensor]]) -> torch.Tensor:
        """Decode readout over the current Fenwick stack. q: [B,ds]."""
        if not stack:
            return torch.zeros(q.shape[0], self.d_model, device=q.device, dtype=q.dtype)
        M = stack[0][1]
        for _, block in stack[1:]:
            M = M + block
        out = torch.bmm(q.unsqueeze(1), M).squeeze(1)
        return self.o_proj(out)

    def push(self, stack: List[Tuple[int, torch.Tensor]], leaf_matrix: torch.Tensor) -> None:
        """Append one token and perform binary-counter carries by matrix addition."""
        stack.append((0, leaf_matrix))
        while len(stack) >= 2 and stack[-1][0] == stack[-2][0]:
            lvl, right = stack.pop()
            _lvl, left = stack.pop()
            stack.append((lvl + 1, left + right))
