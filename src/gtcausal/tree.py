"""Tree message-passing primitives for the causal GTFormer LM (SODA).

Clean-room from the spec (§4.1–§4.2). All merge/expander/leaf weights are shared
across tree levels inside a layer (``share_across_levels``); each *layer* has its
own set of weights.
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backpointer import fenwick_blocks, get_backpointer


def next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def interleave(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Interleave two ``[B, N, ...]`` tensors along the sequence dim (a even, b odd)."""
    return torch.stack([a, b], dim=2).reshape(a.shape[0], 2 * a.shape[1], *a.shape[2:])


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight.to(norm.dtype)).to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, ratio: float = 4.0):
        super().__init__()
        hidden = int(ratio * d)
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


def _mlp(d_in: int, d_hidden: int, d_out: int, bias: bool = True) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden, bias=bias), nn.GELU(), nn.Linear(d_hidden, d_out, bias=bias))


# --------------------------------------------------------------------------
# Merge (contraction) variants
# --------------------------------------------------------------------------
class MergeA(nn.Module):
    """Form A: ``alpha = sigmoid(Wg[a||b] + bg)``; parent = ``alpha*a + (1-alpha)*b``."""

    def __init__(self, d: int, merge_mlp: bool = False, mlp_ratio: int = 4):
        super().__init__()
        self.w_g = nn.Linear(2 * d, d)
        self.merge_mlp = merge_mlp
        if merge_mlp:
            self.norm = RMSNorm(d)
            self.mlp = SwiGLU(d, ratio=mlp_ratio)

    def forward(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.w_g(torch.cat([a, b], dim=-1)))
        parent = alpha * a + (1.0 - alpha) * b
        if self.merge_mlp:
            parent = parent + self.mlp(self.norm(parent))
        return parent


class MergeB(nn.Module):
    """Form B ("salience"): ``g = sigmoid((sR(b)-sL(a))/sqrt(d) + tanh(Wc[a||b]) + b_override)``.

    parent = ``g*b + (1-g)*a``, ``b_override`` init +0.2 (recency prior).
    """

    def __init__(self, d: int, b_override_init: float = 0.2, merge_mlp: bool = False, mlp_ratio: int = 4):
        super().__init__()
        self.s_L = nn.Linear(d, 1, bias=False)
        self.s_R = nn.Linear(d, 1, bias=False)
        self.w_c = nn.Linear(2 * d, d)
        self.b_override = nn.Parameter(torch.full((d,), b_override_init))
        self.inv_sqrt_d = 1.0 / math.sqrt(d)
        self.merge_mlp = merge_mlp
        if merge_mlp:
            self.norm = RMSNorm(d)
            self.mlp = SwiGLU(d, ratio=mlp_ratio)

    def forward(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        salience = (self.s_R(b) - self.s_L(a)) * self.inv_sqrt_d  # [..., 1]
        cross = torch.tanh(self.w_c(torch.cat([a, b], dim=-1)))     # [..., d]
        g = torch.sigmoid(salience + cross + self.b_override)
        parent = g * b + (1.0 - g) * a
        if self.merge_mlp:
            parent = parent + self.mlp(self.norm(parent))
        return parent


class MergeConcatMLP(nn.Module):
    """Non-convex "Unbounded" merge: parent = MLP(cat[a, b])."""

    def __init__(self, d: int, mlp_ratio: int = 4):
        super().__init__()
        self.mlp = _mlp(2 * d, int(mlp_ratio * d), d)

    def forward(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([a, b], dim=-1))


class MergeSum(nn.Module):
    """Unnormalized additive merge (Deep Sets sum-pooling): parent = a + g*b, g in (0,1)."""

    def __init__(self, d: int):
        super().__init__()
        self.gate = nn.Linear(2 * d, d)

    def forward(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat([a, b], dim=-1)))
        return a + g * b


class MergeSumScaled(nn.Module):
    """Additive merge with fixed per-level 1/sqrt(2) scaling (bounds average norm growth)."""

    def __init__(self, d: int):
        super().__init__()
        self.gate = nn.Linear(2 * d, d)

    def forward(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat([a, b], dim=-1)))
        return (a + g * b) / math.sqrt(2.0)


class MergeSumRMSNorm(nn.Module):
    """Additive merge followed by RMSNorm: retains sum direction, bounds magnitude."""

    def __init__(self, d: int):
        super().__init__()
        self.gate = nn.Linear(2 * d, d)
        self.norm = RMSNorm(d)

    def forward(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat([a, b], dim=-1)))
        return self.norm(a + g * b)


class MergePNA(nn.Module):
    """Principal-Neighbourhood-Aggregation-style channel mix.

    Channels are split into three independent groups: a convex mean (routing), an
    additive sum (counting), and a channel-wise max (selective/sparse). Each branch
    has its own learned gate; max is parameter-free. This lets one node carry all
    three aggregation types instead of forcing one globally.
    """

    def __init__(self, d: int, frac_convex: float = 1 / 3, frac_sum: float = 1 / 3, rmsnorm_after: bool = False, norm_mode: str = None):
        super().__init__()
        self.n_convex = int(d * frac_convex)
        self.n_sum = int(d * frac_sum)
        self.n_max = d - self.n_convex - self.n_sum
        self.w_convex = nn.Linear(2 * d, d)
        self.w_sum = nn.Linear(2 * d, d)
        if norm_mode is None:
            norm_mode = "all" if rmsnorm_after else "none"
        self.norm_mode = norm_mode
        self.norm = RMSNorm(d) if norm_mode == "all" else None
        self.norm_sum = RMSNorm(self.n_sum) if norm_mode == "sum" else None

    def forward(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([a, b], dim=-1)
        alpha = torch.sigmoid(self.w_convex(cat))
        convex = alpha * a + (1.0 - alpha) * b
        g = torch.sigmoid(self.w_sum(cat))
        additive = a + g * b
        maximum = torch.maximum(a, b)
        c = self.n_convex
        s = c + self.n_sum
        add_slice = additive[..., c:s]
        if self.norm_sum is not None:
            add_slice = self.norm_sum(add_slice)
        out = torch.cat([convex[..., :c], add_slice, maximum[..., s:]], dim=-1)
        return self.norm(out) if self.norm is not None else out


class MergeTanhResidual(nn.Module):
    """LimeTree Eq. 24: h_out = RMSNorm(h_merged + tanh(beta)*MLP(h_merged)), beta init 0.15."""

    def __init__(self, d: int, beta_init: float = 0.15):
        super().__init__()
        self.convex = MergeA(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.beta = nn.Parameter(torch.tensor(beta_init))
        self.norm = RMSNorm(d)

    def forward(self, level: int, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        h = self.convex(level, a, b)
        return self.norm(h + torch.tanh(self.beta) * self.mlp(h))


def make_merge(config) -> nn.Module:
    d = config.d_model
    if config.gate_form == "A":
        return MergeA(d, merge_mlp=config.merge_mlp, mlp_ratio=config.merge_mlp_ratio)
    if config.gate_form == "B":
        return MergeB(
            d,
            b_override_init=config.b_override_init,
            merge_mlp=config.merge_mlp,
            mlp_ratio=config.merge_mlp_ratio,
        )
    if config.gate_form == "concat_mlp":
        return MergeConcatMLP(d, mlp_ratio=config.merge_mlp_ratio)
    if config.gate_form == "sum":
        return MergeSum(d)
    if config.gate_form == "sum_scaled":
        return MergeSumScaled(d)
    if config.gate_form == "sum_rmsnorm":
        return MergeSumRMSNorm(d)
    if config.gate_form == "pna":
        return MergePNA(d)
    if config.gate_form == "pna_rms":
        return MergePNA(d, rmsnorm_after=True)
    if config.gate_form == "pna_sum_rms":
        return MergePNA(d, frac_convex=1 / 6, frac_sum=2 / 3, rmsnorm_after=True)
    if config.gate_form == "pna_sumnorm":
        return MergePNA(d, norm_mode="sum")
    if config.gate_form == "pna_sum":
        return MergePNA(d, frac_convex=1 / 6, frac_sum=2 / 3)
    if config.gate_form == "tanh":
        return MergeTanhResidual(d)
    raise ValueError(f"unknown gate_form: {config.gate_form}")


# --------------------------------------------------------------------------
# Expander (causal back-pointer shortcut)
# --------------------------------------------------------------------------
class Expander(nn.Module):
    """``h_j = h_j + sigmoid(W_exp[h_j||h_pi(j)] + b_exp) * V_exp h_pi(j)``, ``b_exp=-4``."""

    def __init__(self, d: int, b_exp_init: float = -4.0):
        super().__init__()
        self.w_exp = nn.Linear(2 * d, d)
        self.v_exp = nn.Linear(d, d, bias=False)
        self.b_exp = nn.Parameter(torch.full((d,), b_exp_init))

    def forward(self, h: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.w_exp(torch.cat([h, src], dim=-1)) + self.b_exp)
        return h + gate * self.v_exp(src)


# --------------------------------------------------------------------------
# Leaf shift
# --------------------------------------------------------------------------
class LeafShift(nn.Module):
    """``u_i = W2 GELU(W1 LN(cat[e(x_{i-1}), e(x_i)]))`` (LEFT neighbour; zero at i=0).

    With ``n_channels > 1`` the leaf outputs ``K`` channel vectors per token
    (shape ``[B, T, K, D]``; ``[B, K, D]`` for a single decode step) instead of one
    ``[B, T, D]`` vector, used as the K channels stored in each tree node.
    """

    def __init__(self, d: int, hidden: int, use_shift: bool = True, eps: float = 1e-5,
                 n_channels: int = 1):
        super().__init__()
        self.d = d
        self.n_channels = n_channels
        self.use_shift = use_shift
        d_in = 2 * d if use_shift else d
        self.norm = RMSNorm(d_in, eps=eps)
        self.w1 = nn.Linear(d_in, hidden)
        self.w2 = nn.Linear(hidden, d * n_channels)

    def _split_out(self, y: torch.Tensor) -> torch.Tensor:
        if self.n_channels == 1:
            return y
        return y.reshape(*y.shape[:-1], self.n_channels, self.d)

    def forward_normalized(self, prev_norm: Optional[torch.Tensor], cur_norm: torch.Tensor) -> torch.Tensor:
        """Leaf transform from already normalized current/previous layer inputs.

        Used by the incremental decoder, which stores the previous normalized input.
        """
        if self.use_shift:
            h = torch.cat([prev_norm, cur_norm], dim=-1)
        else:
            h = cur_norm
        return self._split_out(self.w2(F.gelu(self.w1(self.norm(h)))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_shift:
            x_prev = F.pad(x[:, :-1], (0, 0, 1, 0))
            return self.forward_normalized(x_prev, x)
        return self.forward_normalized(None, x)


# --------------------------------------------------------------------------
# Per-token output (causal analog of paper Eqs. 12-13, no global softmax)
# --------------------------------------------------------------------------
class TokenOutput(nn.Module):
    """``z = u * (Wtd P)``; ``gamma = sigmoid(MLPgate(cat[u, WtdP, z]))``; ``out = u + gamma * MLPupd(...)``.

    ``context_dim`` may exceed ``d`` when the prefix context is widened (e.g. block_readout
    concatenates the additive fold with a block-attended summary).
    """

    def __init__(self, d: int, hidden: int, context_dim: Optional[int] = None):
        super().__init__()
        self.context_dim = context_dim or d
        self.w_td = nn.Linear(self.context_dim, d, bias=False)
        self.mlp_gate = _mlp(3 * d, hidden, d)
        self.mlp_upd = _mlp(3 * d, hidden, d)

    def forward(self, u: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        wtdP = self.w_td(P)
        z = u * wtdP
        cat = torch.cat([u, wtdP, z], dim=-1)
        gamma = torch.sigmoid(self.mlp_gate(cat))
        upd = self.mlp_upd(cat)
        return u + gamma * upd


# --------------------------------------------------------------------------
# Tree folding (shared across levels within a layer)
# --------------------------------------------------------------------------
def bottom_up(
    u: torch.Tensor,
    merge: nn.Module,
    expander: Optional[nn.Module],
    seed: int,
    expander_mode: str,
    L: int,
) -> List[torch.Tensor]:
    """Returns ``S[0..L]`` where ``S[l]`` spans ``[B, T>>l, D]`` (T = 2**L)."""
    S: List[torch.Tensor] = [u]
    for l in range(1, L + 1):
        h = S[l - 1]
        if expander is not None:
            n = h.shape[1]
            bp = get_backpointer(l - 1, n, seed, expander_mode).to(h.device)
            valid = bp >= 0
            src = h[:, bp.clamp(min=0)]
            expanded = expander(h, src)
            h = torch.where(valid[None, :, None], expanded, h)
        parent = merge(l, h[:, 0::2], h[:, 1::2])
        S.append(parent)
    return S


def top_down_prefix(S: List[torch.Tensor], merge: nn.Module, L: int) -> torch.Tensor:
    """Prefix context of everything strictly BEFORE each leaf, ``[B, T, ...]``.

    Preserves any trailing channel dims: for K-channel nodes ``S[l]`` is
    ``[B, T>>l, K, D]`` and the result is ``[B, T, K, D]``.
    """
    B = S[0].shape[0]
    trailing = tuple(S[0].shape[2:])
    P = torch.zeros((B, 1) + trailing, device=S[0].device, dtype=S[0].dtype)  # empty prefix
    for l in range(L, 0, -1):
        right = merge(l, P, S[l - 1][:, 0::2])
        P = interleave(P, right)
    return P


def fenwick_prefix(
    u: torch.Tensor,
    S: List[torch.Tensor],
    merge: nn.Module,
    t: int,
) -> torch.Tensor:
    """Reference fold of the prefix for leaf ``t`` from the Fenwick blocks (decode path).

    Left fold over ``fenwick_blocks(t)``, oldest first, matching :func:`top_down_prefix`.
    """
    D = u.shape[-1]
    P = torch.zeros(u.shape[0], D, device=u.device, dtype=u.dtype)
    for k, j in fenwick_blocks(t):
        P = merge(k + 1, P, S[k][:, j])
    return P
