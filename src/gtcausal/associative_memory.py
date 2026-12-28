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

Alternative ``rule="delta"`` (RWKV-7 style, A_t != I): each token is a right-affine
block mapping state ``T [key, value]`` by
    T <- P_t T + Q_t,   P_t = diag(w_t) - k_t (a_t * k_t)^T,   Q_t = k_t v_t^T
It is evaluated with the vectorized chunkwise solver (``chunk_size > 0`` required);
the additive ``c`` register is kept exact and never decayed.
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

# Vectorized delta scan safety bounds.
_DELTA_MAX_LOG_RANGE = 60.0       # fp32 fallback (MPS): exp(60) ~ 1e26 safe in fp32
_DELTA_MAX_INTERNAL_CHUNK = 256
_DELTA_DOUBLE_MAX_LOG_RANGE = 500.0   # fp64 factors: masked product exp(500) ~ 1e217 safe
_DELTA_DOUBLE_MAX_CHUNK = 64          # fixed internal chunk for the sync-free path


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
        decay: bool = False,
        decay_half_life_min: float = 64.0,
        decay_half_life_max: float = 4096.0,
        chunk_size: int = 0,
        rule: str = "additive",
        delta_a_bias_init: float = -1.0,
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
        if rule not in ("additive", "delta"):
            raise ValueError(f"unknown rule: {rule}")
        if decay and chunk_size <= 0:
            raise ValueError("decay needs the chunkwise form (chunk_size > 0)")
        if rule == "delta" and chunk_size <= 0:
            raise ValueError("delta rule requires the chunkwise form (chunk_size > 0)")
        if rule == "delta" and decay:
            raise ValueError("delta rule has its own learned w_t; do not set decay")
        self.rule = rule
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
        self.chunk_size = chunk_size
        self.decay = decay
        self.input_norm_layer = RMSNorm(d_model) if input_norm else None
        # Heads split the d_state dim into independent blocks of head_dim. Per-head QK/value
        # normalization matches the single-head unit-RMS semantics when heads > 1.
        norm_dim = self.head_dim if heads > 1 else d_state
        self.q_norm = RMSNorm(norm_dim) if qk_norm else None
        self.k_norm = RMSNorm(norm_dim) if qk_norm else None
        self.v_norm = RMSNorm(norm_dim) if value_norm else None
        if decay:
            # Per-head fixed recency decay lam_h = exp(-softplus(a_h)) on (M, z):
            #   S_t = lam * S_{t-1} + key_t v_t^T     (still an associative scan over segments)
            # c is NOT decayed: it stays the exact count. Initialize the half-lives
            # ln2 / (-ln lam_h) log-spaced across heads so the layer sees several time scales.
            hl = torch.logspace(math.log10(decay_half_life_min), math.log10(decay_half_life_max), heads) \
                if heads > 1 else torch.tensor([decay_half_life_max])
            rate = math.log(2.0) / hl                       # -ln(lam)
            self.decay_rate = nn.Parameter(torch.log(torch.expm1(rate)))  # softplus^-1(rate)
        else:
            self.decay_rate = None
        self.k_proj = nn.Linear(d_model, d_state, bias=False)
        self.v_proj = nn.Linear(d_model, d_state, bias=False)
        self.q_proj = nn.Linear(d_model, d_state, bias=False)
        # RWKV-7 delta-rule inputs: per-channel decay w_t in (0,1) and in-context
        # update gate a_t in (0,1). Only allocated when rule="delta" (keeps legacy
        # checkpoints/parameter names unchanged).
        if rule == "delta":
            self.w_proj = nn.Linear(d_model, d_state, bias=False)
            self.a_proj = nn.Linear(d_model, d_state, bias=False)
            hl = torch.logspace(math.log10(decay_half_life_min), math.log10(decay_half_life_max), d_state) \
                if d_state > 1 else torch.tensor([decay_half_life_max])
            rate = math.log(2.0) / hl
            self.w_bias = nn.Parameter(torch.log(torch.expm1(rate)))  # softplus^-1(rate)
            self.a_bias = nn.Parameter(torch.tensor(float(delta_a_bias_init)))
        else:
            self.w_proj = None
            self.a_proj = None
            self.w_bias = None
            self.a_bias = None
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

    def _project_delta(self, u: torch.Tensor):
        """Project ``u`` to RWKV-7 delta-rule inputs ``(q, k, v, w, a)``.

        All outputs are shaped ``[..., H, head_dim]``. Keys are L2-normalized
        (unit-norm keys keep A_t = diag(w_t) - (a_t k_t) k_t^T contractive);
        ``w_t = exp(-softplus(w_proj u + w_bias))`` in (0, 1) is the per-channel
        decay and ``a_t = sigmoid(a_proj u + a_bias)`` in (0, 1) the update gate.
        """
        shape = u.shape[:-1] + (self.n_heads, self.head_dim)
        k = self.k_proj(u).reshape(shape)
        v = self.v_proj(u).reshape(shape)
        q = self.q_proj(u).reshape(shape)
        wlog = self.w_proj(u).reshape(shape)
        alog = self.a_proj(u).reshape(shape)
        if self.qk_norm:
            q = self.q_norm(q)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
        if self.value_norm:
            v = self.v_norm(v)
        w_bias = self.w_bias.view(self.n_heads, self.head_dim)
        w = torch.exp(-F.softplus(wlog + w_bias))
        a = torch.sigmoid(alog + self.a_bias)
        return q, k, v, w, a

    def _chunked_delta_prefix(self, q: torch.Tensor, key: torch.Tensor, v: torch.Tensor,
                              w: torch.Tensor, a: torch.Tensor,
                              init_state: Optional[torch.Tensor] = None):
        """Delta prefix readout; disables autocast and picks the sync-free CPU/CUDA path."""
        device = q.device
        if device.type in ("cuda", "cpu") and torch.is_autocast_enabled(device.type):
            with torch.autocast(device_type=device.type, enabled=False):
                return self._chunked_delta_prefix_impl(q, key, v, w, a, init_state)
        return self._chunked_delta_prefix_impl(q, key, v, w, a, init_state)

    def _chunked_delta_prefix_impl(self, q, key, v, w, a, init_state):
        if q.device.type == "mps":
            return self._chunked_delta_prefix_mps(q, key, v, w, a, init_state)
        return self._chunked_delta_prefix_fp64(q, key, v, w, a, init_state)

    def _chunked_delta_prefix_fp64(self, q: torch.Tensor, key: torch.Tensor, v: torch.Tensor,
                                   w: torch.Tensor, a: torch.Tensor,
                                   init_state: Optional[torch.Tensor] = None):
        """Sync-free vectorized delta scan using fixed internal chunks and fp64 decay factors.

        The pairwise-decay factors use log-decay centered at half the chunk's total log
        decay, so both factors stay within exp(±250) for up to
        ``_DELTA_DOUBLE_MAX_LOG_RANGE`` log-decay range; very fast decays are floored at
        the same safe bound. Only the factor products (M, scores) are computed in fp64
        and immediately cast to fp32; triangular solves, state carry, and readouts stay
        fp32.
        """
        B, T, H, s = q.shape
        wdim = v.shape[-1]
        C = self.chunk_size
        if C <= 0:
            raise ValueError("_chunked_delta_prefix requires chunk_size > 0")
        device = q.device
        dtype_out = q.dtype
        if T == 0:
            S0 = (torch.zeros(B, H, s, wdim, device=device, dtype=dtype_out)
                  if init_state is None else init_state.to(device=device, dtype=dtype_out))
            return q.new_zeros((B, 0, H, wdim)), S0

        qf, kf, vf, wf, af = (x.float() for x in (q, key, v, w, a))
        L = min(C, _DELTA_DOUBLE_MAX_CHUNK)
        pad = (-T) % L
        if pad:
            qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, 0, 0, pad))
            af = F.pad(af, (0, 0, 0, 0, 0, pad))
            wf = F.pad(wf, (0, 0, 0, 0, 0, pad), value=1.0)
        Tp = T + pad
        n = Tp // L

        def to_chunks(x):
            return x.reshape(B, n, L, H, x.shape[-1]).permute(0, 1, 3, 2, 4)

        qc, kc, vc, ac, wc = (to_chunks(x) for x in (qf, kf, vf, af, wf))
        logw = torch.log(wc.double().clamp_min(1e-30))
        logw = logw.clamp_min(-_DELTA_DOUBLE_MAX_LOG_RANGE / L)
        logG = logw.cumsum(dim=-2)
        logG_prev = torch.cat(
            [torch.zeros_like(logG[..., :1, :]), logG[..., :-1, :]], dim=-2)
        logG_last = logG[..., -1:, :]
        ref = 0.5 * logG_last
        kd = kc.double()
        akd = ac.double() * kd
        A_vec = akd * torch.exp(logG_prev - ref)
        B_pair = kd * torch.exp(ref - logG)
        M = torch.einsum("...id,...jd->...ij", A_vec, B_pair).float()
        q_vec = qc.double() * torch.exp(logG_prev - ref)
        scores = torch.einsum("...id,...jd->...ij", q_vec, B_pair).float()

        Gprev = torch.exp(logG_prev.float())
        G_last = torch.exp(logG_last.float()).squeeze(-2)
        B_final = kc * torch.exp((logG_last - logG).float())
        ak = ac * kc
        A_state = ak * Gprev

        mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1)
        eye = torch.eye(L, device=device, dtype=torch.float32)
        Tmat = torch.where(mask, M, torch.zeros_like(M)) + eye
        U = torch.linalg.solve_triangular(Tmat, vc, upper=False, unitriangular=True)
        Y = torch.linalg.solve_triangular(Tmat, A_state, upper=False, unitriangular=True)
        Q_chunk = torch.einsum("...jd,...jw->...dw", B_final, U)
        BtY = torch.einsum("...jd,...je->...de", B_final, Y)
        P_chunk = torch.diag_embed(G_last) - BtY

        if init_state is None:
            S = torch.zeros(B, H, s, wdim, device=device, dtype=torch.float32)
        else:
            S = init_state.to(device=device, dtype=torch.float32)
        T_ins = []
        for c in range(n):
            T_ins.append(S)
            S = torch.einsum("bhde,bhew->bhdw", P_chunk[:, c], S) + Q_chunk[:, c]
        S_final = S
        T_in_all = torch.stack(T_ins, dim=1)

        W = U - torch.einsum("...id,...dw->...iw", Y, T_in_all)
        scores = torch.where(mask, scores, torch.zeros_like(scores))
        intra = torch.einsum("...ij,...jw->...iw", scores, W)
        qG = qc * Gprev
        inter = torch.einsum("...id,...dw->...iw", qG, T_in_all)
        raw = (inter + intra).permute(0, 1, 3, 2, 4).reshape(B, Tp, H, wdim)[:, :T]
        return raw.to(dtype_out), S_final.to(dtype_out)

    def _chunked_delta_prefix_mps(self, q: torch.Tensor, key: torch.Tensor, v: torch.Tensor,
                                  w: torch.Tensor, a: torch.Tensor,
                                  init_state: Optional[torch.Tensor] = None):
        """fp32 adaptive fallback for MPS (Metal has no float64 support).

        Exclusive RWKV-7 delta-rule prefix readout, vectorized chunkwise.

        ``q, key, w, a``: ``[B, T, H, s]``; ``v``: ``[B, T, H, w_dim]``;
        ``init_state``: optional inclusive ``T [B, H, s, w_dim]`` carried across chunks.
        Returns ``raw [B, T, H, w_dim]`` (readout at token ``t`` against state after
        tokens ``< t``) and the inclusive final state ``[B, H, s, w_dim]``.

        Within a chunk, with ``W_t`` the delta-corrected value written by token ``t``,
        the recurrence is solved as a unit-lower-triangular system
        ``(I + L) W = V - A_state @ T_in`` (L_{i,j} = a'_i . k'_j for j<i), with all
        chunks' affine summaries ``T_out = P_chunk @ T_in + Q_chunk`` computed in
        parallel. Only the sequential state carry and the readout combination loop over
        chunks; there is no per-token Python loop. Cumulative log-decay differences keep
        the pairwise decays stable, and internal sub-chunks shrink if a channel's decay
        over one chunk could overflow float32 exponentials.
        """
        B, T, H, s = q.shape
        wdim = v.shape[-1]
        C = self.chunk_size
        if C <= 0:
            raise ValueError("_chunked_delta_prefix requires chunk_size > 0")
        device = q.device
        dtype_out = q.dtype
        if T == 0:
            S0 = (torch.zeros(B, H, s, wdim, device=device, dtype=dtype_out)
                  if init_state is None else init_state.to(device=device, dtype=dtype_out))
            return q.new_zeros((B, 0, H, wdim)), S0

        # Compute in float32 for exponential range/precision (bf16/fp16 safe).
        qf, kf, vf, wf, af = (x.float() for x in (q, key, v, w, a))
        logw_all = torch.log(wf.clamp_min(1e-30))
        max_rate = (-logw_all).amax().item()
        if max_rate > 0:
            safe_C = max(1, int(_DELTA_MAX_LOG_RANGE / max_rate))
        else:
            safe_C = C
        L = min(C, _DELTA_MAX_INTERNAL_CHUNK, safe_C)
        pad = (-T) % L
        if pad:
            qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
            kf = F.pad(kf, (0, 0, 0, 0, 0, pad))
            vf = F.pad(vf, (0, 0, 0, 0, 0, pad))
            af = F.pad(af, (0, 0, 0, 0, 0, pad))
            wf = F.pad(wf, (0, 0, 0, 0, 0, pad), value=1.0)
        Tp = T + pad
        n = Tp // L

        def to_chunks(x):
            return x.reshape(B, n, L, H, x.shape[-1]).permute(0, 1, 3, 2, 4)

        qc, kc, vc, ac, wc = (to_chunks(x) for x in (qf, kf, vf, af, wf))
        logw = torch.log(wc.clamp_min(1e-30))
        logG = logw.cumsum(dim=-2)  # inclusive cumulative log decay within chunk
        logG_prev = torch.cat(
            [torch.zeros_like(logG[..., :1, :]), logG[..., :-1, :]], dim=-2)
        Gprev = torch.exp(logG_prev)         # <= 1
        ref = logG[..., -1:, :]              # most-decayed log product in chunk
        # Pairwise decay G_{i-1}/G_j factors as exp(logG_prev_i - ref) *
        # exp(ref - logG_j); both factors stay in safe range after sub-chunking.
        ak = ac * kc
        A_state = ak * Gprev
        A_vec = ak * torch.exp(logG_prev - ref)
        B_mat = kc * torch.exp(ref - logG)

        M = torch.einsum("...id,...jd->...ij", A_vec, B_mat)  # [B,n,H,L,L]
        mask = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1)
        eye = torch.eye(L, device=device, dtype=torch.float32)
        Tmat = torch.where(mask, M, torch.zeros_like(M)) + eye
        # Solve for delta-corrected values U = (I+L)^-1 V and T_in response Y.
        U = torch.linalg.solve_triangular(Tmat, vc, upper=False, unitriangular=True)
        Y = torch.linalg.solve_triangular(Tmat, A_state, upper=False, unitriangular=True)

        # Parallel chunk affine summaries: T_out = P_chunk @ T_in + Q_chunk.
        Q_chunk = torch.einsum("...jd,...jw->...dw", B_mat, U)
        BtY = torch.einsum("...jd,...je->...de", B_mat, Y)
        G_last = torch.exp(ref).squeeze(-2)
        P_chunk = torch.diag_embed(G_last) - BtY

        # Sequential state carry across chunks (only n = T/L steps).
        if init_state is None:
            S = torch.zeros(B, H, s, wdim, device=device, dtype=torch.float32)
        else:
            S = init_state.to(device=device, dtype=torch.float32)
        T_ins = []
        for c in range(n):
            T_ins.append(S)
            S = torch.einsum("bhde,bhew->bhdw", P_chunk[:, c], S) + Q_chunk[:, c]
        S_final = S
        T_in_all = torch.stack(T_ins, dim=1)  # [B,n,H,s,w]

        # Delta-corrected values and readout (inter-chunk state + intra-chunk scores).
        W = U - torch.einsum("...id,...dw->...iw", Y, T_in_all)
        q_vec = qc * torch.exp(logG_prev - ref)
        scores = torch.einsum("...id,...jd->...ij", q_vec, B_mat)
        scores = torch.where(mask, scores, torch.zeros_like(scores))
        intra = torch.einsum("...ij,...jw->...iw", scores, W)
        qG = qc * Gprev
        inter = torch.einsum("...id,...dw->...iw", qG, T_in_all)
        raw = (inter + intra).permute(0, 1, 3, 2, 4).reshape(B, Tp, H, wdim)[:, :T]
        return raw.to(dtype_out), S_final.to(dtype_out)

    def _forward_delta_chunked(self, u: torch.Tensor) -> torch.Tensor:
        B, T, _ = u.shape
        if self.input_norm:
            u = self.input_norm_layer(u)
        q, k, v, w, a = self._project_delta(u)
        H, s = self.n_heads, self.head_dim
        if not self.use_count:
            c = None
        elif self.count_mode == "unit":
            c = torch.arange(T, device=u.device, dtype=u.dtype).view(1, T, 1).expand(B, T, 1)
        else:
            leaves = F.softplus(self.c_proj(u) + self.count_bias)
            c = torch.cumsum(leaves, dim=1) - leaves
        if self.collect_z:
            v = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)
        raw, _ = self._chunked_delta_prefix(q, k, v, w, a)
        zraw = raw[..., -1:] if self.collect_z else None
        if self.collect_z:
            raw = raw[..., :-1]
        return self._combine(raw, zraw, c)

    def push_state_delta(self, state: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         w: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """One-token delta-rule state update: ``T <- P_t T + Q_t`` (functional)."""
        if self.collect_z:
            v = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)
        ak = a * k
        row = torch.einsum("bhd,bhdw->bhw", ak, state)
        return w.unsqueeze(-1) * state + k.unsqueeze(-1) * (v - row).unsqueeze(-2)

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

    # ------------------------------------------------------------------
    # Chunkwise form (associative_mem_chunk_size > 0) with optional per-head decay
    # ------------------------------------------------------------------
    def decay_lambda(self) -> torch.Tensor:
        """Per-head decay factors ``lam_h = exp(-softplus(a_h))`` in (0, 1)."""
        return torch.exp(-F.softplus(self.decay_rate))

    def _state_width(self) -> int:
        # an extra value column of ones carries the key mass z = sum lam^(..) key
        return self.head_dim + (1 if self.collect_z else 0)

    def _chunked_prefix(self, q: torch.Tensor, key: torch.Tensor, v: torch.Tensor, lam: torch.Tensor,
                        init_state: Optional[torch.Tensor] = None):
        """Exclusive decayed prefix readout, computed chunk by chunk.

        ``q``, ``key``: [B, T, H, s]; ``v``: [B, T, H, w]; ``lam``: [H] in (0, 1);
        ``init_state`` (optional): inclusive memory state [B, H, s, w] carried from previous
        tokens (for streaming/long-context chunks).
        Returns ``raw[b, t, h] = sum_{j<t} lam_h^(t-1-j) (q_t . key_j) v_j`` as [B, T, H, w]
        and the inclusive final state ``S_T = sum_{j<T} lam^(T-1-j) key_j v_j^T`` as [B, H, s, w].
        No inverse powers of ``lam`` are formed, so any decay rate is numerically safe.
        """
        B, T, H, s = q.shape
        C = self.chunk_size
        device, dtype = q.device, q.dtype
        loglam = torch.log(lam.float())                                   # [H]

        def block(qb, kb, vb):
            """Equal-length chunks. qb/kb: [B, n, H, L, s]; vb: [B, n, H, L, w]."""
            n, L = qb.shape[1], qb.shape[3]
            idx = torch.arange(L, device=device)
            expo = (idx[:, None] - 1 - idx[None, :]).clamp(min=0)          # lam^(i-1-j), zero where j >= i
            valid = (idx[:, None] - 1 - idx[None, :]) >= 0
            dec = torch.where(valid, torch.exp(loglam[:, None, None] * expo[None]), torch.zeros(1, device=device))
            dec = dec.to(dtype)                                            # [H, L, L]
            scores = torch.einsum("bnhid,bnhjd->bhnij", qb, kb) * dec[None, :, None]   # [B, H, n, L, L]
            intra = torch.einsum("bhnij,bnhjw->bnhiw", scores, vb)                      # [B, n, H, L, w]
            # chunk state  sum_j lam^(L-1-j) key_j v_j^T
            w_end = torch.exp(loglam[:, None] * (L - 1 - idx)[None]).to(dtype)          # [H, L]
            state = torch.einsum("bnhid,bnhiw->bnhdw", kb * w_end[None, None, :, :, None], vb)  # [B, n, H, s, w]
            # inter-chunk part uses (lam^i q_t)^T S_in
            powi = torch.exp(loglam[:, None] * idx[None]).to(dtype)                     # [H, L]
            lamL = torch.exp(loglam * L)                                               # [H]
            return intra, state, qb * powi[None, None, :, :, None], lamL

        out = []
        S_in = (q.new_zeros((B, H, s, v.shape[-1])) if init_state is None
                else init_state.to(device=device, dtype=dtype))
        start = 0
        while start < T:
            L = min(C, T - start)
            n = (T - start) // L
            end = start + n * L
            sl = slice(start, end)
            shape = (B, n, L, H, -1)
            qb = q[:, sl].reshape(shape).permute(0, 1, 3, 2, 4)
            kb = key[:, sl].reshape(shape).permute(0, 1, 3, 2, 4)
            vb = v[:, sl].reshape(shape).permute(0, 1, 3, 2, 4)
            intra, state, qs, lamL = block(qb, kb, vb)
            ins = []
            acc = S_in
            for i in range(n):                                  # state entering each chunk (exclusive)
                ins.append(acc)
                acc = acc * lamL[None, :, None, None] + state[:, i]
            S_in_all = torch.stack(ins, dim=1)                                  # [B, n, H, s, w]
            inter = torch.einsum("bnhid,bnhdw->bnhiw", qs, S_in_all)            # [B, n, H, L, w]
            out.append((intra + inter).permute(0, 1, 3, 2, 4).reshape(B, n * L, H, v.shape[-1]))
            S_in = acc
            start = end
        return torch.cat(out, dim=1), S_in

    def _combine(self, raw: torch.Tensor, zraw: Optional[torch.Tensor], c: Optional[torch.Tensor]) -> torch.Tensor:
        """Assemble memory features from per-head readouts. raw: [B, T, H, s]; zraw: [B, T, H, 1] or None."""
        B, T, H, s = raw.shape
        if self.readout_scale:
            raw = raw / math.sqrt(s)
        feats = []
        if not self.normalize or self.hybrid:
            feats.append(raw.reshape(B, T, H * s))
        if self.normalize or self.hybrid:
            assert zraw is not None
            feats.append((raw / zraw.clamp(min=self.eps)).reshape(B, T, H * s))
        if self.use_count:
            assert c is not None
            feats.append(_count_feature(c, self.count_readout))
        return self.o_proj(torch.cat(feats, dim=-1))

    def _forward_chunked(self, u: torch.Tensor) -> torch.Tensor:
        B, T, _ = u.shape
        if self.input_norm:
            u = self.input_norm_layer(u)
        q, k, key, v = self._project(u)
        H, s = self.n_heads, self.head_dim
        q = q.reshape(B, T, H, s)
        key = key.reshape(B, T, H, s)
        v = v.reshape(B, T, H, s)
        if not self.use_count:
            c = None
        elif self.count_mode == "unit":
            # exact token count of the real prefix (padding is excluded by construction: no padding here)
            c = torch.arange(T, device=u.device, dtype=u.dtype).view(1, T, 1).expand(B, T, 1)
        else:
            leaves = F.softplus(self.c_proj(u) + self.count_bias)
            c = torch.cumsum(leaves, dim=1) - leaves
        if self.collect_z:
            v = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)
        lam = self.decay_lambda().to(u.dtype) if self.decay else torch.ones(H, device=u.device, dtype=u.dtype)
        raw, _ = self._chunked_prefix(q, key, v, lam)
        zraw = raw[..., -1:] if self.collect_z else None
        if self.collect_z:
            raw = raw[..., :-1]
        return self._combine(raw, zraw, c)

    def _forward_chunk_delta(self, u: torch.Tensor, state=None):
        B, T, _ = u.shape
        if self.input_norm:
            u = self.input_norm_layer(u)
        q, k, v, w, a = self._project_delta(u)
        S_prev, c_tot = (None, None) if state is None else state
        if not self.use_count:
            c, new_c = None, None
        elif self.count_mode == "unit":
            offset = 0 if c_tot is None else c_tot
            base = torch.zeros((B, 1, 1), device=u.device, dtype=u.dtype)
            pos = torch.arange(T, device=u.device, dtype=u.dtype).view(1, T, 1)
            if isinstance(offset, torch.Tensor):
                c = offset.view(B, 1, 1) + pos
                new_c = offset + T
            else:
                c = base + (float(offset) + pos)
                new_c = offset + T
        else:
            leaves = F.softplus(self.c_proj(u) + self.count_bias)
            local = torch.cumsum(leaves, dim=1) - leaves
            chunk_sum = leaves.sum(dim=1)
            if c_tot is None:
                c = local
                new_c = chunk_sum
            else:
                c = c_tot.unsqueeze(1) + local
                new_c = c_tot + chunk_sum
        if self.collect_z:
            v = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)
        raw, S_new = self._chunked_delta_prefix(q, k, v, w, a, init_state=S_prev)
        zraw = raw[..., -1:] if self.collect_z else None
        if self.collect_z:
            raw = raw[..., :-1]
        return self._combine(raw, zraw, c), (S_new, new_c)

    def forward_chunk(self, u: torch.Tensor, state=None):
        """Chunked-prefill forward carrying state across chunks.

        Requires ``chunk_size > 0``. ``state`` is ``None`` or ``(S, c_tot)`` where ``S`` is
        the inclusive memory state [B, H, s, w] and ``c_tot`` the accumulated count register
        (``[B,1]`` for learned counts, a scalar/None for unit counts / no count).
        Returns ``(out [B,T,D], new_state)`` and is equivalent to :meth:`forward` over the
        concatenation of all chunks.
        """
        if self.chunk_size <= 0:
            raise ValueError("forward_chunk requires associative_mem_chunk_size > 0")
        if self.rule == "delta":
            return self._forward_chunk_delta(u, state)
        B, T, _ = u.shape
        if self.input_norm:
            u = self.input_norm_layer(u)
        q, k, key, v = self._project(u)
        H, s = self.n_heads, self.head_dim
        q = q.reshape(B, T, H, s)
        key = key.reshape(B, T, H, s)
        v = v.reshape(B, T, H, s)
        S_prev, c_tot = (None, None) if state is None else state
        if not self.use_count:
            c, new_c = None, None
        elif self.count_mode == "unit":
            offset = 0 if c_tot is None else c_tot
            base = torch.zeros((B, 1, 1), device=u.device, dtype=u.dtype)
            pos = torch.arange(T, device=u.device, dtype=u.dtype).view(1, T, 1)
            if isinstance(offset, torch.Tensor):
                c = offset.view(B, 1, 1) + pos
                new_c = offset + T
            else:
                c = base + (float(offset) + pos)
                new_c = offset + T
        else:
            leaves = F.softplus(self.c_proj(u) + self.count_bias)
            local = torch.cumsum(leaves, dim=1) - leaves
            chunk_sum = leaves.sum(dim=1)
            if c_tot is None:
                c = local
                new_c = chunk_sum
            else:
                c = c_tot.unsqueeze(1) + local
                new_c = c_tot + chunk_sum
        if self.collect_z:
            v = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)
        lam = self.decay_lambda().to(u.dtype) if self.decay else torch.ones(H, device=u.device, dtype=u.dtype)
        raw, S_new = self._chunked_prefix(q, key, v, lam, init_state=S_prev)
        zraw = raw[..., -1:] if self.collect_z else None
        if self.collect_z:
            raw = raw[..., :-1]
        return self._combine(raw, zraw, c), (S_new, new_c)

    # -- step-by-step state for the decoder (O(1) state per head) --
    def init_state(self, batch: int, device, dtype) -> torch.Tensor:
        """Running inclusive state [B, H, s, w]; read out BEFORE pushing the current token."""
        return torch.zeros((batch, self.n_heads, self.head_dim, self._state_width()), device=device, dtype=dtype)

    def readout_state(self, q: torch.Tensor, state: torch.Tensor, c: Optional[torch.Tensor]) -> torch.Tensor:
        """q: [B, H, s]; state: [B, H, s, w]; c: [B, 1] or None."""
        raw = torch.einsum("bhd,bhdw->bhw", q, state).unsqueeze(1)          # [B, 1, H, w]
        zraw = raw[..., -1:] if self.collect_z else None
        if self.collect_z:
            raw = raw[..., :-1]
        return self._combine(raw, zraw, c.unsqueeze(1) if c is not None else None).squeeze(1)

    def push_state(self, state: torch.Tensor, key: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """key, v: [B, H, s]. state <- lam * state + key v^T (componentwise per head)."""
        if self.collect_z:
            v = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)
        if self.decay:
            lam = self.decay_lambda().to(state.dtype)
            state = state * lam[None, :, None, None]
        return state + torch.einsum("bhd,bhw->bhdw", key, v)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Parallel prefix readout. u: [B,T,D]; returns [B,T,D]."""
        if self.rule == "delta":
            return self._forward_delta_chunked(u)
        if self.chunk_size > 0:
            return self._forward_chunked(u)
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
        if self.rule == "delta":
            raise ValueError("delta rule uses chunked running state, not Fenwick stack query")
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
        if self.rule == "delta":
            raise ValueError("delta rule uses chunked running state, not Fenwick stack push")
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
