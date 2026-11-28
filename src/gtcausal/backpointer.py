"""Causal back-pointers and Fenwick block decomposition.

Clean-room. The Fenwick decomposition (§4.1a) tiles [0, t) into aligned blocks,
one per set bit of `t`, oldest/largest first. The causal back-pointer (§4.2)
replaces the paper's non-causal random permutation with a deterministic,
length-agnostic mapping to an earlier node at the same tree level.
"""
from __future__ import annotations

import math

import torch

_MASK64 = 0xFFFFFFFFFFFFFFFF


def fenwick_blocks(t: int):
    """Blocks tiling [0, t), oldest/largest first.

    Each block is ``(level k, index j)`` spanning leaves ``[j*2**k, (j+1)*2**k)``.

    >>> fenwick_blocks(13)
    [(3, 0), (2, 2), (0, 12)]
    """
    blocks, start = [], 0
    for k in reversed(range(t.bit_length())):
        if (t >> k) & 1:
            blocks.append((k, start >> k))  # start is always a multiple of 2**k here
            start += 1 << k
    return blocks


def prefix_blocks_for_leaf(L: int, t: int):
    """Left-sibling blocks merged for leaf ``t`` in a tree of depth ``L``.

    Walking from the root to leaf ``t``, we add the left sibling at level ``k``
    exactly when bit ``k`` of ``t`` is set, largest (highest) level first. This must
    equal ``fenwick_blocks(t)``; `test_fenwick_decomposition` asserts that.
    """
    blocks = []
    for k in reversed(range(L)):  # levels L-1 .. 0 that the walk descends through
        if (t >> k) & 1:
            j = t >> (k + 1)
            blocks.append((k, 2 * j))
    return blocks


def _mix64(x: int) -> int:
    # splitmix64 finalizer
    x &= _MASK64
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & _MASK64
    return x ^ (x >> 31)


def hash64(level: int, idx: int, seed: int) -> int:
    """Deterministic 64-bit hash of (level, idx, seed)."""
    x = (0x9E3779B97F4A7C15 ^ seed ^ level ^ (idx * 0x9E3779B97F4A7C15)) & _MASK64
    x = _mix64(x + 0x9E3779B97F4A7C15 + (seed << 6) + (level << 3) + idx)
    return x & _MASK64


def _u_series(level: int, n_nodes: int, seed: int) -> torch.Tensor:
    """Uniform [0,1) values for node indices 0..n_nodes-1 at ``level``."""
    out = torch.empty(n_nodes, dtype=torch.float64)
    for i in range(n_nodes):
        out[i] = hash64(level, i, seed) / float(_MASK64 + 1)
    return out


def back_pointer_indices(
    level: int,
    n_nodes: int,
    seed: int,
    mode: str = "hash_back",
) -> torch.Tensor:
    """Back-pointer index for every node at ``level``.

    Returns ``LongTensor`` of shape ``[n_nodes]`` with ``bp[j]`` in ``[0, j)``,
    and ``bp[0] = -1`` (no earlier node). Cached per (level, n_nodes, mode, seed)
    by :func:`get_backpointer`.
    """
    idx = torch.arange(n_nodes, dtype=torch.long)
    if n_nodes == 0:
        return idx

    if mode == "hash_back":
        u = _u_series(level, n_nodes, seed)
        # log-uniform offset in [1, idx]; floor(exp(u*log(idx))) in [1, idx-1] for idx>=2
        log_idx = torch.log(idx.clamp_min(1).to(torch.float64))
        offset = torch.floor(torch.exp(u * log_idx)).long()
    elif mode == "pow2_skip":
        u = _u_series(level, n_nodes, seed)
        max_k = torch.floor(torch.log2(idx.clamp_min(1).to(torch.float64))).long()
        k = (u * (max_k + 1).to(torch.float64)).long()  # always <= max_k since u < 1
        offset = (torch.tensor(2.0).pow(k.float())).long()
    else:
        raise ValueError(f"unknown mode {mode}")

    offset = torch.clamp(offset, min=1)
    offset = torch.minimum(offset, idx.clamp_min(1))  # keeps bp >= 0 for idx >= 1
    bp = idx - offset
    # index 0 has no earlier node
    bp = torch.where(idx == 0, torch.full_like(bp, -1), bp)
    return bp


_BP_CACHE: dict = {}


def get_backpointer(level: int, n_nodes: int, seed: int, mode: str = "hash_back") -> torch.Tensor:
    key = (level, n_nodes, seed, mode)
    if key not in _BP_CACHE:
        _BP_CACHE[key] = back_pointer_indices(level, n_nodes, seed, mode)
    return _BP_CACHE[key]
