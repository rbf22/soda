"""test_convex_hull: with expander off and merge_mlp=False, each tree summary
channel lies within the min/max of its leaf channels (paper's Prop. 1, §4.6)."""
import torch

from gtcausal import GTCausalConfig
from gtcausal.tree import LeafShift, RMSNorm, bottom_up, make_merge


def _summaries(cfg, x):
    d = cfg.d_model
    leaf = LeafShift(d, cfg.leaf_mlp_hidden, use_shift=cfg.use_shift, eps=cfg.norm_eps)
    merge = make_merge(cfg)
    u = leaf(RMSNorm(d, eps=cfg.norm_eps)(x))
    T = u.shape[1]
    L = T.bit_length() - 1
    S = bottom_up(u, merge, None, cfg.seed, cfg.expander_mode, L)
    return u, S


def test_convex_hull_form_a():
    cfg = GTCausalConfig(vocab_size=128, d_model=32, n_layers=1, gate_form="A", merge_mlp=False)
    x = torch.randn(1, 64, cfg.d_model)
    u, S = _summaries(cfg, x)
    lo = u.min(dim=1).values  # [1, D]
    hi = u.max(dim=1).values
    for lvl, s in enumerate(S):
        assert (s >= lo.unsqueeze(1) - 1e-5).all(), f"level {lvl} below hull"
        assert (s <= hi.unsqueeze(1) + 1e-5).all(), f"level {lvl} above hull"


def test_convex_hull_form_b():
    cfg = GTCausalConfig(vocab_size=128, d_model=32, n_layers=1, gate_form="B", merge_mlp=False)
    x = torch.randn(1, 64, cfg.d_model)
    u, S = _summaries(cfg, x)
    lo = u.min(dim=1).values
    hi = u.max(dim=1).values
    for lvl, s in enumerate(S):
        assert (s >= lo.unsqueeze(1) - 1e-5).all(), f"level {lvl} below hull"
        assert (s <= hi.unsqueeze(1) + 1e-5).all(), f"level {lvl} above hull"


def test_sum_is_not_bounded_by_leaf_hull():
    """Inverted hull check: additive accumulation must be able to exceed the hull."""
    cfg = GTCausalConfig(vocab_size=128, d_model=32, n_layers=1, gate_form="sum", merge_mlp=False)
    x = torch.ones(1, 64, cfg.d_model)
    u, S = _summaries(cfg, x)
    assert S[-1].max().item() > u.max().item() + 1e-6
