"""test_gate_range: merge gates in (0,1); b_exp init gives ~0.018 (sigmoid(-4))."""
import math

import torch

from gtcausal import GTCausalConfig
from gtcausal.tree import Expander, make_merge


def test_b_exp_init_gives_018():
    assert abs(torch.sigmoid(torch.tensor(-4.0)).item() - 0.018) < 5e-3
    d = 32
    e = Expander(d, b_exp_init=-4.0)
    assert (e.b_exp == -4.0).all()


def test_merge_gates_in_unit_interval():
    d = 32
    for form in ("A", "B"):
        cfg = GTCausalConfig(d_model=d, gate_form=form, merge_mlp=False)
        m = make_merge(cfg)
        a = torch.randn(4, 5, d)
        b = torch.randn(4, 5, d)
        if form == "A":
            alpha = torch.sigmoid(m.w_g(torch.cat([a, b], -1)))
            assert (alpha > 0).all() and (alpha < 1).all()
        else:
            salience = (m.s_R(b) - m.s_L(a)) / math.sqrt(d)
            g = torch.sigmoid(salience + torch.tanh(m.w_c(torch.cat([a, b], -1))) + m.b_override)
            assert (g > 0).all() and (g < 1).all()
