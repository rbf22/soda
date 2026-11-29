import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402


@pytest.fixture(params=["A", "sum", "tanh", "pna"])
def merge_config(request):
    """Core G0 suite runs for the convex baseline and both recommended alternatives."""
    return GTCausalConfig(
        vocab_size=128,
        d_model=32,
        n_layers=2,
        max_train_len=2048,
        gate_form=request.param,
        merge_mlp=False,
        share_across_levels=True,
        use_shift=True,
        use_expander=False,
        seed=0,
    )


@pytest.fixture
def small_config():
    return GTCausalConfig(
        vocab_size=128,
        d_model=32,
        n_layers=2,
        max_train_len=2048,
        gate_form="A",
        merge_mlp=False,
        share_across_levels=True,
        use_shift=True,
        use_expander=False,
        seed=0,
    )


@pytest.fixture
def make_model():
    def _make(cfg: GTCausalConfig) -> GTCausalLM:
        return GTCausalLM(cfg).eval()

    return _make
