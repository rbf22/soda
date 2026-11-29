"""Systematic edge lengths: T=1,2,3, 2^k±1, and beyond train context."""
import pytest
import torch

from gtcausal import GTCausalLM


@pytest.mark.slow
@pytest.mark.parametrize("T", [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                               127, 128, 129, 255, 256, 257, 1000, 2048, 4096])
def test_edge_lengths(merge_config, T):
    model = GTCausalLM(merge_config).eval()
    ids = torch.randint(0, merge_config.vocab_size, (1, T))
    with torch.no_grad():
        out = model(ids)
    assert out.shape == (1, T, merge_config.vocab_size)
    assert torch.isfinite(out).all()
