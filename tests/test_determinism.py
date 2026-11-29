"""Determinism: same seed + input -> same logits (eval, fp32)."""
import torch

from gtcausal import GTCausalLM


def test_determinism(merge_config):
    torch.manual_seed(123)
    m1 = GTCausalLM(merge_config).eval()
    torch.manual_seed(123)
    m2 = GTCausalLM(merge_config).eval()
    ids = torch.randint(0, merge_config.vocab_size, (1, 64))
    with torch.no_grad():
        a, b = m1(ids), m2(ids)
    assert torch.equal(a, b), f"max diff {(a-b).abs().max().item()}"
