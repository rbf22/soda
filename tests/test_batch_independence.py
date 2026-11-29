"""Batch independence: perturbing one sequence must not change another's output."""
import torch

from gtcausal import GTCausalLM


def test_batch_independence(merge_config):
    model = GTCausalLM(merge_config).eval()
    ids = torch.randint(0, merge_config.vocab_size, (2, 64))
    with torch.no_grad():
        base = model(ids)
        ids2 = ids.clone()
        ids2[0, 17] = (ids2[0, 17] + 1) % merge_config.vocab_size
        pert = model(ids2)
    assert torch.equal(base[1], pert[1]), "batch element 1 changed when element 0 was perturbed"
