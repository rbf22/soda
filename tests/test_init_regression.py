"""Init regression: GPT-2-style init must keep logits small and random-target loss
near ln(V) (the old default init gave logit std sqrt(d) and loss ~90)."""
import math

import torch
import torch.nn.functional as F

from gtcausal import GTCausalConfig, GTCausalLM
from baselines import TransformerLM


def _check(model, vocab):
    model.eval()
    x = torch.randint(0, vocab, (4, 64))
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab), torch.randint(0, vocab, (4 * 64,)))
    assert logits.std().item() < 1.0, f"logit std {logits.std().item()}"
    assert abs(loss.item() - math.log(vocab)) / math.log(vocab) < 0.05, loss.item()


def test_init_regression_gt_all_merges():
    for gate in ("A", "sum", "tanh"):
        _check(GTCausalLM(GTCausalConfig(vocab_size=256, d_model=32, n_layers=2, gate_form=gate)), 256)


def test_init_regression_transformer():
    _check(TransformerLM(256, 32, 2, 4, 64), 256)
