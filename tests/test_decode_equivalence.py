"""test_decode_equivalence: parallel logits vs step-by-step decode agree
(max abs diff <= 1e-4) for T up to 512, parametrized over every merge and expander."""
import pytest
import torch

from gtcausal import GTCausalConfig, GTCausalLM, decode_logits


def _check(cfg, T, tol=1e-4):
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    with torch.no_grad():
        parallel = model(ids)
        decoded = decode_logits(model, ids)
    diff = (parallel - decoded).abs().max().item()
    assert diff <= tol, f"T={T} gate={cfg.gate_form} expander={cfg.use_expander}: max abs diff {diff}"


@pytest.mark.parametrize("gate_form", ["A", "sum", "tanh"])
def test_decode_equivalence_no_expander(gate_form):
    cfg = GTCausalConfig(
        vocab_size=128, d_model=32, n_layers=2, max_train_len=2048,
        gate_form=gate_form, use_expander=False, seed=0,
    )
    for T in (1, 2, 7, 31, 64, 255, 512):
        _check(cfg, T)


@pytest.mark.parametrize("gate_form", ["A", "sum", "tanh"])
def test_decode_equivalence_with_expander(gate_form):
    cfg = GTCausalConfig(
        vocab_size=128, d_model=32, n_layers=2, max_train_len=2048,
        gate_form=gate_form, use_expander=True, expander_mode="hash_back", seed=0,
    )
    for T in (1, 2, 7, 31, 64, 255, 512):
        _check(cfg, T)


@pytest.mark.parametrize("gate_form", ["A", "sum", "tanh"])
def test_decode_equivalence_expander_pow2_skip(gate_form):
    cfg = GTCausalConfig(
        vocab_size=128, d_model=32, n_layers=2, max_train_len=2048,
        gate_form=gate_form, use_expander=True, expander_mode="pow2_skip", seed=0,
    )
    for T in (2, 7, 64, 255, 512):
        _check(cfg, T)
