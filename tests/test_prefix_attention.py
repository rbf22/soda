"""Fenwick prefix attention: causality, decode equivalence, and degenerate T=1."""
import pytest
import torch

from gtcausal import GTCausalConfig, GTCausalLM, decode_logits


@pytest.mark.parametrize("gate", ["A", "sum", "sum_rmsnorm"])
def test_prefix_attention_decode_equivalence(gate):
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form=gate,
                         prefix_attention=True, max_train_len=128)
    model = GTCausalLM(cfg).eval()
    for T in (1, 2, 7, 31, 64, 128):
        ids = torch.randint(0, 64, (1, T))
        with torch.no_grad():
            a = model(ids)
            b = decode_logits(model, ids)
        diff = (a - b).abs().max().item()
        assert diff < 1e-4, (gate, T, diff)


def test_prefix_attention_causality():
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form="sum_rmsnorm",
                         prefix_attention=True, max_train_len=128)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (1, 64))
    with torch.no_grad():
        base = model(ids)
        ids2 = ids.clone()
        ids2[0, 20] = (ids2[0, 20] + 1) % 64
        pert = model(ids2)
    assert torch.equal(base[:, :20], pert[:, :20])
    assert not torch.equal(base[:, 20], pert[:, 20])


def test_prefix_attention_t1_finite():
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form="A",
                         prefix_attention=True, max_train_len=128)
    model = GTCausalLM(cfg).eval()
    with torch.no_grad():
        out = model(torch.randint(0, 64, (1, 1)))
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("gate", ["A", "pna"])
def test_block_readout_decode_equivalence(gate):
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form=gate,
                         block_readout=True, associative_mem_state=4,
                         associative_mem_mode="global", max_train_len=128)
    model = GTCausalLM(cfg).eval()
    for T in (1, 2, 7, 31, 64, 128):
        ids = torch.randint(0, 64, (1, T))
        with torch.no_grad():
            a = model(ids)
            b = decode_logits(model, ids)
        diff = (a - b).abs().max().item()
        assert diff < 1e-4, (gate, T, diff)


def test_block_readout_t1_finite():
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form="pna",
                         block_readout=True, max_train_len=128)
    model = GTCausalLM(cfg).eval()
    with torch.no_grad():
        out = model(torch.randint(0, 64, (1, 1)))
    assert torch.isfinite(out).all()
