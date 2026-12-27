"""K-channel tree nodes: decode equivalence, causality, degenerate T=1, config checks."""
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
    assert diff <= tol, f"T={T} gate={cfg.gate_form} K={cfg.node_channels}: max abs diff {diff}"


def test_node_channels_config_validation():
    with pytest.raises(ValueError):
        GTCausalConfig(node_channels=0)


@pytest.mark.parametrize("gate", ["A", "sum", "pna"])
@pytest.mark.parametrize("K", [2, 4])
def test_node_channels_decode_equivalence(gate, K):
    cfg = GTCausalConfig(
        vocab_size=64, d_model=16, n_layers=1, gate_form=gate,
        node_channels=K, max_train_len=128,
    )
    for T in (1, 2, 7, 31, 64, 128):
        _check(cfg, T)


@pytest.mark.parametrize("gate", ["A", "pna"])
def test_node_channels_block_readout_decode_equivalence(gate):
    cfg = GTCausalConfig(
        vocab_size=64, d_model=16, n_layers=1, gate_form=gate,
        node_channels=4, block_readout=True, associative_mem_state=4,
        associative_mem_mode="global", max_train_len=128,
    )
    for T in (1, 2, 7, 31, 64, 128):
        _check(cfg, T)


def test_node_channels_with_assoc_heads_decode_equivalence():
    cfg = GTCausalConfig(
        vocab_size=64, d_model=16, n_layers=1, gate_form="pna",
        node_channels=4, associative_mem_state=16, associative_mem_heads=4,
        associative_mem_mode="global", associative_mem_qk_norm=True,
        associative_mem_value_norm=True, associative_mem_count=True,
        associative_mem_count_mode="unit", associative_mem_count_readout="saturating",
        max_train_len=128,
    )
    for T in (1, 2, 7, 31, 64):
        _check(cfg, T)


def test_node_channels_causality():
    cfg = GTCausalConfig(
        vocab_size=64, d_model=16, n_layers=1, gate_form="pna",
        node_channels=4, max_train_len=128,
    )
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (1, 64))
    with torch.no_grad():
        base = model(ids)
        ids2 = ids.clone()
        ids2[0, 20] = (ids2[0, 20] + 1) % 64
        pert = model(ids2)
    assert torch.equal(base[:, :20], pert[:, :20])
    assert not torch.equal(base[:, 20], pert[:, 20])


def test_node_channels_t1_finite():
    cfg = GTCausalConfig(
        vocab_size=64, d_model=16, n_layers=1, gate_form="pna",
        node_channels=4, max_train_len=128,
    )
    model = GTCausalLM(cfg).eval()
    with torch.no_grad():
        out = model(torch.randint(0, 64, (1, 1)))
    assert torch.isfinite(out).all()


def test_node_channels_changes_params():
    base = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form="pna",
                          node_channels=1, max_train_len=128)
    k4 = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form="pna",
                        node_channels=4, max_train_len=128)
    p1 = sum(p.numel() for p in GTCausalLM(base).parameters())
    p4 = sum(p.numel() for p in GTCausalLM(k4).parameters())
    assert p4 > p1
