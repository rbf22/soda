"""Matrix-valued Fenwick associative memory: exact recall, decode parity, causality, state size."""
import pytest
import torch

from gtcausal import GTCausalConfig, GTCausalLM, decode_logits
from gtcausal.associative_memory import AssociativeMemory


def test_exact_associative_recall():
    mem = AssociativeMemory(4, 4, mode="fenwick")
    with torch.no_grad():
        mem.o_proj.weight.copy_(torch.eye(4))
    keys = torch.eye(4)[:3]
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]])
    stack = []
    for k, v in zip(keys, values):
        mem.push(stack, (k.unsqueeze(-1) * v.unsqueeze(-2)).unsqueeze(0))
    for k, v in zip(keys, values):
        out = mem.query(k.unsqueeze(0), stack)
        assert torch.allclose(out[0], v, atol=1e-6), (out, v)


@pytest.mark.parametrize("mode", ["fenwick", "global"])
@pytest.mark.parametrize("gate", ["A", "sum_rmsnorm"])
def test_associative_memory_decode_equivalence(mode, gate):
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form=gate,
                         associative_mem_state=8, associative_mem_mode=mode, max_train_len=128)
    model = GTCausalLM(cfg).eval()
    for T in (1, 2, 7, 31, 64, 128):
        ids = torch.randint(0, 64, (1, T))
        with torch.no_grad():
            a = model(ids)
            b = decode_logits(model, ids)
        diff = (a - b).abs().max().item()
        assert diff < 1e-4, (mode, gate, T, diff)


def test_associative_memory_causality():
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form="sum_rmsnorm",
                         associative_mem_state=8, max_train_len=128)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (1, 64))
    with torch.no_grad():
        base = model(ids)
        ids2 = ids.clone()
        ids2[0, 20] = (ids2[0, 20] + 1) % 64
        pert = model(ids2)
    assert torch.equal(base[:, :20], pert[:, :20])
    assert not torch.equal(base[:, 20], pert[:, 20])


def test_associative_memory_state_is_logarithmic():
    mem = AssociativeMemory(4, 4)
    stack = []
    for t in range(1, 1025):
        mem.push(stack, torch.randn(1, 4, 4))
        assert len(stack) == bin(t).count("1")
        assert len(stack) <= t.bit_length()
