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


def test_normalized_exact_recall():
    mem = AssociativeMemory(4, 4, normalize=True)
    with torch.no_grad():
        mem.o_proj.weight.copy_(torch.eye(4))
    keys = torch.eye(4)[:3]
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]])
    stack = []
    for k, v in zip(keys, values):
        M = (k.unsqueeze(-1) * v.unsqueeze(-2)).unsqueeze(0)
        mem.push(stack, M, z=k.unsqueeze(0))
    for k, v in zip(keys, values):
        out = mem.query(k.unsqueeze(0), stack)
        assert torch.allclose(out[0], v, atol=1e-6), (out, v)


def test_exact_count_register_and_readout():
    mem = AssociativeMemory(4, 4, use_count=True, count_readout="identity")
    with torch.no_grad():
        # output[0] = count feature, other outputs zero
        mem.o_proj.weight.zero_()
        mem.o_proj.weight[0, -1] = 1.0
    stack = []
    for c in (1.0, 2.0, 3.0):
        mem.push(stack, torch.zeros(1, 4, 4), c=torch.tensor([[c]]))
    total = sum(block[3] for block in stack)
    assert torch.allclose(total, torch.tensor([[6.0]]))
    out = mem.query(torch.zeros(1, 4), stack)
    assert torch.allclose(out[0, 0], torch.tensor(6.0))


def test_saturating_count_readout_is_bounded():
    from gtcausal.associative_memory import _count_feature
    c = torch.tensor([[0.0], [1.0], [1000.0]])
    bounded = _count_feature(c, "saturating")
    assert ((bounded >= 0) & (bounded <= 1)).all()


@pytest.mark.parametrize("mode", ["fenwick", "global"])
@pytest.mark.parametrize("gate", ["A", "sum_rmsnorm"])
def test_product_monoid_decode_equivalence(mode, gate):
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form=gate,
                         associative_mem_state=8, associative_mem_mode=mode,
                         associative_mem_normalize=True, associative_mem_count=True,
                         max_train_len=128)
    model = GTCausalLM(cfg).eval()
    for T in (1, 2, 7, 31, 64, 128):
        ids = torch.randint(0, 64, (1, T))
        with torch.no_grad():
            a = model(ids)
            b = decode_logits(model, ids)
        diff = (a - b).abs().max().item()
        assert diff < 1e-4, (mode, gate, T, diff)


def test_count_bias_decode_parity_and_exact_unit_count():
    cfg = GTCausalConfig(vocab_size=32, d_model=8, n_layers=1, gate_form="sum_rmsnorm",
                         associative_mem_state=4, associative_mem_count=True,
                         associative_mem_count_mode="unit", associative_mem_count_readout="identity",
                         max_train_len=32)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (1, 13))
    with torch.no_grad():
        parallel = model(ids)
        incremental = decode_logits(model, ids)
    assert torch.allclose(parallel, incremental, atol=1e-4)

    mem = model.layers[0].assoc_mem
    stack = []
    for _ in range(13):
        mem.push(stack, torch.zeros(1, 4, 4), c=torch.ones(1, 1))
    total = sum(block[3] for block in stack)
    assert torch.allclose(total, torch.tensor([[13.0]]))
    assert mem.c_proj is None  # unit mode has no learned count projection


def test_unit_count_forward_is_exact_and_padding_is_zero():
    mem = AssociativeMemory(8, 4, use_count=True, count_mode="unit", count_readout="identity")
    with torch.no_grad():
        mem.k_proj.weight.zero_()
        mem.v_proj.weight.zero_()
        mem.q_proj.weight.zero_()
        mem.o_proj.weight.zero_()
        mem.o_proj.weight[0, -1] = 1.0
    u = torch.randn(1, 13, 8)
    out = mem(u)
    assert torch.allclose(out[0, :, 0], torch.arange(13, dtype=out.dtype), atol=1e-6)


def test_learned_count_bias_decode_parity():
    cfg = GTCausalConfig(vocab_size=32, d_model=8, n_layers=1, gate_form="sum_rmsnorm",
                         associative_mem_state=4, associative_mem_count=True,
                         associative_mem_count_init_bias=-4.0, associative_mem_count_readout="saturating",
                         max_train_len=32)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (1, 13))
    with torch.no_grad():
        parallel = model(ids)
        incremental = decode_logits(model, ids)
    assert torch.allclose(parallel, incremental, atol=1e-4)


@pytest.mark.parametrize("key_feature", ["relu", "softplus"])
def test_nonnegative_key_feature_decode_parity(key_feature):
    cfg = GTCausalConfig(vocab_size=32, d_model=8, n_layers=1, gate_form="sum_rmsnorm",
                         associative_mem_state=4, associative_mem_normalize=True,
                         associative_mem_key_feature=key_feature, max_train_len=32)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (1, 13))
    with torch.no_grad():
        parallel = model(ids)
        incremental = decode_logits(model, ids)
    assert torch.allclose(parallel, incremental, atol=1e-4)


def test_raw_plus_normalized_hybrid_decode_parity():
    cfg = GTCausalConfig(vocab_size=32, d_model=8, n_layers=1, gate_form="sum_rmsnorm",
                         associative_mem_state=4, associative_mem_hybrid=True, max_train_len=32)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (1, 13))
    with torch.no_grad():
        parallel = model(ids)
        incremental = decode_logits(model, ids)
    assert torch.allclose(parallel, incremental, atol=1e-4)


def test_product_state_addition_is_associative():
    mem = AssociativeMemory(4, 4, normalize=True, use_count=True)
    Ms = [torch.randn(1, 4, 4) for _ in range(7)]
    zs = [torch.randn(1, 4) for _ in range(7)]
    cs = [torch.rand(1, 1) for _ in range(7)]
    stack = []
    for M, z, c in zip(Ms, zs, cs):
        mem.push(stack, M, z, c)
    sum_M = sum(block[1] for block in stack)
    sum_z = sum(block[2] for block in stack)
    sum_c = sum(block[3] for block in stack)
    # The Fenwick binary-counter carry sums blocks in a different order than the direct list
    # sum, so float32 reordering error (~1e-7) can exceed allclose's default atol=1e-8 when a
    # random component cancels near zero. Use a tolerance that admits the reordering error.
    assert torch.allclose(sum_M, sum(Ms), atol=1e-5)
    assert torch.allclose(sum_z, sum(zs), atol=1e-5)
    assert torch.allclose(sum_c, sum(cs), atol=1e-5)


@pytest.mark.parametrize("kw", [
    {"associative_mem_qk_norm": True},
    {"associative_mem_value_norm": True},
    {"associative_mem_input_norm": True},
    {"associative_mem_qk_norm": True, "associative_mem_value_norm": True, "associative_mem_input_norm": True},
])
def test_qk_norm_decode_parity(kw):
    cfg = GTCausalConfig(vocab_size=32, d_model=8, n_layers=1, gate_form="pna",
                         associative_mem_state=4, max_train_len=32, **kw)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (1, 13))
    with torch.no_grad():
        parallel = model(ids)
        incremental = decode_logits(model, ids)
    assert torch.allclose(parallel, incremental, atol=1e-4)


def test_qk_norm_bounds_key_norms():
    mem = AssociativeMemory(8, 4, qk_norm=True, value_norm=True)
    u = torch.randn(1, 13, 8)
    with torch.no_grad():
        q, k, key, v = mem._project(u)
    # unit-RMS keys/queries/values (RMSNorm => mean square == 1 up to eps)
    assert torch.allclose(k.pow(2).mean(-1), torch.ones(1, 13), atol=1e-2)
    assert torch.allclose(q.pow(2).mean(-1), torch.ones(1, 13), atol=1e-2)
    assert torch.allclose(v.pow(2).mean(-1), torch.ones(1, 13), atol=1e-2)


@pytest.mark.parametrize("mode", ["fenwick", "global"])
@pytest.mark.parametrize("heads", [2, 4])
def test_multihead_assoc_decode_equivalence(mode, heads):
    cfg = GTCausalConfig(
        vocab_size=32, d_model=8, n_layers=1, gate_form="pna",
        associative_mem_state=8, associative_mem_heads=heads,
        associative_mem_mode=mode, associative_mem_normalize=True,
        associative_mem_count=True, associative_mem_count_mode="unit",
        associative_mem_count_readout="saturating",
        associative_mem_qk_norm=True, associative_mem_value_norm=True,
        max_train_len=64,
    )
    model = GTCausalLM(cfg).eval()
    for T in (1, 2, 7, 31, 64):
        ids = torch.randint(0, 32, (1, T))
        with torch.no_grad():
            a = model(ids)
            b = decode_logits(model, ids)
        diff = (a - b).abs().max().item()
        assert diff < 1e-4, (mode, heads, T, diff)


def test_multihead_assoc_invalid_heads():
    with pytest.raises(ValueError):
        AssociativeMemory(4, 8, heads=3)
    with pytest.raises(ValueError):
        GTCausalConfig(associative_mem_state=8, associative_mem_heads=3)


def test_multihead_assoc_unit_count_forward_exact():
    mem = AssociativeMemory(8, 8, use_count=True, count_mode="unit",
                            count_readout="identity", heads=4)
    with torch.no_grad():
        mem.k_proj.weight.zero_()
        mem.v_proj.weight.zero_()
        mem.q_proj.weight.zero_()
        mem.o_proj.weight.zero_()
        mem.o_proj.weight[0, -1] = 1.0
    u = torch.randn(1, 13, 8)
    out = mem(u)
    assert torch.allclose(out[0, :, 0], torch.arange(13, dtype=out.dtype), atol=1e-6)


def test_multihead_assoc_qk_norm_bounds_per_head():
    torch.manual_seed(0)
    mem = AssociativeMemory(8, 8, qk_norm=True, value_norm=True, heads=4)
    u = torch.randn(1, 13, 8)
    with torch.no_grad():
        q, k, key, v = mem._project(u)
    assert k.shape == (1, 13, 4, 2)
    # head_dim=2 has high variance in row norm; eps=1e-5 loosens tiny rows further
    assert torch.allclose(k.pow(2).mean(-1), torch.ones(1, 13, 4), atol=1e-1)
    assert torch.allclose(q.pow(2).mean(-1), torch.ones(1, 13, 4), atol=1e-1)
    assert torch.allclose(v.pow(2).mean(-1), torch.ones(1, 13, 4), atol=1e-1)
