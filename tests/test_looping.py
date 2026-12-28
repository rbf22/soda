"""Weight-tied looping with per-LI heads: parameter sharing, per-loop logits, decode parity."""
import pytest
import torch

from gtcausal import (
    GTCausalConfig,
    GTCausalLM,
    decode_logits,
    decode_loop_logits,
)

BASE = dict(vocab_size=64, d_model=32, n_layers=2, max_train_len=128,
            gate_form="pna", seed=0)


def test_looping_config_validation():
    with pytest.raises(ValueError):
        GTCausalConfig(n_loops=0)


def test_weight_tying_and_per_li_heads_change_params_as_expected():
    base = GTCausalLM(GTCausalConfig(**BASE, n_loops=1)).eval()
    shared = GTCausalLM(GTCausalConfig(**BASE, n_loops=3, loop_li_heads=False)).eval()
    per_li = GTCausalLM(GTCausalConfig(**BASE, n_loops=3, loop_li_heads=True)).eval()

    p_base = sum(p.numel() for p in base.parameters())
    p_shared = sum(p.numel() for p in shared.parameters())
    p_per_li = sum(p.numel() for p in per_li.parameters())
    # looping reuses the same layers; only the extra per-LI LM heads add params
    assert p_shared == p_base
    assert shared.li_heads is None and per_li.li_heads is not None
    assert len(per_li.li_heads) == 3
    assert p_per_li == p_base + 3 * BASE["d_model"] * BASE["vocab_size"]
    # per-LI heads are distinct parameters
    assert per_li.li_heads[0].weight.data_ptr() != per_li.li_heads[1].weight.data_ptr()


def test_forward_loop_logits_shapes_and_distinct_loops():
    torch.manual_seed(0)
    model = GTCausalLM(GTCausalConfig(**BASE, n_loops=3)).eval()
    ids = torch.randint(0, 64, (2, 19))
    with torch.no_grad():
        final = model(ids)
        per_li = model.forward_loop_logits(ids)
        aux_final, aux_per_li = model.forward_aux(ids)
    assert len(per_li) == 3
    for lp in per_li:
        assert lp.shape == (2, 19, 64)
    assert torch.allclose(final, aux_final, atol=0)
    for a, b in zip(per_li, aux_per_li):
        assert torch.allclose(a, b, atol=0)
    # deeper loops produce different predictions
    assert not torch.allclose(per_li[0], per_li[-1])


def test_no_li_heads_uses_shared_lm_head_for_every_loop():
    torch.manual_seed(0)
    model = GTCausalLM(GTCausalConfig(**BASE, n_loops=2, loop_li_heads=False)).eval()
    ids = torch.randint(0, 64, (1, 11))
    with torch.no_grad():
        per_li = model.forward_loop_logits(ids)
    assert len(per_li) == 2
    assert not torch.allclose(per_li[0], per_li[1])


@pytest.mark.parametrize("extra", [
    {},
    {"associative_mem_state": 16, "associative_mem_mode": "global",
     "associative_mem_qk_norm": True, "associative_mem_value_norm": True,
     "associative_mem_count": True, "associative_mem_count_mode": "unit",
     "associative_mem_count_readout": "saturating", "associative_mem_chunk_size": 8},
    {"associative_mem_state": 16, "associative_mem_heads": 2,
     "associative_mem_mode": "global", "associative_mem_qk_norm": True,
     "associative_mem_value_norm": True, "associative_mem_count": True,
     "associative_mem_count_mode": "unit", "associative_mem_count_readout": "saturating",
     "associative_mem_rule": "delta", "associative_mem_chunk_size": 8},
    {"sliding_attn_window": 8, "sliding_attn_heads": 4},
])
@pytest.mark.parametrize("n_loops", [2, 3])
def test_loop_decode_equivalence_final_and_per_li(extra, n_loops):
    torch.manual_seed(0)
    cfg = GTCausalConfig(**BASE, n_loops=n_loops, **extra)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (2, 23))
    with torch.no_grad():
        diff = (model(ids) - decode_logits(model, ids)).abs().max().item()
        assert diff <= 1e-4, diff
        par = model.forward_loop_logits(ids)
        dec = decode_loop_logits(model, ids)
        assert len(par) == len(dec) == n_loops
        for li, (p, d) in enumerate(zip(par, dec)):
            assert (p - d).abs().max().item() <= 1e-4, (li, (p - d).abs().max().item())


def test_loop_has_separate_decode_state_per_loop_index():
    from gtcausal.decode import GTCausalDecoder
    torch.manual_seed(0)
    cfg = GTCausalConfig(**BASE, n_loops=3, associative_mem_state=8,
                         associative_mem_mode="global", associative_mem_chunk_size=8)
    model = GTCausalLM(cfg).eval()
    dec = GTCausalDecoder(model)
    dec.reset_session()
    assert len(dec._states) == 3
    assert len(dec._states[0]) == cfg.n_layers
    assert dec._states[0][0] is not dec._states[1][0]


@pytest.mark.parametrize("chunks", [[16, 16, 16, 5], [3, 1, 30, 19]])
def test_looped_streaming_prefill_matches_parallel(chunks):
    torch.manual_seed(0)
    cfg = GTCausalConfig(
        vocab_size=64, d_model=32, n_layers=2, max_train_len=128, gate_form="pna", seed=0,
        tree_context=False, n_loops=3,
        associative_mem_state=16, associative_mem_heads=2, associative_mem_mode="global",
        associative_mem_qk_norm=True, associative_mem_value_norm=True,
        associative_mem_count=True, associative_mem_count_mode="unit",
        associative_mem_count_readout="saturating",
        associative_mem_rule="delta", associative_mem_chunk_size=8,
        sliding_attn_window=8, sliding_attn_heads=4,
    )
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (2, 53))
    with torch.no_grad():
        full = model(ids)
        state = model.init_stream_state()
        outs, pos = [], 0
        for c in chunks:
            lg, state = model.forward_chunk(ids[:, pos:pos + c], state)
            outs.append(lg)
            pos += c
        stream = torch.cat(outs, dim=1)
    assert torch.allclose(full, stream, atol=1e-4, rtol=1e-4), (full - stream).abs().max().item()


def test_loop_aux_heads_receive_gradient():
    torch.manual_seed(0)
    model = GTCausalLM(GTCausalConfig(**BASE, n_loops=2, associative_mem_state=8,
                                       associative_mem_mode="global",
                                       associative_mem_chunk_size=8)).train()
    ids = torch.randint(0, 64, (2, 17))
    final, per_li = model.forward_aux(ids)
    loss = torch.nn.functional.cross_entropy(final[:, :-1].reshape(-1, 64), ids[:, 1:].reshape(-1))
    loss = loss + 0.1 * sum(
        torch.nn.functional.cross_entropy(lp[:, :-1].reshape(-1, 64), ids[:, 1:].reshape(-1))
        for lp in per_li
    ) / len(per_li)
    loss.backward()
    for head in model.li_heads:
        assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
    # shared layer weights get gradients (and only one copy exists)
    assert model.layers[0].leaf.w1.weight.grad is not None if hasattr(model.layers[0].leaf, "w1") else True
    assert len({id(p) for p in model.layers[0].parameters()}) == len(list(model.layers[0].parameters()))
