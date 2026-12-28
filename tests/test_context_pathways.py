"""Context-pathway switches: chunkwise/decayed memory, sliding-window attention, tree removal.

Checks: (1) the chunkwise memory equals the legacy full prefix-sum when there is no decay,
(2) the decayed chunkwise memory equals a naive per-token recurrence, (3) sliding-window
attention equals a dense masked-attention reference and only depends on the last ``window``
tokens, (4) step-by-step decoding matches the parallel forward for every new switch.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from gtcausal import GTCausalConfig, GTCausalLM, decode_logits
from gtcausal.associative_memory import AssociativeMemory
from gtcausal.local_attention import SlidingWindowAttention

MEM = dict(associative_mem_state=16, associative_mem_mode="global", associative_mem_qk_norm=True,
           associative_mem_value_norm=True)


def _mem(heads=1, **kw):
    torch.manual_seed(0)
    return AssociativeMemory(d_model=32, d_state=16, mode="global", heads=heads,
                             qk_norm=True, value_norm=True, eps=1e-2, **kw).eval()


@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("extra", [
    {}, {"normalize": True}, {"hybrid": True},
    {"use_count": True, "count_mode": "unit", "count_readout": "saturating"},
])
@pytest.mark.parametrize("chunk", [8, 16])
def test_chunkwise_equals_legacy_without_decay(heads, extra, chunk):
    legacy = _mem(heads, **extra)
    chunked = _mem(heads, chunk_size=chunk, **extra)
    chunked.load_state_dict(legacy.state_dict())
    u = torch.randn(2, 37, 32)
    with torch.no_grad():
        a = legacy(u)
        b = chunked(u)
    # the normalised readout divides by q.z, so near-zero denominators amplify 1e-6
    # floating-point differences between the two summation orders; scale the tolerance
    tol = 1e-2 if ("normalize" in extra or "hybrid" in extra) else 1e-4
    assert torch.allclose(a, b, atol=tol, rtol=tol), (a - b).abs().max().item()


def test_chunkwise_handles_short_and_uneven_lengths():
    m = _mem(2, chunk_size=16, use_count=True, count_mode="unit", count_readout="identity")
    for T in (1, 3, 15, 16, 17, 33):
        with torch.no_grad():
            y = m(torch.randn(1, T, 32))
        assert y.shape == (1, T, 32) and torch.isfinite(y).all()


@pytest.mark.parametrize("heads", [1, 2])
def test_decayed_chunkwise_equals_naive_recurrence(heads):
    """Raw readout: raw_t = q_t^T S_t with S_t = lam*S_{t-1} + key_t v_t^T, compared token by token."""
    torch.manual_seed(1)
    m = _mem(heads, decay=True, chunk_size=8)
    with torch.no_grad():                       # spread the decays so the test exercises real forgetting
        m.decay_rate.copy_(torch.linspace(-8.0, -1.0, heads))
    u = torch.randn(2, 29, 32)
    q, k, key, v = m._project(u)
    B, T = u.shape[0], u.shape[1]
    H, s = m.n_heads, m.head_dim
    q, key, v = (t.reshape(B, T, H, s) for t in (q, key, v))
    lam = m.decay_lambda()
    with torch.no_grad():
        chunked, final = m._chunked_prefix(q, key, v, lam)
    state = torch.zeros(B, H, s, s)
    naive = []
    for t in range(T):
        naive.append(torch.einsum("bhd,bhde->bhe", q[:, t], state))
        state = state * lam[None, :, None, None] + torch.einsum("bhd,bhe->bhde", key[:, t], v[:, t])
    naive = torch.stack(naive, dim=1)
    assert torch.allclose(chunked, naive, atol=1e-4, rtol=1e-4), (chunked - naive).abs().max().item()
    assert torch.allclose(final, state, atol=1e-4, rtol=1e-4)
    # forgetting is real: the first token's contribution to the last state is scaled by lam^(T-1)
    assert (state * lam[None, :, None, None] ** (T - 1)).abs().max() < state.abs().max()


def test_decay_init_spans_the_requested_half_lives():
    m = _mem(4, decay=True, chunk_size=16, decay_half_life_min=64.0, decay_half_life_max=4096.0)
    lam = m.decay_lambda().detach()
    half_lives = math.log(2.0) / (-torch.log(lam))
    assert torch.allclose(half_lives, torch.logspace(math.log10(64), math.log10(4096), 4), rtol=1e-4)
    assert ((lam > 0) & (lam <= 1)).all()


def test_decay_rejects_legacy_path_and_invalid_shapes():
    with pytest.raises(ValueError):
        GTCausalConfig(associative_mem_state=16, associative_mem_decay=True)
    with pytest.raises(ValueError):
        GTCausalConfig(d_model=30, sliding_attn_window=8, sliding_attn_heads=8)
    with pytest.raises(ValueError):
        GTCausalConfig(sliding_attn_window=-1)


# ---------------------------------------------------------------- sliding-window attention
def _dense_reference(m, x, W):
    B, T, D = x.shape
    pos = torch.arange(T)
    q, k, v = m.qkv_heads(x, pos)
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(m.head_dim)
    mask = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - W)
    scores = scores.masked_fill(~mask[None, None], float("-inf"))
    return torch.einsum("bhqk,bhkd->bhqd", scores.softmax(-1), v).transpose(1, 2).reshape(B, T, D)


@pytest.mark.parametrize("W", [1, 4, 8])
def test_sliding_window_matches_dense_reference(W):
    torch.manual_seed(0)
    m = SlidingWindowAttention(32, 4, window=W, max_len=64).eval()
    x = torch.randn(2, 21, 32)
    with torch.no_grad():
        y = m(x)
        ref = m.proj(_dense_reference(m, x, W))
    assert torch.allclose(y, ref, atol=1e-4, rtol=1e-4), (y - ref).abs().max().item()


def test_sliding_window_only_sees_the_last_window_tokens():
    torch.manual_seed(0)
    W = 8
    m = SlidingWindowAttention(32, 4, window=W, max_len=64).eval()
    x = torch.randn(1, 40, 32)
    p = 20
    with torch.no_grad():
        base = m(x)
        x2 = x.clone()
        x2[0, p] += 3.0
        pert = m(x2)
    diff = (base - pert).abs().amax(dim=-1)[0]          # per-position change
    assert diff[:p].max().item() == 0.0                 # causality
    assert diff[p:p + W].max().item() > 1e-4            # positions p .. p+W-1 see token p
    assert diff[p + W:].max().item() == 0.0             # it has left the window


# ---------------------------------------------------------------- full model: decode == parallel
def _check_decode(cfg, lengths, tol=1e-4):
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, max(lengths)))
    with torch.no_grad():
        for T in lengths:
            diff = (model(ids[:, :T]) - decode_logits(model, ids[:, :T])).abs().max().item()
            assert diff <= tol, f"T={T}: max abs diff {diff}"
        # checkpoint round trip through the new submodules
        other = GTCausalLM(cfg).eval()
        other.load_state_dict(model.state_dict())
        assert torch.equal(model(ids[:, :7]), other(ids[:, :7]))


BASE = dict(vocab_size=64, d_model=32, n_layers=2, max_train_len=128, gate_form="pna", seed=0)
LARGE = dict(associative_mem_state=32, associative_mem_heads=4, associative_mem_mode="global",
             associative_mem_qk_norm=True, associative_mem_value_norm=True, associative_mem_count=True,
             associative_mem_count_mode="unit", associative_mem_count_readout="saturating",
             associative_mem_decay=True, associative_mem_chunk_size=8)
SMALL = dict(associative_mem_state=16, associative_mem_mode="global", associative_mem_qk_norm=True,
             associative_mem_value_norm=True, associative_mem_count=True, associative_mem_count_mode="unit",
             associative_mem_count_readout="saturating")


@pytest.mark.parametrize("name,extra", [
    ("tree_off_small_mem", dict(SMALL, tree_context=False)),
    ("tree_off_chunk_mem", dict(SMALL, tree_context=False, associative_mem_chunk_size=8)),
    ("tree_large_mem_decay", LARGE),
    ("tree_off_large_mem_decay", dict(LARGE, tree_context=False)),
    ("tree_sliding", dict(sliding_attn_window=8, sliding_attn_heads=4)),
    ("tree_off_sliding_mem", dict(SMALL, tree_context=False, sliding_attn_window=8, sliding_attn_heads=4)),
    ("all_pathways", dict(LARGE, sliding_attn_window=8, sliding_attn_heads=4)),
])
def test_decode_equivalence_with_new_switches(name, extra):
    _check_decode(GTCausalConfig(**BASE, **extra), lengths=[1, 2, 7, 8, 9, 23, 40])


def test_removing_the_tree_keeps_parameter_shapes_and_changes_outputs():
    full = GTCausalLM(GTCausalConfig(**BASE, **SMALL)).eval()
    off = GTCausalLM(GTCausalConfig(**BASE, **SMALL, tree_context=False)).eval()
    assert [p.shape for p in full.parameters()] == [p.shape for p in off.parameters()]
    off.load_state_dict(full.state_dict())
    ids = torch.randint(0, 64, (2, 33))
    with torch.no_grad():
        assert not torch.allclose(full(ids), off(ids))


# ---------------------------------------------------------------- streaming chunk prefill
STREAM_BASE = dict(vocab_size=64, d_model=32, n_layers=2, max_train_len=128, gate_form="pna",
                   seed=0, tree_context=False)
STREAM_MEM = dict(associative_mem_state=32, associative_mem_heads=4, associative_mem_mode="global",
                  associative_mem_qk_norm=True, associative_mem_value_norm=True,
                  associative_mem_count=True, associative_mem_count_mode="unit",
                  associative_mem_count_readout="saturating", associative_mem_decay=True,
                  associative_mem_chunk_size=8)
STREAM_SLIDE = dict(sliding_attn_window=8, sliding_attn_heads=4)


@pytest.mark.parametrize("extra", [
    STREAM_MEM,
    STREAM_SLIDE,
    dict(STREAM_MEM, **STREAM_SLIDE),
    dict(STREAM_MEM, associative_mem_count_mode="learned_softplus",
         associative_mem_count_readout="log1p"),
])
@pytest.mark.parametrize("chunks", [[16, 16, 16, 5], [3, 1, 30, 19], [53]])
def test_streaming_prefill_matches_parallel(extra, chunks):
    torch.manual_seed(0)
    model = GTCausalLM(GTCausalConfig(**STREAM_BASE, **extra)).eval()
    ids = torch.randint(0, 64, (2, 53))
    with torch.no_grad():
        full = model(ids)
        state = model.init_stream_state()
        outs, pos = [], 0
        for c in chunks:
            lg, state = model.forward_chunk(ids[:, pos:pos + c], state)
            outs.append(lg)
            pos += c
        assert state["position"] == 53
        stream = torch.cat(outs, dim=1)
    assert torch.allclose(full, stream, atol=1e-4, rtol=1e-4), (full - stream).abs().max().item()


def test_streaming_works_beyond_max_train_len():
    cfg = GTCausalConfig(**{**STREAM_BASE, "max_train_len": 64}, **STREAM_MEM, **STREAM_SLIDE)
    torch.manual_seed(0)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (2, 100))
    with torch.no_grad():
        full = model(ids)                      # parallel forward pads to 128 internally
        state = model.init_stream_state()
        outs, pos = [], 0
        for c in [32, 32, 36]:
            lg, state = model.forward_chunk(ids[:, pos:pos + c], state)
            outs.append(lg)
            pos += c
        stream = torch.cat(outs, dim=1)
    assert torch.allclose(full, stream, atol=1e-4, rtol=1e-4), (full - stream).abs().max().item()


@pytest.mark.parametrize("window", [None, 8])
def test_transformer_streaming_matches_parallel(window):
    from baselines import TransformerLM
    torch.manual_seed(0)
    model = TransformerLM(64, 32, 2, 4, 128, window=window).eval()
    ids = torch.randint(0, 64, (2, 53))
    with torch.no_grad():
        full = model(ids)
        for chunks in ([16, 16, 16, 5], [3, 1, 30, 19]):
            state = model.init_stream_state()
            outs, pos = [], 0
            for c in chunks:
                lg, state = model.forward_chunk(ids[:, pos:pos + c], state)
                outs.append(lg)
                pos += c
            stream = torch.cat(outs, dim=1)
            assert torch.allclose(full, stream, atol=1e-4, rtol=1e-4), (full - stream).abs().max().item()


def test_streaming_rejects_unstreamable_configs():
    tree_on = GTCausalLM(GTCausalConfig(**{**STREAM_BASE, "tree_context": True})).eval()
    with pytest.raises(NotImplementedError):
        tree_on.forward_chunk(torch.zeros(1, 4, dtype=torch.long))
    legacy_mem = GTCausalLM(GTCausalConfig(
        **STREAM_BASE, associative_mem_state=16, associative_mem_mode="global")).eval()
    with pytest.raises(NotImplementedError):
        legacy_mem.forward_chunk(torch.zeros(1, 4, dtype=torch.long))
