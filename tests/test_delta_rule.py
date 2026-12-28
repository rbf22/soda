"""RWKV-7 delta-rule associative memory (A_t != I) on the Fenwick stack / chunked form.

Checks: (1) the chunked forward matches a naive sequential delta-rule recurrence,
(2) the Fenwick-stack (chunk_size=0) parallel forward matches the chunked form,
(3) step-by-step decode matches the parallel forward in both modes,
(4) streaming prefill matches parallel, (5) repeated-key counting saturates under the
delta rule (unlike the exact additive count register), and (6) config validation.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from gtcausal import GTCausalConfig, GTCausalLM, decode_logits
from gtcausal.associative_memory import AssociativeMemory


def _mem(heads=1, **kw):
    torch.manual_seed(0)
    kw.setdefault("qk_norm", True)
    kw.setdefault("value_norm", True)
    return AssociativeMemory(d_model=16, d_state=8, mode="global", heads=heads,
                             eps=1e-2, rule="delta", **kw).eval()


def test_delta_o_proj_init_scaled_by_sqrt_head_dim():
    """Delta readout is smaller than additive by sqrt(head_dim); init must compensate."""
    def build(rule):
        torch.manual_seed(0)
        return GTCausalLM(GTCausalConfig(
            vocab_size=64, d_model=32, n_layers=2, max_train_len=64,
            gate_form="pna", associative_mem_state=16, associative_mem_heads=2,
            associative_mem_mode="global", associative_mem_chunk_size=8,
            associative_mem_count=True, associative_mem_count_mode="unit",
            associative_mem_rule=rule,
        ))
    additive = build("additive")
    delta = build("delta")
    for la, ld in zip(additive.layers, delta.layers):
        aw = la.assoc_mem.o_proj.weight
        dw = ld.assoc_mem.o_proj.weight
        ow = ld.assoc_mem.output_width
        a_std = aw.std().item()
        d_std = dw[:, :ow].std().item()
        assert abs(a_std - 0.02) < 0.004
        expected = 0.02 * math.sqrt(ld.assoc_mem.head_dim)
        assert abs(d_std / expected - 1.0) < 0.15, (a_std, d_std, expected)
        # the exact count-register column stays at the normal scale
        assert abs(dw[:, ow:].std().item() / 0.02 - 1.0) < 0.5
        assert abs(aw.std().item() - 0.02) < 0.004


def test_delta_config_validation():
    with pytest.raises(ValueError):
        GTCausalConfig(associative_mem_rule="nope", associative_mem_state=8)
    with pytest.raises(ValueError):
        GTCausalConfig(associative_mem_rule="delta", associative_mem_state=0)
    with pytest.raises(ValueError):
        GTCausalConfig(associative_mem_rule="delta", associative_mem_state=8,
                       associative_mem_decay=True, associative_mem_chunk_size=8)
    with pytest.raises(ValueError):
        AssociativeMemory(8, 8, rule="delta", decay=True, chunk_size=4)


@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("collect_z", [False, True])
def test_delta_chunked_equals_naive_rwkv7_recurrence(heads, collect_z):
    m = _mem(heads, chunk_size=8, normalize=collect_z, hybrid=False)
    with torch.no_grad():
        # spread the decays and make the update gate active so the delta term matters
        m.w_bias.copy_(torch.linspace(-6.0, -1.0, m.d_state))
        m.a_bias.fill_(0.5)
    u = torch.randn(2, 23, 16)
    with torch.no_grad():
        q, k, v, w, a = m._project_delta(u)
        B, T, H, s = q.shape
        v_ext = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1) if collect_z else v
        raw, final = m._chunked_delta_prefix(q, k, v_ext, w, a)

    # naive sequential recurrence in RWKV-7's (value, key) orientation:
    #   S <- S A_t + b_t,  A_t = diag(w_t) - (a_t * k_t) k_t^T,  b_t = v_t k_t^T
    wdim = v_ext.shape[-1]
    S = torch.zeros(B, H, wdim, s)
    naive = []
    for t in range(T):
        qt = q[:, t]
        naive.append(torch.einsum("bhwk,bhk->bhw", S, qt))
        kt = k[:, t]
        at = a[:, t]
        wt = w[:, t]
        A = torch.diag_embed(wt) - (at * kt).unsqueeze(-1) * kt.unsqueeze(-2)
        b = v_ext[:, t].unsqueeze(-1) * kt.unsqueeze(-2)
        S = torch.einsum("bhwk,bhkl->bhwl", S, A) + b
    naive = torch.stack(naive, dim=1)
    assert torch.allclose(raw, naive, atol=1e-4, rtol=1e-4), (raw - naive).abs().max().item()
    assert torch.allclose(final, S.transpose(-1, -2), atol=1e-4, rtol=1e-4)


def test_delta_fenwick_stack_parallel_equals_chunked():
    chunked = _mem(2, chunk_size=8, use_count=True, count_mode="unit",
                   count_readout="saturating", normalize=True)
    stack = _mem(2, chunk_size=0, use_count=True, count_mode="unit",
                 count_readout="saturating", normalize=True)
    stack.load_state_dict(chunked.state_dict())
    u = torch.randn(2, 37, 16)
    with torch.no_grad():
        a = chunked(u)
        b = stack(u)
    assert torch.allclose(a, b, atol=2e-3, rtol=2e-3), (a - b).abs().max().item()


def test_delta_key_norm_decay_and_gate_ranges():
    m = _mem(2)
    u = torch.randn(2, 11, 16)
    with torch.no_grad():
        q, k, v, w, a = m._project_delta(u)
    assert k.shape == (2, 11, 2, 4)
    assert torch.allclose(k.norm(dim=-1), torch.ones_like(k[..., 0]), atol=1e-4)
    assert ((w > 0) & (w < 1)).all()
    assert ((a > 0) & (a < 1)).all()


def test_delta_repeated_key_saturates_unlike_additive_count():
    """The delta rule overwrites (state saturates) where additive memory accumulates."""
    mem = AssociativeMemory(4, 4, rule="delta")
    key = torch.zeros(1, 1, 4)
    key[..., 0] = 1.0                      # unit-norm key e0
    val = torch.zeros(1, 1, 4)
    val[..., 1] = 1.0                      # value e1
    w = torch.ones(1, 1, 4)
    a = torch.full((1, 1, 4), 0.5)
    P, Q = mem.delta_leaf(key, val, w, a)
    T = torch.zeros(1, 1, 4, 4)
    for _ in range(50):
        T = torch.einsum("bhde,bhew->bhdw", P, T) + Q
    # additive state would be 50; delta rule state T[0,1] saturates at 1/(1-a)=2
    assert 1.9 < T[0, 0, 0, 1].item() < 2.1
    additive = 50 * Q[0, 0, 0, 1].item()
    assert additive == 50.0


@pytest.mark.parametrize("heads,chunk_size,extra", [
    (1, 0, {}),
    (1, 8, {}),
    (2, 0, {"associative_mem_normalize": True}),
    (2, 8, {"associative_mem_normalize": True, "associative_mem_count": True,
            "associative_mem_count_mode": "unit", "associative_mem_count_readout": "saturating"}),
    (2, 8, {"tree_context": False, "associative_mem_count": True,
            "associative_mem_count_mode": "learned_softplus"}),
])
def test_delta_decode_equivalence(heads, chunk_size, extra):
    torch.manual_seed(0)
    cfg = GTCausalConfig(
        vocab_size=64, d_model=32, n_layers=2, max_train_len=128, gate_form="pna", seed=0,
        associative_mem_state=16, associative_mem_heads=heads, associative_mem_mode="global",
        associative_mem_qk_norm=True, associative_mem_value_norm=True,
        associative_mem_rule="delta", associative_mem_chunk_size=chunk_size,
        **extra,
    )
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (2, 31))
    with torch.no_grad():
        for T in (1, 2, 7, 8, 9, 23, 31):
            diff = (model(ids[:, :T]) - decode_logits(model, ids[:, :T])).abs().max().item()
            assert diff <= 1e-4, f"T={T}: max abs diff {diff}"


@pytest.mark.parametrize("chunks", [[16, 16, 16, 5], [3, 1, 30, 19], [53]])
def test_delta_streaming_prefill_matches_parallel(chunks):
    torch.manual_seed(0)
    cfg = GTCausalConfig(
        vocab_size=64, d_model=32, n_layers=2, max_train_len=128, gate_form="pna", seed=0,
        tree_context=False,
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


def test_delta_gradients_flow_and_params_exist():
    torch.manual_seed(0)
    model = GTCausalLM(GTCausalConfig(
        vocab_size=32, d_model=16, n_layers=1, gate_form="pna", max_train_len=64,
        associative_mem_state=8, associative_mem_heads=2, associative_mem_mode="global",
        associative_mem_qk_norm=True, associative_mem_value_norm=True,
        associative_mem_count=True, associative_mem_count_mode="unit",
        associative_mem_rule="delta", associative_mem_chunk_size=8,
    ))
    am = model.layers[0].assoc_mem
    assert am.w_proj is not None and am.a_proj is not None
    assert am.w_bias.shape == (8,) and am.a_bias.dim() == 0
    ids = torch.randint(0, 32, (2, 17))
    logits = model(ids)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 32), ids[:, 1:].reshape(-1))
    loss.backward()
    for name in ("w_proj", "a_proj", "k_proj", "v_proj", "q_proj"):
        g = getattr(am, name).weight.grad
        assert g is not None and torch.isfinite(g).all(), name
    for name in ("w_bias", "a_bias"):
        g = getattr(am, name).grad
        assert g is not None and torch.isfinite(g).all(), name

@pytest.mark.parametrize("collect_z,extra", [
    (False, {}),
    (True, {"normalize": True, "use_count": True, "count_mode": "unit",
            "count_readout": "saturating"}),
    (False, {"use_count": True, "count_mode": "learned_softplus",
            "count_readout": "log1p"}),
])
def test_delta_chunk_size_invariance_and_streaming(collect_z, extra):
    """Different internal chunk sizes must be equivalent (incl. ragged final chunk)."""
    m = _mem(2, chunk_size=8, **extra)
    with torch.no_grad():
        m.w_bias.copy_(torch.linspace(-6.0, -1.0, m.d_state))
        m.a_bias.fill_(0.5)
    u = torch.randn(2, 37, 16)
    outs = {}
    with torch.no_grad():
        for c in (1, 2, 3, 5, 8, 16, 32, 64, 128, 256, 512, 1024):
            m.chunk_size = c
            outs[c] = m(u)
            out_chunk, state = m.forward_chunk(u[:, :13], None)
            out_chunk2, _ = m.forward_chunk(u[:, 13:], state)
            stream = torch.cat([out_chunk, out_chunk2], dim=1)
            assert torch.allclose(stream, outs[c], atol=2e-3, rtol=2e-3), (c, (stream - outs[c]).abs().max().item())
    ref = outs[8]
    for c, y in outs.items():
        assert torch.allclose(y, ref, atol=2e-3, rtol=2e-3), (c, (y - ref).abs().max().item())


@pytest.mark.parametrize("dtype,tol", [(torch.bfloat16, 0.15), (torch.float16, 0.05)])
def test_delta_low_precision_forward_decode_finite_and_close(dtype, tol):
    """Delta scan/decode remain stable in bf16/fp16 (T4 smokes were fp32)."""
    torch.manual_seed(0)
    cfg = GTCausalConfig(
        vocab_size=64, d_model=32, n_layers=2, max_train_len=128, gate_form="pna", seed=0,
        tree_context=False, associative_mem_state=16, associative_mem_heads=2,
        associative_mem_mode="global", associative_mem_qk_norm=True,
        associative_mem_value_norm=True, associative_mem_count=True,
        associative_mem_count_mode="unit", associative_mem_count_readout="saturating",
        associative_mem_rule="delta", associative_mem_chunk_size=8,
    )
    ref_model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (2, 31))
    with torch.no_grad():
        ref = ref_model(ids)
    model = GTCausalLM(cfg).to(dtype).eval()
    model.load_state_dict(ref_model.state_dict())
    with torch.no_grad():
        out = model(ids)
        dec = decode_logits(model, ids)
    assert torch.isfinite(out).all() and torch.isfinite(dec).all()
    assert (out.float() - ref).abs().max().item() < tol
    assert (out - dec).abs().max().item() < tol


def test_delta_extreme_decay_adaptive_subchunk_matches_naive():
    """Very fast per-channel decay triggers internal sub-chunking; still exact/finite."""
    torch.manual_seed(0)
    m = AssociativeMemory(16, 8, rule="delta", chunk_size=256, mode="global",
                          heads=2, qk_norm=True, value_norm=True).eval()
    q = torch.randn(2, 64, 2, 4)
    k = F.normalize(torch.randn(2, 64, 2, 4), p=2, dim=-1)
    v = torch.randn(2, 64, 2, 4)
    w = torch.full((2, 64, 2, 4), 1e-3)
    a = torch.full((2, 64, 2, 4), 0.5)
    with torch.no_grad():
        raw, fin = m._chunked_delta_prefix(q, k, v, w, a)
        B, T, H, s = q.shape
        state = torch.zeros(B, H, s, 4)
        outs = []
        for t in range(T):
            outs.append(torch.einsum("bhd,bhdw->bhw", q[:, t], state))
            ak = a[:, t] * k[:, t]
            row = torch.einsum("bhd,bhdw->bhw", ak, state)
            state = (w[:, t].unsqueeze(-1) * state
                     + k[:, t].unsqueeze(-1) * (v[:, t] - row).unsqueeze(-2))
        ref = torch.stack(outs, dim=1)
    assert torch.isfinite(raw).all() and torch.isfinite(fin).all()
    assert (raw - ref).abs().max().item() < 1e-4


def test_delta_low_precision_long_repeated_key_no_overflow():
    """Repeated-key delta updates stay bounded/finite in fp16 over long sequences."""
    mem = AssociativeMemory(4, 4, rule="delta").to(torch.float16).eval()
    T = 512
    k = torch.zeros(1, T, 1, 4, dtype=torch.float16)
    k[..., 0] = 1.0
    v = torch.zeros(1, T, 1, 4, dtype=torch.float16)
    v[..., 1] = 1.0
    w = torch.ones(1, T, 1, 4, dtype=torch.float16)
    a = torch.full((1, T, 1, 4), 0.5, dtype=torch.float16)
    with torch.no_grad():
        P, Q = mem.delta_leaf(k, v, w, a)
        state = torch.zeros(1, 1, 4, 4, dtype=torch.float16)
        for t in range(T):
            state = torch.einsum("bhde,bhew->bhdw", P[:, t], state) + Q[:, t]
    assert torch.isfinite(state).all()
    assert state[0, 0, 0, 1].float().item() < 3.0


def test_delta_full_forward_matches_naive_chunked_recurrence():
    """End-to-end forward (with input norm, normalization, count) equals a direct recurrence."""
    m = _mem(2, chunk_size=5, normalize=True, use_count=True, count_mode="unit",
             count_readout="saturating", input_norm=True)
    with torch.no_grad():
        m.w_bias.copy_(torch.linspace(-5.0, -1.0, m.d_state))
        m.a_bias.fill_(0.3)
    u = torch.randn(2, 17, 16)
    with torch.no_grad():
        got = m(u)
        uu = m.input_norm_layer(u) if m.input_norm else u
        q, k, v, w, a = m._project_delta(uu)
        B, T, H, s = q.shape
        vv = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)
        state = torch.zeros(B, H, s, vv.shape[-1])
        raws, zraws = [], []
        for t in range(T):
            raws.append(torch.einsum("bhd,bhdw->bhw", q[:, t], state))
            zraws.append(raws[-1][..., -1:])
            ak = a[:, t] * k[:, t]
            row = torch.einsum("bhd,bhdw->bhw", ak, state)
            state = w[:, t].unsqueeze(-1) * state + k[:, t].unsqueeze(-1) * (vv[:, t] - row).unsqueeze(-2)
        raw = torch.stack(raws, dim=1)[..., :-1]
        zraw = torch.stack(zraws, dim=1)
        c = torch.arange(T, dtype=u.dtype).view(1, T, 1).expand(B, T, 1)
        exp = m._combine(raw, zraw, c)
    assert torch.allclose(got, exp, atol=2e-3, rtol=2e-3), (got - exp).abs().max().item()

