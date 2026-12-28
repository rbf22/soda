"""Tests for the GLA linear-attention baseline (b3)."""
import pytest
import torch

from baselines import LinearAttentionLM


def _model(chunk_size=8, seed=0):
    torch.manual_seed(seed)
    return LinearAttentionLM(64, 32, 2, 4, 128, chunk_size=chunk_size).eval()


def test_gla_streaming_matches_parallel():
    model = _model(chunk_size=8)
    ids = torch.randint(0, 64, (2, 53))
    with torch.no_grad():
        full = model(ids)
        for chunks in ([16, 16, 16, 5], [3, 1, 30, 19], [53], [8] * 6 + [5]):
            state = model.init_stream_state()
            outs, pos = [], 0
            for c in chunks:
                lg, state = model.forward_chunk(ids[:, pos:pos + c], state)
                outs.append(lg)
                pos += c
            assert state["position"] == 53
            stream = torch.cat(outs, dim=1)
            assert torch.allclose(full, stream, atol=1e-4, rtol=1e-4), \
                (chunks, (full - stream).abs().max().item())


def test_gla_chunk_size_invariance():
    a = _model(chunk_size=4)
    b = _model(chunk_size=16)
    b.load_state_dict(a.state_dict())
    ids = torch.randint(0, 64, (2, 40))
    with torch.no_grad():
        out_a, out_b = a(ids), b(ids)
    assert torch.allclose(out_a, out_b, atol=1e-6, rtol=1e-5), (out_a - out_b).abs().max().item()


def test_gla_matches_naive_token_recurrence():
    model = _model(chunk_size=7, seed=0)
    ids = torch.randint(0, 64, (1, 23))
    with torch.no_grad():
        out_chunk = model(ids)
        block = model.blocks[0]
        x = model.emb(ids)
        xn = block.norm1(x)
        attn = block.attn
        B, T, D = xn.shape
        H, d = attn.n_heads, attn.head_dim
        qkv = attn.qkv(xn).reshape(B, T, 3, H, d)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        g = torch.nn.functional.softplus(attn.gate(xn).float()).transpose(1, 2)
        S = torch.zeros(B, H, d, d)
        outs = []
        for t in range(T):
            qt = q[:, :, t].float()
            kt, vt, gt = k[:, :, t].float(), v[:, :, t].float(), g[:, :, t]
            outs.append(torch.einsum("bhd,bhde->bhe", qt, S))
            S = torch.exp(-gt).unsqueeze(-1).unsqueeze(-1) * S + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        o = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, D)
        # apply the remaining blocks token-wise via full forward on a 1-token-local slice
        x_out = x + attn.proj(o)
        x_out = x_out + block.mlp(block.norm2(x_out))
        # full model: re-run remaining blocks from x_out (parallel, same for all tokens)
        for blk in model.blocks[1:]:
            x_out = blk(x_out)
        logits_naive = model.lm_head(model.norm(x_out))
    assert torch.allclose(out_chunk, logits_naive, atol=1e-5, rtol=1e-4)


def test_gla_streaming_beyond_ctx():
    model = _model(chunk_size=8)
    ids = torch.randint(0, 64, (1, 300))  # ctx is 128
    with torch.no_grad():
        full = model(ids)
        state = model.init_stream_state()
        outs, pos = [], 0
        for c in [64, 64, 64, 64, 44]:
            lg, state = model.forward_chunk(ids[:, pos:pos + c], state)
            outs.append(lg)
            pos += c
        stream = torch.cat(outs, dim=1)
    assert torch.isfinite(stream).all()
    assert torch.allclose(full, stream, atol=1e-4, rtol=1e-4), (full - stream).abs().max().item()


def test_gla_gate_init_log_spaced():
    model = _model()
    for block in model.blocks:
        bias = block.attn.gate.bias.detach()
        # half-lives decrease across heads (bias decreases -> slower decay)
        assert torch.all(bias[1:] < bias[:-1])
        # preserve init after _init_weights
        expected = block.attn.gate_init_bias
        assert torch.allclose(bias, expected)
