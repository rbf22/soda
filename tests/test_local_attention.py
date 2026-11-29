"""Block-causal local attention: shape, block independence, and full-model causality."""
import torch

from gtcausal import GTCausalConfig, GTCausalLM
from gtcausal.local_attention import LocalAttention


def test_local_attention_shapes():
    m = LocalAttention(32, 4, block=8).eval()
    for T in (1, 7, 8, 9, 64, 65):
        x = torch.randn(1, T, 32)
        with torch.no_grad():
            y = m(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()


def test_local_attention_block_independence():
    m = LocalAttention(32, 4, block=8).eval()
    x = torch.randn(1, 24, 32)
    with torch.no_grad():
        base = m(x)
        x2 = x.clone()
        x2[0, 2] += 1.0
        pert = m(x2)
    # block 0 changed; blocks 1+ are independent (no cross-block attention)
    assert not torch.equal(base[:, :8], pert[:, :8])
    assert torch.equal(base[:, 8:], pert[:, 8:])


def test_full_model_causality_with_local_attention():
    cfg = GTCausalConfig(vocab_size=64, d_model=32, n_layers=2, local_attn_block=8,
                         local_attn_heads=4, max_train_len=128)
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (1, 64))
    with torch.no_grad():
        base = model(ids)
        ids2 = ids.clone()
        ids2[0, 20] = (ids2[0, 20] + 1) % 64
        pert = model(ids2)
    assert torch.equal(base[:, :20], pert[:, :20])
    assert not torch.equal(base[:, 20], pert[:, 20])
