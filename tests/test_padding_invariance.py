"""test_padding_invariance: prefix logits unchanged under different right-padding
(§4.6). Right padding is causal-safe by construction."""
import torch

from gtcausal import GTCausalConfig, GTCausalLM


def test_padding_invariance():
    cfg = GTCausalConfig(vocab_size=128, d_model=32, n_layers=2, max_train_len=2048)
    model = GTCausalLM(cfg).eval()

    T = 1000
    ids = torch.randint(0, cfg.vocab_size, (1, T))
    with torch.no_grad():
        base = model(ids)

    for pad in (1, 24, 1000):
        ids_pad = torch.cat([ids, torch.randint(0, cfg.vocab_size, (1, pad))], dim=1)
        with torch.no_grad():
            out = model(ids_pad)
        diff = (base - out[:, :T]).abs().max().item()
        # 1e-4: padding within a power of two is bit-exact (0.0); crossing a power
        # of two re-orders BLAS reductions and adds ~1e-6 float32 noise (not a leak).
        assert diff <= 1e-4, f"pad={pad}: prefix diff {diff}"
