"""test_length_agnostic: runs at 4x/16x train length with no index errors; back
pointers for a shared prefix are identical regardless of T (§4.6)."""
import torch

from gtcausal import GTCausalConfig, GTCausalLM, get_backpointer


def test_runs_beyond_train_length():
    cfg = GTCausalConfig(vocab_size=128, d_model=32, n_layers=2, max_train_len=256)
    model = GTCausalLM(cfg).eval()
    train_len = cfg.max_train_len
    for mult in (1, 4, 16):
        T = train_len * mult
        ids = torch.randint(0, cfg.vocab_size, (1, T))
        with torch.no_grad():
            out = model(ids)
        assert out.shape == (1, T, cfg.vocab_size)


def test_backpointer_prefix_identical():
    for mode in ("hash_back", "pow2_skip"):
        small = get_backpointer(3, 8, seed=7, mode=mode)
        large = get_backpointer(3, 1024, seed=7, mode=mode)
        assert torch.equal(small, large[:8]), mode
