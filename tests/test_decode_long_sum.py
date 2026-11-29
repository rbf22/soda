"""Long-T decode equivalence for the additive merge, with error-growth check."""
import pytest
import torch

from gtcausal import GTCausalConfig, GTCausalLM, decode_logits


@pytest.mark.slow
def test_sum_decode_long_and_no_drift():
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=1, gate_form="sum", max_train_len=256)
    model = GTCausalLM(cfg).eval()
    errors = []
    for T in (512, 1024, 2048):
        ids = torch.randint(0, cfg.vocab_size, (1, T))
        with torch.no_grad():
            a = model(ids)
            b = decode_logits(model, ids)
        err = (a - b).abs().max().item()
        errors.append(err)
        assert err < 5e-3, (T, err)
    # additive sums re-order operations; require no runaway growth over 4x T
    assert errors[-1] <= max(2.0 * errors[0], 1e-4), errors
