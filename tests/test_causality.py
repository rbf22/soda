"""test_causality: perturb token k must not change logits at positions < k and
must change logits at position >= k (§4.6). fp32, eval mode."""
import random

import torch

from gtcausal import GTCausalConfig, GTCausalLM


def _run(model, ids):
    with torch.no_grad():
        return model(ids)


def _check_one(cfg, T, k, rtol=1e-6):
    model = GTCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, T))
    logits = _run(model, ids)

    ids_pert = ids.clone()
    new_tok = (ids_pert[0, k].item() + 1) % cfg.vocab_size
    ids_pert[0, k] = new_tok
    logits_pert = _run(model, ids_pert)

    # positions < k unchanged
    if k > 0:
        diff = (logits[:, :k] - logits_pert[:, :k]).abs().max().item()
        assert diff <= rtol, f"T={T} k={k}: pre-token logits changed by {diff}"

    # position k (and thus >= k) changed
    diff_k = (logits[:, k] - logits_pert[:, k]).abs().max().item()
    assert diff_k > rtol, f"T={T} k={k}: token-k logits unchanged ({diff_k})"


def test_causality():
    cfg = GTCausalConfig(vocab_size=128, d_model=32, n_layers=2, max_train_len=2048)
    rng = random.Random(0)
    for T in (1, 2, 7, 64, 1000, 2048):
        for _ in range(50):
            k = rng.randrange(T)
            _check_one(cfg, T, k)
