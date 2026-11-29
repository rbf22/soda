"""Activation-norm sanity for sum/tanh: finite and controlled as N/depth grow."""
import math

import pytest
import torch

from gtcausal import GTCausalConfig, GTCausalLM
from gtcausal.tree import MergeA, MergeSum, MergeTanhResidual, bottom_up


@pytest.mark.slow
def test_tree_root_norm_vs_length():
    for merge in (MergeA(32), MergeSum(32), MergeTanhResidual(32)):
        for N in (128, 512, 2048, 4096):
            u = torch.randn(1, N, 32)
            S = bottom_up(u, merge, None, 0, "hash_back", int(math.log2(N)))
            root = S[-1]
            assert torch.isfinite(root).all()
            # additive root can grow ~sqrt(N); convex/tanh should stay much smaller
            bound = 20 * math.sqrt(N) if isinstance(merge, MergeSum) else 50
            assert root.norm().item() < bound, (type(merge).__name__, N, root.norm().item())


@pytest.mark.slow
def test_deep_model_layer_norms():
    for gate in ("sum", "tanh"):
        cfg = GTCausalConfig(vocab_size=128, d_model=64, n_layers=24, gate_form=gate, max_train_len=512)
        model = GTCausalLM(cfg).eval()
        norms = []
        hooks = []
        for layer in model.layers:
            hooks.append(layer.register_forward_hook(lambda m, i, o: norms.append(o.float().norm().item())))
        ids = torch.randint(0, cfg.vocab_size, (1, 512))
        with torch.no_grad():
            out = model(ids)
        for h in hooks:
            h.remove()
        assert torch.isfinite(out).all()
        assert max(norms) < 1e4, (gate, max(norms))
