"""gradcheck in float64 for the custom-shaped bottom-up + top-down tree ops."""
import torch

from gtcausal.tree import MergeA, top_down_prefix


def test_gradcheck_tree_ops():
    torch.manual_seed(0)
    d = 4
    merge = MergeA(d).double()
    u = torch.randn(1, 4, d, dtype=torch.float64, requires_grad=True)

    def fn(x):
        s1 = merge(1, x[:, 0::2], x[:, 1::2])
        root = merge(2, s1[:, 0::2], s1[:, 1::2])
        P = top_down_prefix([x, s1, root], merge, 2)
        return root.sum() + P.sum()

    assert torch.autograd.gradcheck(fn, (u,), eps=1e-6, atol=1e-4)
