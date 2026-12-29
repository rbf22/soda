"""Model + optimizer checkpoint round trip and exact training resume."""
import os
import tempfile

import torch
import torch.nn.functional as F

from gtcausal import GTCausalConfig, GTCausalLM
from gtcausal.checkpoint import load_checkpoint, save_checkpoint


def _tiny():
    cfg = GTCausalConfig(vocab_size=64, d_model=16, n_layers=2, gate_form="sum")
    return GTCausalLM(cfg)


def _step(model, opt, x):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x)[:, :-1].reshape(-1, 64), x[:, 1:].reshape(-1))
    loss.backward()
    opt.step()
    return loss.item()


def test_checkpoint_resume(tmp_path):
    torch.manual_seed(0)
    m = _tiny()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 16))
    _step(m, opt, x)
    path = os.path.join(tmp_path, "ckpt.pt")
    save_checkpoint(path, m, opt, step=1, best_val=3.0)

    torch.manual_seed(1)
    m2 = _tiny()
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    ckpt = load_checkpoint(path, m2, opt2)
    assert ckpt["step"] == 1 and ckpt["best_val"] == 3.0

    l1 = _step(m, opt, x)
    l2 = _step(m2, opt2, x)
    assert abs(l1 - l2) < 1e-6
    for (n1, p1), (n2, p2) in zip(m.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2), n1


def test_model_only_best_checkpoint_roundtrip(tmp_path):
    """best.pt is saved without optimizer state but loads cleanly for eval."""
    torch.manual_seed(0)
    m = _tiny()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 16))
    _step(m, opt, x)
    path = os.path.join(tmp_path, "best.pt")
    save_checkpoint(path, m, optimizer=None, step=3, best_val=2.5)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    assert "optimizer" not in raw and raw["step"] == 3 and raw["best_val"] == 2.5
    m2 = _tiny()
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    ckpt = load_checkpoint(path, m2, opt2)
    assert ckpt["step"] == 3
    for (n1, p1), (n2, p2) in zip(m.named_parameters(), m2.named_parameters()):
        assert torch.equal(p1, p2), n1
