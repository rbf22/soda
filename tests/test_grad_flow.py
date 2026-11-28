"""test_grad_flow: all parameters receive nonzero gradients on a toy batch (§4.6)."""
import torch

from gtcausal import GTCausalConfig, GTCausalLM


def test_grad_flow():
    cfg = GTCausalConfig(vocab_size=128, d_model=32, n_layers=2, max_train_len=256)
    model = GTCausalLM(cfg)
    ids = torch.randint(0, cfg.vocab_size, (4, 32))
    logits = model(ids)
    loss = logits.float().pow(2).mean()
    loss.backward()

    zero = []
    for name, p in model.named_parameters():
        if p.grad is None or p.grad.abs().sum().item() == 0:
            zero.append(name)
    assert not zero, f"parameters with zero/no grad: {zero}"
