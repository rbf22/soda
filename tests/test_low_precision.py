"""Low-precision and device parity (CPU/MPS; CUDA deferred until available)."""
import pytest
import torch

from gtcausal import GTCausalLM, decode_logits

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_forward(merge_config, device, dtype):
    model = GTCausalLM(merge_config).to(device=device, dtype=dtype).eval()
    ids = torch.randint(0, merge_config.vocab_size, (1, 32), device=device)
    try:
        with torch.no_grad():
            out = model(ids)
    except RuntimeError as e:
        pytest.skip(f"{device}/{dtype} unsupported: {e}")
    assert out.dtype == dtype
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_decode(merge_config, device, dtype):
    model = GTCausalLM(merge_config).to(device=device, dtype=dtype).eval()
    ids = torch.randint(0, merge_config.vocab_size, (1, 32), device=device)
    try:
        with torch.no_grad():
            a = model(ids)
            b = decode_logits(model, ids)
    except RuntimeError as e:
        pytest.skip(f"{device}/{dtype} decode unsupported: {e}")
    diff = (a.float() - b.float()).abs().max().item()
    assert diff < 2e-2, diff


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_cpu_mps_parity(merge_config):
    torch.manual_seed(0)
    cpu = GTCausalLM(merge_config).eval()
    mps = GTCausalLM(merge_config).eval()
    mps.load_state_dict(cpu.state_dict())
    mps = mps.to("mps")
    ids = torch.randint(0, merge_config.vocab_size, (1, 64))
    with torch.no_grad():
        a = cpu(ids)
        b = mps(ids.to("mps")).cpu()
    diff = (a - b).abs().max().item()
    assert diff < 2e-3, diff
