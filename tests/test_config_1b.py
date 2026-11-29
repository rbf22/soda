"""Config regression: the published soda-1b.yaml builds on meta and stays ~983M."""
import os

import torch
import yaml

from gtcausal import GTCausalConfig, GTCausalLM


def test_1b_config_meta():
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "tierC", "soda-1b.yaml")
    data = yaml.safe_load(open(path))
    fields = {k: v for k, v in data.items() if k in GTCausalConfig.__dataclass_fields__}
    cfg = GTCausalConfig(**fields)
    assert (cfg.d_model, cfg.n_layers, cfg.gate_form) == (1024, 24, "sum")
    assert (cfg.leaf_mlp_hidden, cfg.gate_mlp_hidden) == (2048, 2048)
    with torch.device("meta"):
        model = GTCausalLM(cfg)
    n = sum(p.numel() for p in model.parameters())
    assert abs(n - 983_000_000) < 1_000_000, n
