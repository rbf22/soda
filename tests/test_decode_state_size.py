"""Decode state size: without the expander the Fenwick stack has popcount(t)
entries (O(log T)); with the expander all nodes are retained (O(T))."""
import torch

from gtcausal import GTCausalLM
from gtcausal.decode import GTCausalDecoder, _LayerState


def test_decode_state_is_logarithmic(merge_config):
    model = GTCausalLM(merge_config).eval()
    decoder = GTCausalDecoder(model)
    layer = model.layers[0]
    st = _LayerState(use_expander=False)
    u = torch.randn(1, model.config.d_model)
    for t in range(1, 1025):
        decoder._push(layer, st, u, bp_tables={})
        expected = bin(t).count("1")
        assert len(st.stack) == expected, (t, len(st.stack), expected)
        assert len(st.stack) <= t.bit_length()
        assert st.nodes is None
