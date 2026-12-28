"""SODA: a causal per-token GTFormer-style tree-mixer language model (clean-room).

See `gtformer_causal_implementation_spec.md` (Rev 3) for the design.
"""
from .backpointer import fenwick_blocks, get_backpointer, prefix_blocks_for_leaf
from .config import GTCausalConfig
from .decode import DecodeSnapshot, GTCausalDecoder, decode_logits, decode_loop_logits
from .model import GTCausalLM
from .tree import next_power_of_two

__all__ = [
    "GTCausalConfig",
    "GTCausalLM",
    "GTCausalDecoder",
    "DecodeSnapshot",
    "decode_logits",
    "decode_loop_logits",
    "fenwick_blocks",
    "prefix_blocks_for_leaf",
    "get_backpointer",
    "next_power_of_two",
]
