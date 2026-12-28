"""Configuration for the causal GTFormer LM (SODA project).

Clean-room implementation from `gtformer_causal_implementation_spec.md` (Rev 3).
"""
from dataclasses import dataclass, field


@dataclass
class GTCausalConfig:
    # --- token / model ---
    vocab_size: int = 50304
    d_model: int = 768
    n_layers: int = 12
    max_train_len: int = 2048

    # --- tree mixing ---
    gate_form: str = "A"                 # "A" | "B" | "concat_mlp"
    merge_mlp: bool = False              # add an MLP after each merge (LM extension)
    share_across_levels: bool = True     # reuse merge/expander weights across tree levels
    use_shift: bool = True               # leaf-level, LEFT neighbour shift
    use_expander: bool = False           # off by default (paper's best variant had none)
    expander_mode: str = "hash_back"     # "hash_back" | "pow2_skip"
    b_exp_init: float = -4.0
    b_override_init: float = 0.2
    level_embedding: bool = False        # optional level embedding (ablation; see docs)
    seed: int = 0

    # --- MLP widths ---
    leaf_mlp_hidden: int = 0             # 0 => default = 4 * d_model (paper-style 2D -> 4D -> D)
    gate_mlp_hidden: int = 0             # 0 => default = 4 * d_model (token-output gate/update MLPs)
    merge_mlp_ratio: int = 4             # hidden multiplier for the per-merge MLP
    mlp_ratio: float = 4.0               # token-wise SwiGLU ratio

    # --- LM extension toggles ---
    swiglu_mlp: bool = True              # token-wise SwiGLU between layers (spec 4.3)
    local_attn_block: int = 0             # 0 = off; >0 = block-causal local attention branch
    local_attn_heads: int = 4
    prefix_attention: bool = False        # attend over O(log N) Fenwick prefix blocks
    block_readout: bool = False           # widen prefix readout: concat(additive fold P, block-attended summary)
    node_channels: int = 1                # K channel vectors per Fenwick tree node (multi-slot block bank)
                                          # K>1: leaf projects K channels, merge acts per channel,
                                          # readout content-attends over O(K log N) live block channels.
    associative_mem_state: int = 0         # 0 = off; >0 = matrix-valued associative memory dim
    associative_mem_heads: int = 1         # split associative_mem_state into h heads (h * head_dim = state)
    associative_mem_mode: str = "fenwick"  # "fenwick" | "global"
    associative_mem_normalize: bool = False  # normalized-only readout using z
    associative_mem_hybrid: bool = False      # raw + normalized recall
    associative_mem_key_feature: str = "raw"  # raw | relu | softplus
    associative_mem_count: bool = False      # add exactly associative c register
    associative_mem_count_mode: str = "learned_softplus"  # learned_softplus | unit
    associative_mem_count_readout: str = "log1p"  # identity | log1p | saturating
    associative_mem_eps: float = 1e-6
    associative_mem_count_init_bias: float = 0.0
    associative_mem_readout_scale: bool = False  # scale raw readout by 1/sqrt(d_state) (stabilize, preserves magnitude info)
    associative_mem_small_o_init: bool = False   # init o_proj with std 0.02/sqrt(d_state) instead of 0.02
    associative_mem_qk_norm: bool = False        # RMSNorm queries & keys (unit-norm QK; stabilizes recall under unbounded merges)
    associative_mem_value_norm: bool = False     # RMSNorm values (bounds M=sum k v^T under unbounded merges)
    associative_mem_input_norm: bool = False     # RMSNorm the memory input u before projections
    associative_mem_decay: bool = False          # per-head fixed recency decay on the memory state (M, z); c stays exact
    associative_mem_decay_half_life_min: float = 64.0    # decay init: per-head half-lives log-spaced in [min, max] tokens
    associative_mem_decay_half_life_max: float = 4096.0
    associative_mem_chunk_size: int = 0          # 0 = legacy full prefix-sum; >0 = chunkwise form (required for decay;
                                                 # memory O(T*C) instead of O(T*s^2), so large states fit)
    associative_mem_rule: str = "additive"       # "additive" | "delta" (RWKV-7 A_t != I, chunkwise)
    associative_mem_delta_a_bias_init: float = -1.0  # init bias for the in-context update gate a_t (delta rule)

    # --- weight-tied looping (LoopSpec-style) ---
    n_loops: int = 1                     # >1: apply the layer stack n_loops times with shared weights
    loop_li_heads: bool = True           # per-loop-index LM heads (auxiliary predictions / self-speculation)

    # --- context-pathway switches (default = legacy model) ---
    tree_context: bool = True             # False = tree pathway removed: the prefix context handed to the token
                                          # output is zero (tree-only parameters stay in the state dict)
    sliding_attn_window: int = 0          # 0 = off; >0 = causal sliding-window attention over the last N tokens
                                          # (overlapping, RoPE, own residual branch)
    sliding_attn_heads: int = 8

    # --- norm ---
    norm_eps: float = 1e-5

    def __post_init__(self):
        if self.gate_form not in ("A", "B", "concat_mlp", "sum", "sum_scaled", "sum_rmsnorm", "pna", "pna_rms", "pna_sum_rms", "pna_sumnorm", "pna_sum", "tanh"):
            raise ValueError(f"unknown gate_form: {self.gate_form}")
        if self.expander_mode not in ("hash_back", "pow2_skip"):
            raise ValueError(f"unknown expander_mode: {self.expander_mode}")
        if self.associative_mem_mode not in ("fenwick", "global"):
            raise ValueError(f"unknown associative_mem_mode: {self.associative_mem_mode}")
        if self.associative_mem_key_feature not in ("raw", "relu", "softplus"):
            raise ValueError(f"unknown associative_mem_key_feature: {self.associative_mem_key_feature}")
        if self.associative_mem_count_mode not in ("learned_softplus", "unit"):
            raise ValueError(f"unknown associative_mem_count_mode: {self.associative_mem_count_mode}")
        if self.associative_mem_count_readout not in ("identity", "log1p", "saturating"):
            raise ValueError(f"unknown associative_mem_count_readout: {self.associative_mem_count_readout}")
        if self.associative_mem_rule not in ("additive", "delta"):
            raise ValueError(f"unknown associative_mem_rule: {self.associative_mem_rule}")
        if self.associative_mem_rule == "delta" and self.associative_mem_state <= 0:
            raise ValueError("associative_mem_rule='delta' requires associative_mem_state > 0")
        if self.associative_mem_rule == "delta" and self.associative_mem_chunk_size <= 0:
            raise ValueError("associative_mem_rule='delta' requires associative_mem_chunk_size > 0")
        if self.associative_mem_rule == "delta" and self.associative_mem_decay:
            raise ValueError("associative_mem_decay is the additive-rule decay; the delta rule learns w_t per token")
        if self.n_loops < 1:
            raise ValueError("n_loops must be >= 1")
        if self.node_channels < 1:
            raise ValueError("node_channels must be >= 1")
        if self.associative_mem_heads < 1:
            raise ValueError("associative_mem_heads must be >= 1")
        if self.associative_mem_state > 0 and self.associative_mem_state % self.associative_mem_heads != 0:
            raise ValueError("associative_mem_state must be divisible by associative_mem_heads")
        if self.associative_mem_decay and self.associative_mem_state <= 0:
            raise ValueError("associative_mem_decay requires associative_mem_state > 0")
        if self.associative_mem_decay and self.associative_mem_chunk_size <= 0:
            raise ValueError("associative_mem_decay requires associative_mem_chunk_size > 0")
        if self.associative_mem_chunk_size < 0:
            raise ValueError("associative_mem_chunk_size must be >= 0")
        if self.sliding_attn_window < 0:
            raise ValueError("sliding_attn_window must be >= 0")
        if self.sliding_attn_window > 0 and self.d_model % self.sliding_attn_heads != 0:
            raise ValueError("d_model must be divisible by sliding_attn_heads")
        if self.leaf_mlp_hidden == 0:
            self.leaf_mlp_hidden = 4 * self.d_model
        if self.gate_mlp_hidden == 0:
            self.gate_mlp_hidden = 4 * self.d_model
