#!/usr/bin/env python3
"""Cost accounting for context-pathway arms: params, forward FLOPs/token, decode state.

Usage:
    python scripts/cost_report.py --arm memv3_delta --d_model 512 --n_layers 16
    python scripts/cost_report.py --arm sliding_mem_large --json out.json

Wraps ``scripts/run_arm.py`` so the model built matches the training arm exactly
(same flags); ``--arm`` may be any arm in ``run_arm.ARMS``. The estimates are
analytic and intentionally approximate:

- FLOPs/token counts 2*params for every per-token linear projection, plus the
  quadratic attention/readout terms: chunkwise memory intra-chunk attention
  (4*C*d_state), sliding attention (4*W*d_model), full attention (4*T*d_model).
  Tree merge/expander costs are approximated (3 merge evaluations per token per
  layer; expander O(T) if enabled). The LM head projection is included.
- Decode state counts the per-layer state needed for incremental decoding
  (memory state, sliding KV cache, Fenwick stack, expanding nodes if enabled).
- Training FLOPs/token is ~3x forward.

For TransformerLM baselines (b1/b2) the same accounting is applied to attention
(full: 4*T*d_model per layer; sliding: 4*W*d_model per layer) + MLP params.
For the GLA baseline (b3): per-token state ops 4*d_model*head_dim per layer, plus
intra-chunk attention 4*C*d_model per layer, + linear projection + MLP params.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import run_arm  # noqa: E402
from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from baselines import LinearAttentionLM, TransformerLM, SlidingWindowLM  # noqa: E402

VOCAB = 50304


def _parse_arm_args(argv):
    """Parse the argv emitted by run_arm.build_arm_args into a simple namespace."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--model", choices=["gt", "b1", "b2", "b3"], required=True)
    for name in ("out_dir", "data_dir", "gate_form", "dtype", "device"):
        ap.add_argument(f"--{name}", default=None)
    for name in ("d_model", "n_layers", "n_heads", "ctx", "window", "leaf_mlp_hidden",
                 "gate_mlp_hidden", "batch_size", "grad_accum", "max_steps", "eval_interval",
                 "ckpt_interval", "eval_iters", "lr", "wd", "seed", "associative_mem_state",
                 "associative_mem_heads", "associative_mem_chunk_size",
                 "associative_mem_decay_half_life_min", "associative_mem_decay_half_life_max",
                 "sliding_attn_window", "sliding_attn_heads", "node_channels",
                 "linear_attn_chunk_size", "n_loops"):
        ap.add_argument(f"--{name}", type=int if name not in
                        ("lr", "wd", "associative_mem_decay_half_life_min",
                         "associative_mem_decay_half_life_max") else float)
    ap.add_argument("--associative_mem_qk_norm", action="store_true")
    ap.add_argument("--associative_mem_value_norm", action="store_true")
    ap.add_argument("--associative_mem_input_norm", action="store_true")
    ap.add_argument("--associative_mem_count", action="store_true")
    ap.add_argument("--associative_mem_mode", default="global")
    ap.add_argument("--associative_mem_count_mode", default="learned_softplus")
    ap.add_argument("--associative_mem_count_readout", default="log1p")
    ap.add_argument("--associative_mem_decay", action="store_true")
    ap.add_argument("--associative_mem_rule", default="additive")
    ap.add_argument("--associative_mem_delta_a_bias_init", type=float, default=-1.0)
    ap.add_argument("--loop_li_heads", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tree_context", action=argparse.BooleanOptionalAction, default=True)
    # ignore unknown train-only flags gracefully
    known, _ = ap.parse_known_args(argv)
    known.associative_mem_state = known.associative_mem_state or 0
    known.associative_mem_heads = known.associative_mem_heads or 1
    known.associative_mem_chunk_size = known.associative_mem_chunk_size or 0
    known.sliding_attn_window = known.sliding_attn_window or 0
    known.sliding_attn_heads = known.sliding_attn_heads or 8
    known.node_channels = known.node_channels or 1
    known.linear_attn_chunk_size = known.linear_attn_chunk_size or 64
    known.n_loops = known.n_loops or 1
    known.associative_mem_rule = known.associative_mem_rule or "additive"
    return known


def build_for_arm(arm: str, smoke: bool = False, d_model=None, n_layers=None, ctx=None,
                  sliding_window=None, chunk_size=None, seed=None):
    argv = ["--arm", arm, "--dry_run"]
    if smoke:
        argv.append("--smoke")
    if d_model is not None:
        argv += ["--d_model", str(d_model)]
    if n_layers is not None:
        argv += ["--n_layers", str(n_layers)]
    if ctx is not None:
        argv += ["--ctx", str(ctx)]
    if sliding_window is not None:
        argv += ["--sliding_window", str(sliding_window)]
    if chunk_size is not None:
        argv += ["--chunk_size", str(chunk_size)]
    if seed is not None:
        argv += ["--seed", str(seed)]
    a = run_arm.parse_args(argv)
    args = _parse_arm_args(run_arm.build_arm_args(arm, a))
    return build_model(args), args


def build_model(args):
    if args.model == "gt":
        cfg = GTCausalConfig(
            vocab_size=VOCAB, d_model=args.d_model, n_layers=args.n_layers,
            max_train_len=args.ctx, gate_form=args.gate_form or "pna",
            leaf_mlp_hidden=args.leaf_mlp_hidden, gate_mlp_hidden=args.gate_mlp_hidden,
            local_attn_block=0,
            node_channels=args.node_channels,
            associative_mem_state=args.associative_mem_state,
            associative_mem_heads=args.associative_mem_heads,
            associative_mem_mode=args.associative_mem_mode or "global",
            associative_mem_qk_norm=args.associative_mem_qk_norm,
            associative_mem_value_norm=args.associative_mem_value_norm,
            associative_mem_input_norm=args.associative_mem_input_norm,
            associative_mem_count=args.associative_mem_count,
            associative_mem_count_mode=args.associative_mem_count_mode,
            associative_mem_count_readout=args.associative_mem_count_readout,
            associative_mem_decay=args.associative_mem_decay,
            associative_mem_decay_half_life_min=args.associative_mem_decay_half_life_min or 64.0,
            associative_mem_decay_half_life_max=args.associative_mem_decay_half_life_max or 4096.0,
            associative_mem_chunk_size=args.associative_mem_chunk_size,
            associative_mem_rule=args.associative_mem_rule,
            associative_mem_delta_a_bias_init=args.associative_mem_delta_a_bias_init,
            tree_context=args.tree_context,
            sliding_attn_window=args.sliding_attn_window,
            sliding_attn_heads=args.sliding_attn_heads,
            n_loops=args.n_loops,
            loop_li_heads=args.loop_li_heads,
            seed=args.seed or 0,
        )
        return GTCausalLM(cfg)
    if args.model == "b1":
        return TransformerLM(VOCAB, args.d_model, args.n_layers, args.n_heads, args.ctx)
    if args.model == "b2":
        return SlidingWindowLM(VOCAB, args.d_model, args.n_layers, args.n_heads, args.ctx, args.window)
    return LinearAttentionLM(VOCAB, args.d_model, args.n_layers, args.n_heads, args.ctx,
                             chunk_size=args.linear_attn_chunk_size)


def _classify(name: str, kind: str) -> str:
    if "emb" in name:
        return "embedding"
    if "li_heads" in name:
        return "output_heads"
    if kind == "gt":
        if any(t in name for t in ("assoc_mem", "sliding_attn", "local_attn", "prefix_q", "prefix_k",
                                   "merge", "expander")):
            return "context_mixing"
        if any(t in name for t in ("leaf", "tok_out", "swiglu")):
            return "token_pathway"
        return "norms_other"
    if "attn" in name:
        return "context_mixing"
    if "mlp" in name:
        return "token_pathway"
    return "norms_other"


def param_breakdown(model) -> dict:
    groups = {}
    total = 0
    for n, p in model.named_parameters():
        k = p.numel()
        total += k
        g = _classify(n, getattr(model, "_kind", "gt"))
        groups[g] = groups.get(g, 0) + k
    return {"total": total, **groups}


def decode_state_elements(model, context_len: int) -> dict:
    """Per-token decode state (batch=1) in elements, grouped by component."""
    out = {"context_memory": 0, "sliding_kv": 0, "tree_stack": 0, "full_kv": 0}
    if isinstance(model, LinearAttentionLM):
        for block in model.blocks:
            attn = block.attn
            out["context_memory"] += attn.n_heads * attn.head_dim * attn.head_dim
        return out
    if isinstance(model, TransformerLM):
        for block in model.blocks:
            attn = block.attn
            if attn.window is not None:
                out["sliding_kv"] += max(0, attn.window - 1) * 2 * model.emb.embedding_dim
            else:
                out["full_kv"] += context_len * 2 * model.emb.embedding_dim
        return out
    cfg = model.config
    d = cfg.d_model
    max_bits = max(1, (cfg.max_train_len - 1).bit_length())
    for layer in model.layers:
        if cfg.tree_context:
            stack = d * max(1, cfg.node_channels) * max_bits + d  # blocks + prev_x
            if cfg.use_expander:
                stack += max_bits * cfg.max_train_len * d  # every node kept per level (decode.py)
            out["tree_stack"] += stack
        am = getattr(layer, "assoc_mem", None)
        if am is not None:
            if am.chunk_size > 0:
                st = am.n_heads * am.head_dim * (am.head_dim + (1 if am.collect_z else 0))
                st += 1 if am.use_count else 0
            else:
                st = max_bits * (am.d_state * am.d_state + (am.d_state if am.collect_z else 0)
                                 + (1 if am.use_count else 0))
            out["context_memory"] += st
        if cfg.sliding_attn_window > 0:
            out["sliding_kv"] += max(0, cfg.sliding_attn_window - 1) * 2 * d
    # looped models keep one decoder state per (loop index, layer)
    n_loops = getattr(cfg, "n_loops", 1)
    if n_loops > 1:
        for k in out:
            out[k] *= n_loops
    return out


def flops_per_token(model, context_len: int) -> dict:
    """Approximate forward FLOPs/token by component."""
    out = {"embedding_head": 0.0, "token_pathway": 0.0, "context_mixing": 0.0, "attention_quadratic": 0.0}
    if isinstance(model, LinearAttentionLM):
        d = model.emb.embedding_dim
        out["embedding_head"] = 2.0 * d * VOCAB
        for block in model.blocks:
            attn = block.attn
            attn_lin = 2.0 * sum(p.numel() for p in block.attn.parameters() if p.dim() == 2)
            attn_lin += 2.0 * sum(p.numel() for p in block.attn.gate.parameters() if p.dim() == 2)
            mlp_lin = 2.0 * sum(p.numel() for p in block.mlp.parameters() if p.dim() == 2)
            out["context_mixing"] += attn_lin + 4.0 * d * attn.head_dim
            out["token_pathway"] += mlp_lin
            out["attention_quadratic"] += 4.0 * attn.chunk_size * d
    elif isinstance(model, TransformerLM):
        d = model.emb.embedding_dim
        out["embedding_head"] = 2.0 * d * VOCAB  # LM head (tied)
        for block in model.blocks:
            attn_lin = 2.0 * sum(p.numel() for p in block.attn.parameters() if p.dim() == 2)
            mlp_lin = 2.0 * sum(p.numel() for p in block.mlp.parameters() if p.dim() == 2)
            out["context_mixing"] += attn_lin
            out["token_pathway"] += mlp_lin
            span = block.attn.window if block.attn.window is not None else context_len
            out["attention_quadratic"] += 4.0 * span * d
    else:
        cfg = model.config
        d = cfg.d_model
        out["embedding_head"] = 2.0 * d * VOCAB
        n_loops = getattr(cfg, "n_loops", 1)
        for _ in range(n_loops):
            for layer in model.layers:
                out["token_pathway"] += 2.0 * (d * cfg.leaf_mlp_hidden * 2 + d * cfg.gate_mlp_hidden * 2)
                if layer.swiglu is not None:
                    out["token_pathway"] += 2.0 * sum(
                        p.numel() for p in layer.swiglu.parameters() if p.dim() == 2)
                # norms negligible
                am = layer.assoc_mem
                if am is not None:
                    out["context_mixing"] += 2.0 * sum(
                        p.numel() for p in am.parameters() if p.dim() >= 2)
                    state_w = am.head_dim + (1 if am.collect_z else 0)
                    # readout q^T S and update k v^T: 2 * H*s*state_w each
                    out["context_mixing"] += 4.0 * am.n_heads * am.head_dim * state_w
                    if am.chunk_size > 0:
                        out["attention_quadratic"] += 4.0 * am.chunk_size * am.n_heads * am.head_dim
                if layer.sliding_attn is not None:
                    out["context_mixing"] += 2.0 * sum(
                        p.numel() for p in layer.sliding_attn.parameters() if p.dim() == 2)
                    out["attention_quadratic"] += 4.0 * cfg.sliding_attn_window * d
                if cfg.local_attn_block > 0 and layer.local_attn is not None:
                    out["context_mixing"] += 2.0 * sum(
                        p.numel() for p in layer.local_attn.parameters() if p.dim() == 2)
                    out["attention_quadratic"] += 4.0 * cfg.local_attn_block * d
                if cfg.tree_context:
                    merge_params = sum(p.numel() for p in layer.merge.parameters() if p.dim() == 2) \
                        if hasattr(layer.merge, "parameters") else 0
                    out["context_mixing"] += 3.0 * 2.0 * merge_params
    out["total"] = sum(out.values())
    out["training_approx"] = 3.0 * out["total"]
    return out

def report(model, context_len: int = 2048, dtype_bytes: int = 4) -> dict:
    model._kind = "b1" if isinstance(model, (TransformerLM, LinearAttentionLM)) else "gt"
    pb = param_breakdown(model)
    st = decode_state_elements(model, context_len)
    fl = flops_per_token(model, context_len)
    total_state = sum(st.values())
    return {
        "params_total": pb["total"],
        "params_by_group": pb,
        "context_mixing_frac": pb.get("context_mixing", 0) / pb["total"],
        "flops_per_token_fwd": fl,
        "decode_state_elements": st,
        "decode_state_bytes_fp32": total_state * 4,
        "decode_state_bytes_dtype": total_state * dtype_bytes,
        "context_len_for_estimates": context_len,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="memv3_delta", help=f"one of: {', '.join(run_arm.ARMS)}")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--d_model", type=int, default=None)
    ap.add_argument("--n_layers", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--sliding_window", type=int, default=None)
    ap.add_argument("--chunk_size", type=int, default=None)
    ap.add_argument("--context_len", type=int, default=None,
                    help="sequence length used for attention/full-KV estimates (default ctx)")
    ap.add_argument("--dtype_bytes", type=int, default=4)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    model, args = build_for_arm(a.arm, a.smoke, a.d_model, a.n_layers, a.ctx,
                                a.sliding_window, a.chunk_size)
    context_len = a.context_len or args.ctx
    r = report(model, context_len=context_len, dtype_bytes=a.dtype_bytes)
    r["arm"] = a.arm
    print(json.dumps(r, indent=2))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=2)


if __name__ == "__main__":
    main()
