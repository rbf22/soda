#!/usr/bin/env python3
"""Loss by position bucket beyond train context (spec §7.3).

Loads a smoke checkpoint and reports mean next-token loss in position buckets at
ctx=512 (train ctx was 256), to test whether long-range context is actually used.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from gtcausal.data import load_token_store  # noqa: E402
from baselines import SlidingWindowLM, TransformerLM  # noqa: E402

VOCAB = 50304


def build(kind, args):
    build_ctx = args.build_ctx or args.ctx
    if kind == "gt":
        return GTCausalLM(GTCausalConfig(
            vocab_size=VOCAB, d_model=args.d_model, n_layers=args.n_layers,
            max_train_len=build_ctx, gate_form=args.gate_form,
            leaf_mlp_hidden=args.leaf_mlp_hidden, gate_mlp_hidden=args.gate_mlp_hidden,
            local_attn_block=args.local_attn_block,
            prefix_attention=args.prefix_attention,
            block_readout=args.block_readout,
            node_channels=args.node_channels,
            associative_mem_heads=args.associative_mem_heads,
            associative_mem_state=args.associative_mem_state,
            associative_mem_mode=args.associative_mem_mode,
            associative_mem_qk_norm=args.associative_mem_qk_norm,
            associative_mem_value_norm=args.associative_mem_value_norm,
            associative_mem_input_norm=args.associative_mem_input_norm,
            associative_mem_count=args.associative_mem_count,
            associative_mem_count_mode=args.associative_mem_count_mode,
            associative_mem_count_readout=args.associative_mem_count_readout,
            associative_mem_decay=args.associative_mem_decay,
            associative_mem_decay_half_life_min=args.associative_mem_decay_half_life_min,
            associative_mem_decay_half_life_max=args.associative_mem_decay_half_life_max,
            associative_mem_chunk_size=args.associative_mem_chunk_size,
            associative_mem_rule=args.associative_mem_rule,
            associative_mem_delta_a_bias_init=args.associative_mem_delta_a_bias_init,
            tree_context=args.tree_context,
            sliding_attn_window=args.sliding_attn_window,
            sliding_attn_heads=args.sliding_attn_heads,
            n_loops=args.n_loops,
            loop_li_heads=args.loop_li_heads,
        ))
    if kind == "b1":
        return TransformerLM(VOCAB, args.d_model, args.n_layers, args.n_heads, build_ctx)
    return SlidingWindowLM(VOCAB, args.d_model, args.n_layers, args.n_heads, build_ctx, args.window)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gt", "b1", "b2"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_dir", default="data/smoke")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--d_model", type=int, default=96)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--build_ctx", type=int, default=None)  # defaults to --ctx
    ap.add_argument("--gate_form", default="A")
    ap.add_argument("--leaf_mlp_hidden", type=int, default=0)
    ap.add_argument("--gate_mlp_hidden", type=int, default=0)
    ap.add_argument("--local_attn_block", type=int, default=0)
    ap.add_argument("--prefix_attention", action="store_true")
    ap.add_argument("--block_readout", action="store_true")
    ap.add_argument("--node_channels", type=int, default=1)
    ap.add_argument("--associative_mem_state", type=int, default=0)
    ap.add_argument("--associative_mem_heads", type=int, default=1)
    ap.add_argument("--associative_mem_mode", default="global")
    ap.add_argument("--associative_mem_qk_norm", action="store_true")
    ap.add_argument("--associative_mem_value_norm", action="store_true")
    ap.add_argument("--associative_mem_input_norm", action="store_true")
    ap.add_argument("--associative_mem_count", action="store_true")
    ap.add_argument("--associative_mem_count_mode", default="learned_softplus")
    ap.add_argument("--associative_mem_count_readout", default="log1p")
    ap.add_argument("--associative_mem_decay", action="store_true")
    ap.add_argument("--associative_mem_decay_half_life_min", type=float, default=64.0)
    ap.add_argument("--associative_mem_decay_half_life_max", type=float, default=4096.0)
    ap.add_argument("--associative_mem_chunk_size", type=int, default=0)
    ap.add_argument("--associative_mem_rule", default="additive", choices=["additive", "delta"])
    ap.add_argument("--associative_mem_delta_a_bias_init", type=float, default=-1.0)
    ap.add_argument("--n_loops", type=int, default=1)
    ap.add_argument("--loop_li_heads", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tree_context", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sliding_attn_window", type=int, default=0)
    ap.add_argument("--sliding_attn_heads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not os.path.exists(args.checkpoint):
        # Kernel-source mounts differ by kernel (self: /kaggle/input/<slug>/...,
        # cross-kernel: /kaggle/input/notebooks/<owner>/<slug>/...). Resolve by suffix.
        suffix = os.path.join(os.path.basename(os.path.dirname(args.checkpoint)), "best.pt")
        for root, _dirs, files in os.walk("/kaggle/input"):
            cand = os.path.join(root, "best.pt")
            if cand.endswith(suffix) and os.path.exists(cand):
                print(f"resolved checkpoint: {args.checkpoint} -> {cand}", flush=True)
                args.checkpoint = cand
                break
    device = args.device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = build(args.model, args).to(device).eval()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt))
    data = load_token_store(args.data_dir, "val")
    print(f"val_tokens={len(data):,} val_shards={len(data.paths)}", flush=True)

    buckets = [b for b in [0, 1, 4, 16, 64, 256, 1024, 2048] if b < args.ctx] + [args.ctx]
    sums = [0.0] * (len(buckets) - 1)
    counts = [0] * (len(buckets) - 1)
    for _ in range(args.iters):
        ix = torch.randint(0, len(data) - args.ctx - 1, (args.batch,)).tolist()
        x = torch.stack([torch.from_numpy(data.slice_np(i, args.ctx).astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy(data.slice_np(i + 1, args.ctx).astype(np.int64)) for i in ix]).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1), reduction="none").view(args.batch, args.ctx)
        for b in range(len(buckets) - 1):
            sums[b] += loss[:, buckets[b] : buckets[b + 1]].sum().item()
            counts[b] += args.batch * (buckets[b + 1] - buckets[b])

    total_n = sum(counts)
    result = {"model": args.model, "ctx": args.ctx,
              "overall_loss": sum(sums) / total_n if total_n else None,
              "d_model": args.d_model, "n_layers": args.n_layers,
              "associative_mem_state": args.associative_mem_state,
              "checkpoint": args.checkpoint,
              "buckets": [{"start": buckets[i], "end": buckets[i + 1], "loss": sums[i] / counts[i]}
                          for i in range(len(sums))]}
    json.dump(result, open(args.out, "w"), indent=2)
    print(result)


if __name__ == "__main__":
    main()
