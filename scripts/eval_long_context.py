#!/usr/bin/env python3
"""Long-document evaluation with chunked prefill and cross-chunk state carry (Stage 0).

Streams documents of arbitrary length through the model in ``--prefill_chunk``-token
chunks, carrying state across chunk boundaries (associative memory state, sliding-window
KV cache, and the leaf-shift previous token). Reports next-token NLL by position bucket
relative to the start of each document, so long-range context use is visible beyond a
256-token local plateau.

Supported (streaming) models:
  --model gt --no-tree_context --associative_mem_chunk_size >0 ...   (hybrid / memory arms)
  --model gt --no-tree_context --sliding_attn_window ...            (sliding-only arm)
  --model b1 ...                                                     (full transformer, cache grows)
  --model b2 --window ...                                            (sliding-window transformer)
  --model b3 --linear_attn_chunk_size 64                             (GLA linear-attention baseline)

Documents come either from ``--docs`` (text/code files; GPT-2 tokenizer) or from
``--data_dir/val.bin`` (uint16 token stream sliced into ``--doc_len`` windows).

Example (local smoke with a trained arm checkpoint):
  PYTHONPATH=src python3 scripts/eval_long_context.py --model gt --no-tree_context \
    --checkpoint results/arms/sliding_mem_large/best.pt --docs docs/*.md README.md \
    --doc_len 4096 --prefill_chunk 512 --build_ctx 2048 --d_model 512 --n_layers 16 \
    --associative_mem_state 512 --associative_mem_heads 8 --associative_mem_mode global \
    --associative_mem_qk_norm --associative_mem_value_norm --associative_mem_count \
    --associative_mem_count_mode unit --associative_mem_count_readout saturating \
    --associative_mem_decay --associative_mem_chunk_size 256 \
    --sliding_attn_window 256 --sliding_attn_heads 8 --out long_eval.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from baselines import LinearAttentionLM, SlidingWindowLM, TransformerLM  # noqa: E402

VOCAB = 50304
DEFAULT_BUCKETS = [0, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]


def build(kind, a):
    build_ctx = a.build_ctx or a.doc_len
    if kind == "gt":
        return GTCausalLM(GTCausalConfig(
            vocab_size=VOCAB, d_model=a.d_model, n_layers=a.n_layers,
            max_train_len=build_ctx, gate_form=a.gate_form,
            leaf_mlp_hidden=a.leaf_mlp_hidden, gate_mlp_hidden=a.gate_mlp_hidden,
            local_attn_block=a.local_attn_block,
            prefix_attention=a.prefix_attention, block_readout=a.block_readout,
            node_channels=a.node_channels,
            associative_mem_state=a.associative_mem_state,
            associative_mem_heads=a.associative_mem_heads,
            associative_mem_mode=a.associative_mem_mode,
            associative_mem_qk_norm=a.associative_mem_qk_norm,
            associative_mem_value_norm=a.associative_mem_value_norm,
            associative_mem_input_norm=a.associative_mem_input_norm,
            associative_mem_count=a.associative_mem_count,
            associative_mem_count_mode=a.associative_mem_count_mode,
            associative_mem_count_readout=a.associative_mem_count_readout,
            associative_mem_decay=a.associative_mem_decay,
            associative_mem_decay_half_life_min=a.associative_mem_decay_half_life_min,
            associative_mem_decay_half_life_max=a.associative_mem_decay_half_life_max,
            associative_mem_chunk_size=a.associative_mem_chunk_size,
            associative_mem_rule=a.associative_mem_rule,
            associative_mem_delta_a_bias_init=a.associative_mem_delta_a_bias_init,
            tree_context=a.tree_context,
            sliding_attn_window=a.sliding_attn_window,
            sliding_attn_heads=a.sliding_attn_heads,
            n_loops=a.n_loops,
            loop_li_heads=a.loop_li_heads,
            seed=a.seed,
        ))
    if kind == "b1":
        return TransformerLM(VOCAB, a.d_model, a.n_layers, a.n_heads, build_ctx)
    if kind == "b2":
        return SlidingWindowLM(VOCAB, a.d_model, a.n_layers, a.n_heads, build_ctx, a.window)
    return LinearAttentionLM(VOCAB, a.d_model, a.n_layers, a.n_heads, build_ctx,
                             chunk_size=a.linear_attn_chunk_size)


def load_docs(a):
    """Returns list of (name, token_ids np.ndarray)."""
    docs = []
    if a.docs:
        paths = []
        for pat in a.docs:
            hits = sorted(glob.glob(pat, recursive=True))
            paths.extend(hits if hits else [pat])
        if not paths:
            raise SystemExit(f"no documents matched: {a.docs}")
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
        tok.model_max_length = 10 ** 9
        seen = set()
        for path in paths:
            if path in seen or not os.path.isfile(path):
                continue
            seen.add(path)
            try:
                text = open(path, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            ids = tok(text, add_special_tokens=False)["input_ids"][: a.doc_len]
            if len(ids) < a.min_len:
                continue
            docs.append((path, np.asarray(ids, dtype=np.int64)))
            if a.max_docs and len(docs) >= a.max_docs:
                break
    else:
        from gtcausal.data import load_token_store
        data = load_token_store(a.data_dir, "val")
        step = a.doc_len
        for i in range(0, len(data) - step + 1, step):
            docs.append((f"val_bin@{i}", data.slice_np(i, step).astype(np.int64)))
            if a.max_docs and len(docs) >= a.max_docs:
                break
    if not docs:
        raise SystemExit("no documents long enough to evaluate")
    return docs


@torch.no_grad()
def eval_doc(model, ids: np.ndarray, chunk: int, buckets, device):
    T = len(ids)
    x_all = torch.from_numpy(ids).to(device)
    state = model.init_stream_state()
    sums = [0.0] * (len(buckets) - 1)
    counts = [0] * (len(buckets) - 1)
    pos = 0
    while pos < T - 1:
        end = min(T - 1, pos + chunk)
        logits, state = model.forward_chunk(x_all[pos:end].unsqueeze(0), state)
        targets = x_all[pos + 1:end + 1]
        loss = F.cross_entropy(logits[0].float(), targets, reduction="none").cpu().numpy()
        tpos = np.arange(pos + 1, end + 1)
        for b in range(len(buckets) - 1):
            sel = (tpos >= buckets[b]) & (tpos < buckets[b + 1])
            if sel.any():
                sums[b] += float(loss[sel].sum())
                counts[b] += int(sel.sum())
        pos = end
    return sums, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["gt", "b1", "b2", "b3"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", nargs="*", default=None,
                    help="text/code files or globs (GPT-2 tokenized); default = data_dir/val.bin windows")
    ap.add_argument("--data_dir", default="data/smoke")
    ap.add_argument("--doc_len", type=int, default=4096)
    ap.add_argument("--min_len", type=int, default=256)
    ap.add_argument("--max_docs", type=int, default=None)
    ap.add_argument("--prefill_chunk", type=int, default=512)
    ap.add_argument("--build_ctx", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--d_model", type=int, default=96)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--linear_attn_chunk_size", type=int, default=64)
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
    a = ap.parse_args()

    if a.model == "gt":
        if a.tree_context:
            raise SystemExit("streaming eval currently supports tree-off GT arms only: pass --no-tree_context")
        if a.associative_mem_state > 0 and a.associative_mem_chunk_size <= 0:
            raise SystemExit("streaming eval with memory requires --associative_mem_chunk_size > 0")
        if a.local_attn_block > 0:
            raise SystemExit("streaming eval does not support --local_attn_block yet")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = a.device or ("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = build(a.model, a).to(device).eval()
    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt))

    docs = load_docs(a)
    max_len = max(len(ids) for _, ids in docs)
    buckets = [b for b in DEFAULT_BUCKETS if b < max_len] + [max_len]
    sums = [0.0] * (len(buckets) - 1)
    counts = [0] * (len(buckets) - 1)
    per_doc = []
    t0 = time.time()
    total_tokens = 0
    for name, ids in docs:
        s, c = eval_doc(model, ids, a.prefill_chunk, buckets, device)
        for b in range(len(sums)):
            sums[b] += s[b]
            counts[b] += c[b]
        n = sum(c)
        total_tokens += n
        per_doc.append({"name": name, "tokens": int(len(ids)), "eval_tokens": int(n),
                        "loss": float(sum(s) / n) if n else None})
        print(f"doc {os.path.basename(name)} tokens={len(ids)} loss={per_doc[-1]['loss']:.4f}", flush=True)
    wall = time.time() - t0
    total_n = sum(counts)
    result = {
        "model": a.model,
        "checkpoint": a.checkpoint,
        "config": {k: getattr(a, k) for k in (
            "d_model", "n_layers", "n_heads", "gate_form", "window", "tree_context",
            "linear_attn_chunk_size",
            "associative_mem_state", "associative_mem_heads", "associative_mem_decay",
            "associative_mem_decay_half_life_min", "associative_mem_decay_half_life_max",
            "associative_mem_chunk_size", "associative_mem_rule", "sliding_attn_window",
            "sliding_attn_heads", "n_loops", "loop_li_heads")},
        "doc_len": a.doc_len, "prefill_chunk": a.prefill_chunk,
        "num_docs": len(docs), "eval_tokens": total_n,
        "overall_loss": sum(sums) / total_n if total_n else None,
        "wall_s": wall, "tok_s": total_tokens / wall if wall > 0 else None,
        "buckets": [{"start": buckets[i], "end": buckets[i + 1],
                     "loss": sums[i] / counts[i] if counts[i] else None,
                     "tokens": counts[i]} for i in range(len(sums))],
        "docs": per_doc,
    }
    print(json.dumps({k: result[k] for k in ("model", "num_docs", "eval_tokens", "overall_loss",
                                             "wall_s", "tok_s", "buckets")}, indent=2))
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
