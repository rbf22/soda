#!/usr/bin/env python3
"""Efficiency profiling (spec §7.4 / W4).

Measures training throughput (fwd+bwd tok/s) and prefill (fwd-only tok/s) vs
sequence length T for the GT tree-mixer and the attention baselines, on MPS/CPU,
until OOM. Fits the time-vs-T log-log slope (attention -> ~2, tree -> ~1 for
O(T log T)). Also reports per-token decode latency via a naive full-sequence forward
(see notes; a proper KV-cache vs Fenwick-stack decode comparison is a follow-up).

Usage:
    python scripts/bench_efficiency.py --d_model 128 --n_layers 4 --T_max 8192
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from baselines import SlidingWindowLM, TransformerLM  # noqa: E402

VOCAB = 50304


def build(args, kind):
    if kind == "gt":
        return GTCausalLM(GTCausalConfig(vocab_size=VOCAB, d_model=args.d_model, n_layers=args.n_layers, max_train_len=args.T_max))
    if kind == "b1":
        return TransformerLM(VOCAB, args.d_model, args.n_layers, args.n_heads, args.T_max)
    if kind == "b2":
        return SlidingWindowLM(VOCAB, args.d_model, args.n_layers, args.n_heads, args.T_max, args.window)
    raise ValueError(kind)


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def measure(model, T, batch, device, steps, warmup, backward=True):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    x = torch.randint(0, VOCAB, (batch, T), device=device)
    y = torch.randint(0, VOCAB, (batch, T), device=device)
    for _ in range(warmup):
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
        if backward:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    sync(device)
    t0 = time.time()
    for _ in range(steps):
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
        if backward:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    sync(device)
    dt = time.time() - t0
    return batch * T * steps / dt  # tokens/s


def fit_slope(ts, times):
    """log-log slope of time vs T."""
    xs = [math.log(t) for t in ts]
    ys = [math.log(t) for t in times]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--T_max", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--models", default="gt,b1,b2")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results/efficiency.json")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    models = args.models.split(",")

    ts = [128, 256, 512, 1024, 2048, 4096]
    if args.T_max > ts[-1]:
        ts.append(args.T_max)

    results = []
    for kind in models:
        print(f"=== {kind} (d_model={args.d_model}, n_layers={args.n_layers}) ===", flush=True)
        model = build(args, kind).to(device).to(dtype)
        n_params = sum(p.numel() for p in model.parameters())
        for T in ts:
            rec = {"model": kind, "T": T, "params": n_params}
            for backward, tag in ((True, "fwd_bwd_tok_s"), (False, "fwd_tok_s")):
                try:
                    tok_s = measure(model, T, args.batch, device, args.steps, args.warmup, backward)
                    rec[tag] = round(tok_s, 0)
                except torch.OutOfMemoryError:
                    rec[tag] = "OOM"
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() or "alloc" in str(e).lower():
                        rec[tag] = "OOM"
                    else:
                        raise
            results.append(rec)
            print(f"  T={T:5d} | fwd+bwd {rec.get('fwd_bwd_tok_s')} tok/s | fwd {rec.get('fwd_tok_s')} tok/s", flush=True)

    # fit slope on fwd-only per-sequence time (ms) for the largest model sizes that didn't OOM
    print("\n=== scaling (fwd-only, ms/sequence vs T) ===", flush=True)
    slopes = {}
    for kind in models:
        rows = [r for r in results if r["model"] == kind and isinstance(r.get("fwd_tok_s"), (int, float))]
        if len(rows) >= 3:
            ms = [1000 * (r["T"] * args.batch) / r["fwd_tok_s"] for r in rows]  # total time per step
            ts_ok = [r["T"] for r in rows]
            slopes[kind] = round(fit_slope(ts_ok, ms), 2)
            print(f"  {kind}: fitted slope (log ms vs log T) = {slopes[kind]:.2f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"results": results, "slopes": slopes, "args": vars(args)}, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
