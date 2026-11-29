#!/usr/bin/env python3
"""Efficiency profiling (spec §7.4 / W4), with repeats, memory, and slope SE.

Measures training throughput (fwd+bwd tok/s) and prefill (fwd-only tok/s) vs T,
on MPS/CPU/CUDA until OOM. Reports mean±std over repeats, peak allocated memory,
and a log-log time-vs-T slope with standard error.
"""
import argparse
import json
import math
import os
import statistics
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
        return GTCausalLM(GTCausalConfig(vocab_size=VOCAB, d_model=args.d_model, n_layers=args.n_layers,
                                         max_train_len=args.T_max, gate_form=args.gate_form,
                                         leaf_mlp_hidden=args.leaf_mlp_hidden,
                                         gate_mlp_hidden=args.gate_mlp_hidden))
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


def peak_memory(device):
    if device == "mps":
        return max(torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()) / 1e6
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def measure(model, T, batch, device, steps, warmup, backward=True, repeats=3):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    x = torch.randint(0, VOCAB, (batch, T), device=device)
    y = torch.randint(0, VOCAB, (batch, T), device=device)

    def one_step():
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
        if backward:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    for _ in range(warmup):
        one_step()
    sync(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    dts = []
    for _ in range(repeats):
        sync(device)
        t0 = time.time()
        for _ in range(steps):
            one_step()
        sync(device)
        dts.append(time.time() - t0)

    mean_dt = statistics.mean(dts)
    std_dt = statistics.stdev(dts) if len(dts) > 1 else 0.0
    tok_s = batch * T * steps / mean_dt
    tok_s_std = tok_s * std_dt / mean_dt if mean_dt else 0.0
    return tok_s, tok_s_std, peak_memory(device)


def fit_slope(ts, times):
    """OLS log-log slope and its standard error."""
    xs = [math.log(t) for t in ts]
    ys = [math.log(t) for t in times]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    slope = num / den if den else float("nan")
    if den == 0:
        return slope, float("nan")
    residuals = [ys[i] - (my + slope * (xs[i] - mx)) for i in range(n)]
    sse = sum(r * r for r in residuals)
    se = math.sqrt((sse / max(1, n - 2)) / den) if n > 2 else float("nan")
    return slope, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--gate_form", default="A")
    ap.add_argument("--leaf_mlp_hidden", type=int, default=0)
    ap.add_argument("--gate_mlp_hidden", type=int, default=0)
    ap.add_argument("--T_max", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--models", default="gt,b1,b2")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results/efficiency.json")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    models = args.models.split(",")

    ts = [t for t in (128, 256, 512, 1024, 2048, 4096) if t <= args.T_max]
    if args.T_max >= 128 and args.T_max not in ts:
        ts.append(args.T_max)
    ts = sorted(set(ts))

    results = []
    for kind in models:
        print(f"=== {kind} (d_model={args.d_model}, n_layers={args.n_layers}) ===", flush=True)
        model = build(args, kind).to(device).to(dtype)
        n_params = sum(p.numel() for p in model.parameters())
        for T in ts:
            rec = {"model": kind, "T": T, "params": n_params}
            for backward, tag in ((True, "fwd_bwd_tok_s"), (False, "fwd_tok_s")):
                try:
                    tok_s, tok_s_std, mem = measure(model, T, args.batch, device, args.steps,
                                                    args.warmup, backward, args.repeats)
                    rec[tag] = round(tok_s, 0)
                    rec[tag + "_std"] = round(tok_s_std, 0)
                    rec[tag + "_peak_mem_mb"] = round(mem, 1)
                except torch.OutOfMemoryError:
                    rec[tag] = "OOM"
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() or "alloc" in str(e).lower():
                        rec[tag] = "OOM"
                    else:
                        raise
            results.append(rec)
            print(f"  T={T:5d} | fwd+bwd {rec.get('fwd_bwd_tok_s')}±{rec.get('fwd_bwd_tok_s_std')} tok/s "
                  f"| fwd {rec.get('fwd_tok_s')}±{rec.get('fwd_tok_s_std')} tok/s "
                  f"| mem {rec.get('fwd_bwd_tok_s_peak_mem_mb')} MB", flush=True)

    print("\n=== scaling (fwd-only, log ms vs log T) ===", flush=True)
    slopes = {}
    for kind in models:
        rows = [r for r in results if r["model"] == kind and isinstance(r.get("fwd_tok_s"), (int, float))]
        if len(rows) >= 3:
            ms = [1000 * (r["T"] * args.batch) / r["fwd_tok_s"] for r in rows]
            ts_ok = [r["T"] for r in rows]
            slope, se = fit_slope(ts_ok, ms)
            slopes[kind] = {"slope": round(slope, 3), "stderr": round(se, 3)}
            print(f"  {kind}: slope={slope:.3f} ± {se:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"results": results, "slopes": slopes, "args": vars(args)}, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
