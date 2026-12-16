#!/usr/bin/env python3
"""Capacity probe: does associative-memory rank (state) scale recall capacity?

Tests MQAR recall at increasing pair counts under the mem-v3 config
(pna + qkv_norm + value_norm + unit count register), across assoc state sizes.
Trains with a short->long curriculum (cycled L) and evals at multiple lengths.

This is the first "combination" test in the 256K capacity track: it isolates the
recall-spine lever (state scaling) now that QKV-norm bounds the readout, and checks
whether rank-s is the capacity bottleneck (rank-16 should cap below 32-pair recall).

usage:
  PYTHONPATH=src:scripts python3 scripts/probe_capacity.py \
      --states 16,64,128 --eval_pairs 8,16,32 --steps 5000 --seeds 0
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from probe_recall_count import make_mqar  # noqa: E402

N_KEYS, N_VALUES = 64, 4  # up to 64 key->value pairs; chance = 1/4 = 0.25 (easy readout)


def build(d, n_layers, ctx, state):
    return GTCausalLM(GTCausalConfig(
        vocab_size=N_KEYS + N_VALUES, d_model=d, n_layers=n_layers, max_train_len=ctx,
        gate_form="pna", swiglu_mlp=True, merge_mlp=False,
        associative_mem_state=state, associative_mem_mode="global",
        associative_mem_qk_norm=True, associative_mem_value_norm=True,
        associative_mem_count=True, associative_mem_count_mode="unit",
        associative_mem_count_readout="saturating"))


def train(model, fn, Ls, steps, batch, lr, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for s in range(steps):
        L = Ls[s % len(Ls)]
        x = fn(batch, L, seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def acc(model, fn, L, batch, device, n_batches=20):
    model.eval()
    c = t = 0
    for i in range(n_batches):
        x = fn(batch, L, 10_000 + i).to(device)
        pred = model(x)[:, -2].argmax(-1)
        c += (pred == x[:, -1]).sum().item()
        t += batch
    return c / t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--states", default="16,64,128")
    ap.add_argument("--eval_pairs", default="8,16,32,64")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results/probe_capacity.json")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    states = [int(s) for s in args.states.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    eval_pairs = [int(p) for p in args.eval_pairs.split(",")]
    eval_Ls = [2 * p + 2 for p in eval_pairs]
    # MQAR only trains stably at 4 pairs (short); capacity = how far recall GENERALIZES from
    # there. Cycled curricula up to 64 pairs poison it. Train at L=10 fixed, eval at all pairs.
    train_Ls = [10]
    ctx = max(eval_Ls)
    fn = make_mqar(N_KEYS, N_VALUES)

    rows = []
    os.makedirs("results", exist_ok=True)

    def save():
        json.dump(rows, open(args.out, "w"), indent=2)

    for state in states:
        row = {"state": state, "steps": args.steps, "seeds": seeds,
               "d_model": args.d_model, "n_layers": args.n_layers}
        for seed in seeds:
            torch.manual_seed(seed)
            m = build(args.d_model, args.n_layers, ctx, state).to(device)
            train(m, fn, train_Ls, args.steps, args.batch, args.lr, seed, device)
            accs = {p: round(acc(m, fn, 2 * p + 2, args.batch, device), 4) for p in eval_pairs}
            key = f"mqar_pairs_seed{seed}"
            row[key] = accs
            print(json.dumps({"state": state, "seed": seed, **{f"mqar_{p}": a for p, a in accs.items()}},
                             sort_keys=True), flush=True)
        # mean across seeds per pair count
        for p in eval_pairs:
            vals = [row[f"mqar_pairs_seed{s}"][p] for s in seeds]
            row[f"mqar_{p}_mean"] = round(sum(vals) / len(vals), 4)
        rows.append(row)
        save()
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
