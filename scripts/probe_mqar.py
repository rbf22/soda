#!/usr/bin/env python3
"""MQAR at a less under-trained scale (reviewer follow-up).

Earlier MQAR (d=64, 2L, 800 steps) was inconclusive: even Transformer stayed at
chance. This runs d=96, 3L, 2000 steps for convex/sum/tanh + Transformer.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from baselines import TransformerLM  # noqa: E402
from probe_recall_count import make_mqar  # noqa: E402

N_KEYS, N_VALUES = 32, 16
VOCAB = N_KEYS + N_VALUES


def build(kind, d, layers, ctx):
    if kind == "transformer":
        return TransformerLM(VOCAB, d, layers, 4, ctx)
    return GTCausalLM(GTCausalConfig(vocab_size=VOCAB, d_model=d, n_layers=layers,
                                     gate_form=kind, swiglu_mlp=True, merge_mlp=False,
                                     max_train_len=ctx))


def train(model, task_fn, L, steps, batch, lr, device):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for s in range(steps):
        x = task_fn(batch, L, s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def acc(model, task_fn, L, batch, device, n_batches=100):
    model.eval()
    c = t = 0
    for i in range(n_batches):
        x = task_fn(batch, L, 10_000 + i).to(device)
        pred = model(x)[:, -2].argmax(-1)
        c += (pred == x[:, -1]).sum().item()
        t += batch
    return c / t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=96)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")

    task_fn = make_mqar(N_KEYS, N_VALUES)
    L_train, L_eval = 2 * 8 + 2, 2 * 32 + 2
    results = []
    for kind in ("A", "sum", "tanh", "transformer"):
        torch.manual_seed(0)
        model = build(kind, args.d_model, args.n_layers, L_eval).to(device)
        train(model, task_fn, L_train, args.steps, args.batch, 3e-4, device)
        row = {"model": kind,
               "acc_8pairs": round(acc(model, task_fn, L_train, args.batch, device), 3),
               "acc_32pairs": round(acc(model, task_fn, L_eval, args.batch, device), 3)}
        results.append(row)
        print(row, flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/mqar.json", "w"), indent=2)


if __name__ == "__main__":
    main()
