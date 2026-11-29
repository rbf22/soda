#!/usr/bin/env python3
"""MQAR follow-up: easier task (4 train pairs, 8 keys, 4 values), higher LR, longer schedule.

The previous MQAR left even the Transformer at chance, so it had no valid ceiling.
This version tests whether a simpler setup gives the Transformer a pass signal.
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

N_KEYS, N_VALUES = 8, 4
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
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")

    task_fn = make_mqar(N_KEYS, N_VALUES)
    L_train, L_eval = 2 * 4 + 2, 2 * 8 + 2
    results = []
    for kind in ("A", "sum", "tanh", "transformer"):
        torch.manual_seed(0)
        model = build(kind, 64, 2, L_eval).to(device)
        train(model, task_fn, L_train, args.steps, args.batch, args.lr, device)
        row = {"model": kind,
               "acc_4pairs": round(acc(model, task_fn, L_train, args.batch, device), 3),
               "acc_8pairs": round(acc(model, task_fn, L_eval, args.batch, device), 3)}
        results.append(row)
        print(row, flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/mqar_easy.json", "w"), indent=2)


if __name__ == "__main__":
    main()
