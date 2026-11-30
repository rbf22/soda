#!/usr/bin/env python3
"""Reviewer idea #6: matrix-valued Fenwick associative memory capability probe.

Compares Transformer, RMSNorm-sum tree, tree + Fenwick matrix memory, and tree + global
matrix memory on an easier MQAR (4 train pairs -> 8 eval) and causal selection with
cycled-N training. Includes a Transformer ceiling for both tasks.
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
from probe_prefix_attention import select_batch  # noqa: E402
from probe_merge_in_lm import eval_acc  # noqa: E402

N_KEYS, N_VALUES = 8, 4
MQAR_VOCAB = N_KEYS + N_VALUES


def build(kind, vocab, d, layers, ctx):
    if kind == "transformer":
        return TransformerLM(vocab, d, layers, 4, ctx)
    assoc = 16 if kind in ("fenwick", "global") else 0
    mode = "global" if kind == "global" else "fenwick"
    return GTCausalLM(GTCausalConfig(
        vocab_size=vocab, d_model=d, n_layers=layers, gate_form="sum_rmsnorm",
        swiglu_mlp=True, merge_mlp=False, associative_mem_state=assoc,
        associative_mem_mode=mode, max_train_len=ctx,
    ))


def train(model, task_fn, Ls, steps, batch, lr, seed, device):
    if isinstance(Ls, int):
        Ls = [Ls]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for s in range(steps):
        x = task_fn(batch, Ls[s % len(Ls)], seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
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
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    kinds = ("transformer", "tree", "fenwick", "global")
    results = []

    # MQAR: 4 train pairs, 8 eval pairs
    task_fn = make_mqar(N_KEYS, N_VALUES)
    for kind in kinds:
        torch.manual_seed(0)
        model = build(kind, MQAR_VOCAB, 64, 2, 18).to(device)
        train(model, task_fn, 10, 4000, 64, 1e-3, 0, device)
        row = {"task": "mqar", "model": kind,
               "acc_4pairs": round(acc(model, task_fn, 10, 64, device), 3),
               "acc_8pairs": round(acc(model, task_fn, 18, 64, device), 3)}
        results.append(row)
        print(row, flush=True)

    # Causal selection: cycled N in {16,32,64,128}, eval to 1024
    for kind in kinds:
        torch.manual_seed(0)
        model = build(kind, 22, 96, 2, 1026).to(device)
        train(model, select_batch, [18, 34, 66, 130], 2000, 64, 3e-4, 0, device)
        row = {"task": "select", "model": kind}
        for N in (32, 128, 256, 512, 1024):
            row[f"acc@N{N}"] = round(eval_acc(model, 64, N + 2, 0, device, n_batches=50), 3)
        results.append(row)
        print(row, flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/associative_memory_probe.json", "w"), indent=2)


if __name__ == "__main__":
    main()
