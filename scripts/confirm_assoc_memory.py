#!/usr/bin/env python3
"""Confirm #6: multi-seed MQAR for Fenwick/global memory + LM smoke."""
import json
import os
import statistics
import subprocess
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from probe_recall_count import make_mqar  # noqa: E402

N_KEYS, N_VALUES = 8, 4
VOCAB = N_KEYS + N_VALUES


def build(kind):
    return GTCausalLM(GTCausalConfig(
        vocab_size=VOCAB, d_model=64, n_layers=2, gate_form="sum_rmsnorm",
        swiglu_mlp=True, merge_mlp=False, associative_mem_state=16,
        associative_mem_mode=("global" if kind == "global" else "fenwick"),
        max_train_len=18,
    ))


def train(model, task_fn, device, steps=4000):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for s in range(steps):
        x = task_fn(64, 10, s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def acc(model, task_fn, L, device):
    model.eval()
    c = t = 0
    for i in range(100):
        x = task_fn(64, L, 10_000 + i).to(device)
        pred = model(x)[:, -2].argmax(-1)
        c += (pred == x[:, -1]).sum().item()
        t += 64
    return c / t


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    task_fn = make_mqar(N_KEYS, N_VALUES)
    rows = []
    for kind in ("fenwick", "global"):
        for seed in (1, 2):
            torch.manual_seed(seed)
            model = build(kind).to(device)
            train(model, task_fn, device)
            row = {"model": kind, "seed": seed,
                   "acc_4pairs": acc(model, task_fn, 10, device),
                   "acc_8pairs": acc(model, task_fn, 18, device)}
            rows.append(row)
            print(row, flush=True)
    json.dump(rows, open("results/assoc_memory_mqar_seeds.json", "w"), indent=2)

    # LM smoke (seed 0) for both memory modes
    common = ["--model", "gt", "--gate_form", "sum_rmsnorm", "--d_model", "96",
              "--n_layers", "2", "--ctx", "256", "--batch_size", "16",
              "--max_steps", "600", "--eval_interval", "100", "--eval_iters", "20",
              "--samples", "0", "--seed", "0", "--associative_mem_state", "16"]
    for kind in ("fenwick", "global"):
        out = f"results/smoke_gt_assoc_{kind}"
        subprocess.run([sys.executable, "scripts/train.py", *common,
                        "--associative_mem_mode", kind, "--out_dir", out], check=True)
        d = json.load(open(os.path.join(out, "summary.json")))
        print("LM", kind, "val", d["best_val_loss"], flush=True)


if __name__ == "__main__":
    main()
