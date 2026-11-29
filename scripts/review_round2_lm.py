#!/usr/bin/env python3
"""Review round 2 (LM): multi-seed counting key configs + one d=256/4L point."""
import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from probe_merge_in_lm import counting_batch, eval_acc  # noqa: E402


def train(model, Ls, steps, batch, seed, device):
    if isinstance(Ls, int):
        Ls = [Ls]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for s in range(steps):
        x = counting_batch(batch, Ls[s % len(Ls)], seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def run(d, layers, curriculum, seeds, device, steps=800):
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        cfg = GTCausalConfig(vocab_size=22, d_model=d, n_layers=layers, gate_form="sum",
                             swiglu_mlp=True, merge_mlp=False, max_train_len=258)
        model = GTCausalLM(cfg).to(device)
        Ls = 34 if curriculum == "fixed" else [18, 34, 66, 130]
        train(model, Ls, steps, 64, seed, device)
        row = {"d_model": d, "n_layers": layers, "curriculum": curriculum, "seed": seed}
        for N in (32, 128, 256):
            row[f"acc@N{N}"] = eval_acc(model, 64, N + 2, 0, device, n_batches=50)
        rows.append(row)
        print(row, flush=True)
    return rows


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    all_rows = []
    all_rows += run(128, 2, "fixed", (0, 1, 2), device)
    all_rows += run(128, 2, "cycled", (0, 1, 2), device)
    all_rows += run(256, 4, "cycled", (0,), device)  # one point to close the depth/scale story
    os.makedirs("results", exist_ok=True)
    json.dump(all_rows, open("results/review_round2_lm.json", "w"), indent=2)


if __name__ == "__main__":
    main()
