#!/usr/bin/env python3
"""Reviewer follow-up: ablate width, depth, and curriculum separately for sum-merge
counting in the causal LM."""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from probe_merge_in_lm import counting_batch, eval_acc  # noqa: E402


def train(model, Ls, steps, batch, lr, seed, device):
    if isinstance(Ls, int):
        Ls = [Ls]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for s in range(steps):
        L = Ls[s % len(Ls)]
        x = counting_batch(batch, L, seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d_models", default="64,128", help="comma-separated widths (256 dropped for time)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    d_models = tuple(int(x) for x in args.d_models.split(","))

    results = []
    for d in d_models:
        for layers in (2, 4):
            for curriculum in ("fixed", "cycled"):
                torch.manual_seed(0)
                cfg = GTCausalConfig(vocab_size=22, d_model=d, n_layers=layers, gate_form="sum",
                                     swiglu_mlp=True, merge_mlp=False, max_train_len=258)
                model = GTCausalLM(cfg).to(device)
                Ls = 34 if curriculum == "fixed" else [18, 34, 66, 130]
                train(model, Ls, args.steps, args.batch, 3e-4, 0, device)
                row = {"d_model": d, "n_layers": layers, "curriculum": curriculum}
                for N in (32, 128, 256):
                    row[f"acc@N{N}"] = round(eval_acc(model, args.batch, N + 2, 0, device, n_batches=50), 3)
                results.append(row)
                print(row, flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/counting_ablation.json", "w"), indent=2)


if __name__ == "__main__":
    main()
