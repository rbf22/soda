#!/usr/bin/env python3
"""Reviewer idea #5: Fenwick prefix attention in the causal LM.

Tests whether content-based attention over O(log N) prefix blocks improves long-range
selection (one signal token + query) without hurting counting.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from probe_merge_in_lm import counting_batch, eval_acc  # noqa: E402

FILLERS, SIG, Q, ANS0 = 16, 16, 17, 18


def select_batch(B, L, seed):
    g = torch.Generator().manual_seed(seed)
    N = L - 2
    x = torch.randint(0, FILLERS, (B, L), generator=g)
    for b in range(B):
        v = int(torch.randint(0, 4, (1,), generator=g).item())
        pos = int(torch.randint(0, N, (1,), generator=g).item())
        x[b, pos] = SIG + v
        x[b, N] = Q
        x[b, N + 1] = ANS0 + v
    return x


def train(model, task_fn, L, steps, batch, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for s in range(steps):
        x = task_fn(batch, L, seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")

    results = []
    for task_name, task_fn, eval_Ns in (
        ("count", counting_batch, (32, 128, 256, 512)),
        ("select", select_batch, (32, 128, 256, 512, 1024)),
    ):
        for gate in ("A", "sum", "sum_rmsnorm"):
            for prefix in (False, True):
                torch.manual_seed(0)
                cfg = GTCausalConfig(vocab_size=22, d_model=96, n_layers=2, gate_form=gate,
                                     swiglu_mlp=True, merge_mlp=False, prefix_attention=prefix,
                                     max_train_len=max(eval_Ns) + 2)
                model = GTCausalLM(cfg).to(device)
                train(model, task_fn, 34, args.steps, args.batch, 0, device)
                row = {"task": task_name, "merge": gate, "prefix_attention": prefix}
                for N in eval_Ns:
                    row[f"acc@N{N}"] = round(eval_acc(model, args.batch, N + 2, 0, device, n_batches=50), 3)
                results.append(row)
                print(row, flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/prefix_attention_probe.json", "w"), indent=2)


if __name__ == "__main__":
    main()
