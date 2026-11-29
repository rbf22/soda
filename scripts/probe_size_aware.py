#!/usr/bin/env python3
"""Reviewer idea #1: convex merge + subtree size in the readout.

A convex root stores proportions (K/N). If the readout also sees log(1+N), it can
learn to recover K. Test counting and selection before wiring the size channel into
the causal LM.
"""
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal.tree import MergeA, next_power_of_two  # noqa: E402
from synthetic_stress.stress import TASKS, VOCAB  # noqa: E402


class SizeAwareTree(nn.Module):
    def __init__(self, d, n_classes):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.leaf = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.merge = MergeA(d)
        self.readout = nn.Sequential(nn.Linear(d + 1, 4 * d), nn.GELU(), nn.Linear(4 * d, n_classes))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, x):
        B, N = x.shape
        Np = next_power_of_two(N)
        if Np != N:
            x = F.pad(x, (0, Np - N), value=0)
        u = self.leaf(self.emb(x))
        S = u
        for l in range(1, Np.bit_length()):
            S = self.merge(l, S[:, 0::2], S[:, 1::2])
        root = S[:, 0]
        log_size = torch.log1p(torch.tensor(float(N), device=x.device)).view(1, 1).expand(B, 1)
        return self.readout(torch.cat([root, log_size], dim=-1))


def train(model, task_fn, steps, batch, seed, Ns):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for s in range(steps):
        x, y = task_fn(batch, Ns[s % len(Ns)], seed + s)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def acc(model, task_fn, N, batch, n_batches=50):
    model.eval()
    c = t = 0
    for i in range(n_batches):
        x, y = task_fn(batch, N, 10_000 + i)
        c += (model(x).argmax(-1) == y).sum().item()
        t += y.numel()
    return c / t


def main():
    d, batch, steps = 128, 128, 800
    results = []
    for task in ("count", "count_multitype", "select"):
        task_fn, n_classes = TASKS[task]
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            model = SizeAwareTree(d, n_classes)
            train(model, task_fn, steps, batch, seed, [16, 32, 64, 128, 256])
            row = {"task": task, "seed": seed}
            for N in ((64, 256, 1024) if task != "select" else (1024, 2048, 4096, 8192)):
                row[f"acc@N{N}"] = round(acc(model, task_fn, N, batch), 3)
            results.append(row)
            print(row, flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/size_aware.json", "w"), indent=2)


if __name__ == "__main__":
    main()
