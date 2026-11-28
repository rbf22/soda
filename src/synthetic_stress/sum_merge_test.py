"""Simpler counting fixes (Deep Sets sum-pooling) vs the two-register.

Tests two "minimal change" solutions to the convex-merge counting collapse:
  sum_merge     replace the convex merge with an unnormalized additive merge
                (parent = left + g*right, g in (0,1)) -- Deep Sets sum-pooling.
  sum_bypass    keep the convex tree for routing, but feed sum(leaves) to the readout.

Compared on select / count / sum (train N64 and cycled-N, eval 64/256/1024).
"""
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from gtcausal.tree import MergeA, next_power_of_two  # noqa: E402
from synthetic_stress.stress import TASKS, VOCAB  # noqa: E402


class MergeSum(nn.Module):
    """Unnormalized additive merge (sum-pooling)."""

    def __init__(self, d):
        super().__init__()
        self.gate = nn.Linear(2 * d, d)

    def forward(self, level, a, b):
        g = torch.sigmoid(self.gate(torch.cat([a, b], dim=-1)))
        return a + g * b


class Classifier(nn.Module):
    def __init__(self, d, n_classes, merge_type):
        super().__init__()
        self.merge_type = merge_type
        self.emb = nn.Embedding(VOCAB, d)
        self.leaf = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.merge = MergeSum(d) if merge_type == "sum_merge" else MergeA(d)
        d_in = 2 * d if merge_type == "sum_bypass" else d
        self.readout = nn.Sequential(nn.Linear(d_in, 4 * d), nn.GELU(), nn.Linear(4 * d, n_classes))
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
        leaf_sum = u.sum(dim=1)  # [B, d]
        L = Np.bit_length() - 1
        S = u
        for l in range(1, L + 1):
            S = self.merge(l, S[:, 0::2], S[:, 1::2])
        root = S[:, 0]
        if self.merge_type == "sum_bypass":
            root = torch.cat([root, leaf_sum], dim=-1)
        return self.readout(root)


def train(model, task_fn, steps, batch, seed, lr=3e-4, Ns=64):
    if isinstance(Ns, int):
        Ns = [Ns]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for s in range(steps):
        N = Ns[s % len(Ns)]
        x, y = task_fn(batch, N, seed + s)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def acc(model, task_fn, N, batch, seed, n_batches=200):
    model.eval()
    c = t = 0
    for i in range(n_batches):
        x, y = task_fn(batch, N, 10_000 + i)
        c += (model(x).argmax(-1) == y).sum().item()
        t += y.numel()
    return c / t


def main():
    d, batch, steps = 64, 128, 800
    results = []
    for merge_type in ("sum_merge", "sum_bypass"):
        for task_name in ("select", "count", "sum"):
            task_fn, n_classes = TASKS[task_name]
            for train_name, Ns in (("N64", 64), ("cycled", [16, 32, 64, 128, 256])):
                model = Classifier(d, n_classes, merge_type)
                train(model, task_fn, steps, batch, 0, Ns=Ns)
                row = {"merge": merge_type, "task": task_name, "train": train_name}
                for N in (64, 256, 1024):
                    row[f"acc@N{N}"] = round(acc(model, task_fn, N, batch, 0), 3)
                results.append(row)
                print(
                    f"{merge_type:11s} {task_name:6s} [{train_name:6s}] | "
                    + " ".join(f"N{n}={row[f'acc@N{n}']}" for n in (64, 256, 1024)),
                    flush=True,
                )

    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/sum_merge_test.json", "w"), indent=2)
    print("\nwrote results/sum_merge_test.json")


if __name__ == "__main__":
    main()
