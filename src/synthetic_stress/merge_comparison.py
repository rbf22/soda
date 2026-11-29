"""Merge-level comparison for counting (task 2 / Direction 3 vs LimeTree).

Compares, at the sequence-classifier level (clean isolation of the merge), three
merge designs on `select` / `count` / `sum` (N_train=64 -> eval 64/256/1024):

  convex         pure convex merge (Form A). Baseline: cannot count (Phase 0).
  tanh_residual  LimeTree-style: convex merge -> h + tanh(beta)*MLP(h) -> RMSNorm,
                 beta init 0.15. Bounded non-convex residual FFN inside every merge.
  two_register   Convex direction + additive mass read out as log(1+m). Unnormalized.

Question: does tanh_residual restore counting (by encoding K as a *direction* through
RMSNorm), or does the normalization still destroy the unnormalized count -- in which
case two_register is the cleaner, provable fix?
"""
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from gtcausal.tree import RMSNorm, MergeA, MergePNA, MergeSum, MergeSumRMSNorm, MergeSumScaled, next_power_of_two  # noqa: E402
from synthetic_stress.stress import TASKS, VOCAB  # noqa: E402


class MergeTanhResidual(nn.Module):
    """LimeTree Eq. 14/24: h_out = RMSNorm(h_merged + tanh(beta) * MLP(h_merged))."""

    def __init__(self, d, beta_init=0.15):
        super().__init__()
        self.convex = MergeA(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.beta = nn.Parameter(torch.tensor(beta_init))
        self.norm = RMSNorm(d)

    def forward(self, level, a, b):
        h = self.convex(level, a, b)
        return self.norm(h + torch.tanh(self.beta) * self.mlp(h))


class MergeClassifier(nn.Module):
    def __init__(self, d, n_classes, merge_type):
        super().__init__()
        self.merge_type = merge_type
        self.emb = nn.Embedding(VOCAB, d)
        self.leaf = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        if merge_type == "convex":
            self.merge = MergeA(d)
        elif merge_type == "sum_merge":
            self.merge = MergeSum(d)
        elif merge_type == "sum_scaled":
            self.merge = MergeSumScaled(d)
        elif merge_type == "sum_rmsnorm":
            self.merge = MergeSumRMSNorm(d)
        elif merge_type == "pna":
            self.merge = MergePNA(d)
        elif merge_type == "tanh_residual":
            self.merge = MergeTanhResidual(d)
        elif merge_type == "two_register":
            self.merge = MergeA(d)
            self.mass_proj = nn.Linear(d, 1)
            nn.init.zeros_(self.mass_proj.weight)
            nn.init.constant_(self.mass_proj.bias, -1.0)  # masses start at exactly 0
        else:
            raise ValueError(merge_type)
        d_in = d + 1 if merge_type == "two_register" else d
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
        M = torch.relu(self.mass_proj(u)) if self.merge_type == "two_register" else None
        L = Np.bit_length() - 1
        S = u
        for l in range(1, L + 1):
            S = self.merge(l, S[:, 0::2], S[:, 1::2])
            if M is not None:
                M = M[:, 0::2] + M[:, 1::2]
        root = S[:, 0]
        if M is not None:
            root = torch.cat([root, torch.log1p(M[:, 0])], dim=-1)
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
    train_modes = {"N64": 64, "cycled": [16, 32, 64, 128, 256]}
    for merge_type in ("convex", "tanh_residual", "two_register"):
        for task_name in ("select", "count", "sum"):
            task_fn, n_classes = TASKS[task_name]
            for train_name, Ns in train_modes.items():
                model = MergeClassifier(d, n_classes, merge_type)
                train(model, task_fn, steps, batch, 0, Ns=Ns)
                row = {"merge": merge_type, "task": task_name, "train": train_name}
                for N in (64, 256, 1024):
                    a = acc(model, task_fn, N, batch, 0)
                    row[f"acc@N{N}"] = round(a, 3)
                results.append(row)
                print(
                    f"{merge_type:14s} {task_name:6s} [{train_name:6s}] | "
                    + " ".join(f"N{n}={row[f'acc@N{n}']}" for n in (64, 256, 1024)),
                    flush=True,
                )

    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/merge_comparison.json", "w"), indent=2)
    print("\nwrote results/merge_comparison.json")


if __name__ == "__main__":
    main()
