"""Minimal recurrent-register test: convex tree (routing) + gated linear recurrence
(sequential state).

Hypothesis: a learned gated recurrence running alongside the *convex* merge carries
the unnormalized sequential state (count/sum), filling the one cell no single merge
fills -- 1.00 counting AND 1.00 length-robust selection at the same time.

Model (sequence classifier):
  - tree path: leaf -> convex merge contraction -> root        (routing / selection)
  - recurrent path: h_t = g_t * h_{t-1} + b_t over the leaves  (unnormalized count/state)
  - readout: MLP([root ; h_T])

Compared against the known merge results (convex / sum / tanh) on select / count / sum.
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


class RecurrentTree(nn.Module):
    def __init__(self, d, n_classes, state_dim=None, gated=True):
        super().__init__()
        self.gated = gated
        self.state_dim = state_dim or d
        self.emb = nn.Embedding(VOCAB, d)
        self.leaf = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.merge = MergeA(d)  # convex, for routing
        self.recur_in = nn.Linear(d, self.state_dim)
        self.recur_gate = nn.Linear(d, self.state_dim) if gated else None
        self.readout = nn.Sequential(nn.Linear(d + self.state_dim, 4 * d), nn.GELU(), nn.Linear(4 * d, n_classes))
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
        u = self.leaf(self.emb(x))  # [B, Np, d]

        # convex tree contraction -> root
        S = u
        L = Np.bit_length() - 1
        for l in range(1, L + 1):
            S = self.merge(l, S[:, 0::2], S[:, 1::2])
        root = S[:, 0]  # [B, d]

        # gated linear recurrence over leaves -> final state
        h = torch.zeros(B, self.state_dim, device=x.device, dtype=u.dtype)
        for t in range(Np):
            b = self.recur_in(u[:, t])
            if self.gated:
                g = torch.sigmoid(self.recur_gate(u[:, t]))
                h = g * h + b
            else:
                h = h + b

        return self.readout(torch.cat([root, h], dim=-1))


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
    for name, gated, state_dim in (("recur_gated", True, d), ("recur_sum", False, d)):
        for task_name in ("select", "count", "sum"):
            task_fn, n_classes = TASKS[task_name]
            model = RecurrentTree(d, n_classes, state_dim=state_dim, gated=gated)
            train(model, task_fn, steps, batch, 0, Ns=[16, 32, 64, 128, 256])  # cycled-N
            row = {"model": name, "task": task_name}
            for N in (64, 256, 1024):
                row[f"acc@N{N}"] = round(acc(model, task_fn, N, batch, 0), 3)
            results.append(row)
            print(f"{name:12s} {task_name:6s} | " + " ".join(f"N{n}={row[f'acc@N{n}']}" for n in (64, 256, 1024)), flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/recurrent_tree.json", "w"), indent=2)
    print("\nwrote results/recurrent_tree.json")


if __name__ == "__main__":
    main()
