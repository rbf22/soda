"""Direction 3 (two-register) test: Convex Direction + log(1+m) Additive Mass.

Each tree summary carries two registers:
  - direction (D-dim): the usual convex merge (Form A/B) -- keeps length-robust routing
  - mass (scalar, nonneg): summed WITHOUT normalization across children, then read out
    as log(1 + m). The sum is N-independent, so counts/sums are recovered (Deep Sets
    sum-universality), while the convex direction still lives in the leaf convex hull
    (Prop. 1 preserved).

Test: does this restore count@N256 (which the convex tree fails) while keeping
select@N1024 = 1.00?
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from gtcausal.tree import make_merge, next_power_of_two  # noqa: E402
from synthetic_stress.stress import TASKS, VOCAB  # noqa: E402


class TwoRegisterTree(nn.Module):
    def __init__(self, d_model, n_classes, gate_form="A"):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d_model)
        self.leaf = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.mass_proj = nn.Linear(d_model, 1)
        cfg = type("C", (), {})()
        cfg.d_model = d_model
        cfg.gate_form = gate_form
        cfg.merge_mlp = False
        cfg.merge_mlp_ratio = 4
        cfg.b_override_init = 0.2
        self.merge = make_merge(cfg)
        self.readout = nn.Sequential(nn.Linear(d_model + 1, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, n_classes))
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
        u = self.leaf(self.emb(x))                     # [B, Np, d] direction
        m = F.softplus(self.mass_proj(u))              # [B, Np, 1] nonneg mass
        L = Np.bit_length() - 1
        S, M = u, m
        for l in range(1, L + 1):
            S = self.merge(l, S[:, 0::2], S[:, 1::2])  # convex direction
            M = M[:, 0::2] + M[:, 1::2]                # additive mass
        h = torch.cat([S[:, 0], torch.log1p(M[:, 0])], dim=-1)  # [B, d+1]
        return self.readout(h)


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
def acc(model, task_fn, N, batch, seed, n_classes, n_batches=200):
    model.eval()
    c = t = 0
    for i in range(n_batches):
        x, y = task_fn(batch, N, 10_000 + i)
        c += (model(x).argmax(-1) == y).sum().item()
        t += y.numel()
    return c / t


def main():
    d, batch, steps = 64, 128, 800
    out = []
    for task_name in ("select", "count", "sum"):
        task_fn, n_classes = TASKS[task_name]
        model = TwoRegisterTree(d, n_classes, gate_form="A")
        train(model, task_fn, steps, batch, 0, Ns=64)
        for N in (64, 256, 1024):
            a = acc(model, task_fn, N, batch, 0, n_classes)
            out.append({"task": task_name, "N": N, "acc": round(a, 3)})
            print(f"two-register {task_name:6s} acc@N{N}={a:.3f} (chance={1/n_classes:.2f})", flush=True)
    os.makedirs("results", exist_ok=True)
    import json

    json.dump(out, open("results/two_register.json", "w"), indent=2)
    print("wrote results/two_register.json")


if __name__ == "__main__":
    main()
