"""Phase 0 synthetic stress tests (clean-room).

Tests whether a GTFormer-style tree classifier (binary tree contraction with a
convex merge) can only *select* a salient token, or also *compute* (count / sum /
majority). This directly probes spec concern C3 and stress tests S1/S5.

Models (all sequence classifiers, one label per sequence, like the paper):
  - tree_convex : binary tree contraction, convex merge (Form A), root -> MLP readout
  - tree_concat : same tree, non-convex concat-MLP merge (the "Unbounded" variant)
  - transformer : 2-layer bidirectional encoder, mean-pool -> MLP readout

Tasks (vocab 256; filler IDs [0,200), signal IDs >= 200):
  - select     : 1 signal token carries value v (0..3); label = v  (pure selection)
  - select_d   : S1 -- extra signal-range distractors; still must find the true signal
  - count      : K signal tokens; label = K mod 4
  - sum        : K signal tokens with values 0..3; label = sum(values) mod 4
  - majority   : K signal tokens 0/1; label = majority
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from gtcausal.tree import RMSNorm, make_merge, next_power_of_two  # noqa: E402

VOCAB = 256
FILLER_HI = 200
SIG_LO = 200


# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------
def _rand(g, *shape, hi):
    return torch.randint(0, hi, shape, generator=g)


def task_select(batch, N, seed, distractors=0):
    """1 signal token, label = its value (0..3)."""
    g = torch.Generator().manual_seed(seed)
    x = _rand(g, batch, N, hi=FILLER_HI)
    y = torch.zeros(batch, dtype=torch.long)
    for b in range(batch):
        pos = torch.randperm(N, generator=g)
        v = int(_rand(g, 1, hi=4)[0].item())
        x[b, pos[0]] = SIG_LO + v
        for i in range(distractors):
            x[b, pos[1 + i]] = SIG_LO + 4 + int(_rand(g, 1, hi=VOCAB - SIG_LO - 4)[0].item())
        y[b] = v
    return x, y


def task_count(batch, N, seed):
    """K signal tokens (K in 0..3), label = K."""
    g = torch.Generator().manual_seed(seed)
    x = _rand(g, batch, N, hi=FILLER_HI)
    y = torch.zeros(batch, dtype=torch.long)
    for b in range(batch):
        K = int(_rand(g, 1, hi=4)[0].item())
        pos = torch.randperm(N, generator=g)
        for i in range(K):
            x[b, pos[i]] = SIG_LO  # value = 0, just a marker
        y[b] = K
    return x, y


def task_sum(batch, N, seed):
    """K signal tokens (K in 0..3) with values 0..3, label = sum mod 4."""
    g = torch.Generator().manual_seed(seed)
    x = _rand(g, batch, N, hi=FILLER_HI)
    y = torch.zeros(batch, dtype=torch.long)
    for b in range(batch):
        K = int(_rand(g, 1, hi=4)[0].item())
        pos = torch.randperm(N, generator=g)
        s = 0
        for i in range(K):
            v = int(_rand(g, 1, hi=4)[0].item())
            x[b, pos[i]] = SIG_LO + v
            s += v
        y[b] = s % 4
    return x, y


def task_majority(batch, N, seed):
    """K signal tokens (K in 1..4, odd) with value 0/1, label = majority."""
    g = torch.Generator().manual_seed(seed)
    x = _rand(g, batch, N, hi=FILLER_HI)
    y = torch.zeros(batch, dtype=torch.long)
    for b in range(batch):
        K = int(_rand(g, 1, hi=4)[0].item()) * 2 + 1  # 1,3,5
        pos = torch.randperm(N, generator=g)
        ones = 0
        for i in range(K):
            v = int(_rand(g, 1, hi=2)[0].item())
            x[b, pos[i]] = SIG_LO + v
            ones += v
        y[b] = 1 if ones > K // 2 else 0
    return x, y


def task_count_multitype(batch, N, seed):
    """Count two signal types at once: K1,K2 in 0..3; label=4*K1+K2 (16 classes)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, FILLER_HI, (batch, N), generator=g)
    y = torch.zeros(batch, dtype=torch.long)
    for b in range(batch):
        K1 = int(torch.randint(0, 4, (1,), generator=g).item())
        K2 = int(torch.randint(0, 4, (1,), generator=g).item())
        pos = torch.randperm(N, generator=g)
        for i in range(K1):
            x[b, pos[i]] = SIG_LO
        for i in range(K2):
            x[b, pos[K1 + i]] = SIG_LO + 1
        y[b] = 4 * K1 + K2
    return x, y


def task_sum_varied(batch, N, seed):
    """K signals with values 0..7; label = sum(values) mod 8."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, FILLER_HI, (batch, N), generator=g)
    y = torch.zeros(batch, dtype=torch.long)
    for b in range(batch):
        K = int(torch.randint(0, 4, (1,), generator=g).item())
        pos = torch.randperm(N, generator=g)
        s = 0
        for i in range(K):
            v = int(torch.randint(0, 8, (1,), generator=g).item())
            x[b, pos[i]] = SIG_LO + v
            s += v
        y[b] = s % 8
    return x, y


TASKS = {
    "select": (task_select, 4),
    "select_d": (lambda b, N, s: task_select(b, N, s, distractors=8), 4),
    "count": (task_count, 4),
    "count_multitype": (task_count_multitype, 16),
    "sum": (task_sum, 4),
    "sum_varied": (task_sum_varied, 8),
    "majority": (task_majority, 2),
}


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class TreeClassifier(nn.Module):
    def __init__(self, d_model, n_classes, gate_form="A", merge_mlp=False):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d_model)
        self.leaf = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.gate_form = gate_form
        self.merge_mlp = merge_mlp
        cfg = type("C", (), {})()
        cfg.d_model = d_model
        cfg.gate_form = gate_form
        cfg.merge_mlp = merge_mlp
        cfg.merge_mlp_ratio = 4
        cfg.b_override_init = 0.2
        self.merge = make_merge(cfg)
        self.readout = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, n_classes))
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
        L = Np.bit_length() - 1
        S = u
        for l in range(1, L + 1):
            S = self.merge(l, S[:, 0::2], S[:, 1::2])
        root = S[:, 0]
        return self.readout(root)


class TransformerClassifier(nn.Module):
    """Bidirectional encoder with a configurable readout pool.

    pool: "mean" (normalized), "sum" (unnormalized), "cls" (learned [CLS] token),
    "attn" (learned query, normalized attention over positions).
    """

    def __init__(self, d_model, n_classes, n_heads=4, n_layers=2, pool="mean"):
        super().__init__()
        self.pool = pool
        self.emb = nn.Embedding(VOCAB, d_model)
        self.blocks = nn.ModuleList([_EncBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        if pool == "cls":
            self.cls = nn.Parameter(torch.zeros(d_model))
        elif pool == "attn":
            self.query = nn.Parameter(torch.zeros(d_model))
        self.readout = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, n_classes))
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
        h = self.emb(x)
        if self.pool == "cls":
            cls = self.cls.view(1, 1, -1).expand(x.shape[0], 1, -1)
            h = torch.cat([cls, h], dim=1)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        if self.pool == "mean":
            z = h.mean(dim=1)
        elif self.pool == "sum":
            z = h.sum(dim=1)
        elif self.pool == "cls":
            z = h[:, 0]
        elif self.pool == "attn":
            d = h.shape[-1]
            a = (h @ self.query) / (d ** 0.5)
            a = a.softmax(dim=1)
            z = (a.unsqueeze(-1) * h).sum(dim=1)
        else:
            raise ValueError(self.pool)
        return self.readout(z)


class _EncBlock(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_heads = n_heads
        self.hd = d // n_heads

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, T, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y = y.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


def build_model(kind, d_model, n_classes):
    if kind == "tree_convex":
        return TreeClassifier(d_model, n_classes, gate_form="A")
    if kind == "tree_concat":
        return TreeClassifier(d_model, n_classes, gate_form="concat_mlp")
    if kind == "transformer":
        return TransformerClassifier(d_model, n_classes)
    raise ValueError(kind)


# --------------------------------------------------------------------------
# Train / eval
# --------------------------------------------------------------------------
def run_task(model_kind, task_name, N_train, N_eval, d_model, steps, batch, seed, device):
    task_fn, n_classes = TASKS[task_name]
    torch.manual_seed(seed)
    model = build_model(model_kind, d_model, n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    model.train()
    for step in range(steps):
        x, y = task_fn(batch, N_train, seed + step)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    accs = {}
    with torch.no_grad():
        for N in (N_train, N_eval):
            correct = 0
            total = 0
            for i in range(200):
                x, y = task_fn(batch, N, 10_000 + i)
                x, y = x.to(device), y.to(device)
                logits = model(x)
                correct += (logits.argmax(-1) == y).sum().item()
                total += y.numel()
            accs[N] = correct / total
    return accs, n_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/synthetic_stress.json")
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--N_train", type=int, default=64)
    ap.add_argument("--N_eval", type=int, default=1024)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    results = []
    for model_kind in ("tree_convex", "tree_concat", "transformer"):
        for task_name in TASKS:
            t0 = time.time()
            accs, n_classes = run_task(
                model_kind, task_name, args.N_train, args.N_eval, args.d_model, args.steps, args.batch, seed=0, device=device
            )
            chance = 1.0 / n_classes
            rec = {
                "model": model_kind,
                "task": task_name,
                "n_classes": n_classes,
                "chance": chance,
                f"acc_N{args.N_train}": accs[args.N_train],
                f"acc_N{args.N_eval}": accs[args.N_eval],
                "wall_s": round(time.time() - t0, 1),
            }
            results.append(rec)
            print(
                f"{model_kind:14s} {task_name:10s} | "
                f"acc@N{args.N_train}={accs[args.N_train]:.3f} acc@N{args.N_eval}={accs[args.N_eval]:.3f} "
                f"(chance={chance:.2f}) [{rec['wall_s']}s]",
                flush=True,
            )

    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
