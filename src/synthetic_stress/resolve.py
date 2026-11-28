"""resolve.py: targeted experiments to resolve the Phase 0 early signal.

Five questions:
  1. Can a Transformer *with an unnormalized / CLS readout* count at N>train?
     (vs. mean-pool, which is normalized like the tree's convex root)
  2. Does training with *cycled N* (like the paper) change count/sum in-range vs out?
  3. Is the non-convex `concat_mlp` failure fundamental, or just lr/undertuning?
  4. Does the count collapse persist when signals use distinct IDs?
  5. What is the per-class confusion structure of count@N256?
"""
from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from synthetic_stress.stress import (  # noqa: E402
    FILLER_HI,
    SIG_LO,
    TASKS,
    TreeClassifier,
    TransformerClassifier,
    VOCAB,
    task_count,
    task_select,
)


def train(model, task_fn, steps, batch, seed, device, lr=3e-4, Ns=None, wd=0.0):
    """If Ns is a list, cycle N across it (paper-style); else use Ns as single int."""
    if Ns is None:
        raise ValueError("Ns required")
    if isinstance(Ns, int):
        Ns = [Ns]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for step in range(steps):
        N = Ns[step % len(Ns)]
        x, y = task_fn(batch, N, seed + step)
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def evaluate(model, task_fn, N, batch, seed, device, n_batches=200, n_classes=4):
    model.eval()
    correct = total = 0
    for i in range(n_batches):
        x, y = task_fn(batch, N, 10_000 + i)
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(-1) == y).sum().item()
        total += y.numel()
    return correct / total


@torch.no_grad()
def confusion(model, task_fn, N, batch, seed, device, n_batches=200, n_classes=4):
    model.eval()
    cm = torch.zeros(n_classes, n_classes)
    for i in range(n_batches):
        x, y = task_fn(batch, N, 10_000 + i)
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(-1)
        for t, p in zip(y.tolist(), pred.tolist()):
            cm[t, p] += 1
    return cm


def task_count_distinct(batch, N, seed):
    """Like count, but each signal uses a *distinct* value ID (200..203); label = K."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, FILLER_HI, (batch, N), generator=g)
    y = torch.zeros(batch, dtype=torch.long)
    for b in range(batch):
        K = int(torch.randint(0, 4, (1,), generator=g).item())
        pos = torch.randperm(N, generator=g)
        for i in range(K):
            x[b, pos[i]] = SIG_LO + i  # distinct ID per signal
        y[b] = K
    return x, y


def main():
    device = "cpu"
    d, batch, steps = 64, 128, 800
    out = {}

    # ---- 1. transformer readout variants on count / select ----
    print("== 1. transformer readout variants ==", flush=True)
    out["exp1"] = []
    for pool in ("mean", "sum", "cls", "attn"):
        for task_name in ("count", "select"):
            task_fn, n_classes = TASKS[task_name]
            model = TransformerClassifier(d, n_classes, pool=pool).to(device)
            train(model, task_fn, steps, batch, 0, device, Ns=64)
            acc256 = evaluate(model, task_fn, 256, batch, 0, device, n_classes=n_classes)
            acc1024 = evaluate(model, task_fn, 1024, batch, 0, device, n_classes=n_classes)
            rec = {"pool": pool, "task": task_name, "acc@256": round(acc256, 3), "acc@1024": round(acc1024, 3)}
            out["exp1"].append(rec)
            print(f"  pool={pool:5s} {task_name:6s} acc@256={acc256:.3f} acc@1024={acc1024:.3f}", flush=True)

    # ---- 2. cycled-N training for tree_convex count/sum ----
    print("== 2. cycled-N training (tree_convex) ==", flush=True)
    out["exp2"] = []
    for task_name in ("count", "sum"):
        task_fn, n_classes = TASKS[task_name]
        model = TreeClassifier(d, n_classes, gate_form="A").to(device)
        train(model, task_fn, steps, batch, 0, device, Ns=[32, 64, 128, 256])
        for N in (64, 128, 256, 512):
            acc = evaluate(model, task_fn, N, batch, 0, device, n_classes=n_classes)
            out["exp2"].append({"task": task_name, "N": N, "acc": round(acc, 3)})
            print(f"  {task_name:5s} cycled-train acc@N{N}={acc:.3f}", flush=True)

    # ---- 3. concat_mlp lr sweep on select ----
    print("== 3. concat_mlp lr sweep on select ==", flush=True)
    out["exp3"] = []
    for lr in (3e-3, 1e-3, 3e-4, 1e-4, 3e-5):
        model = TreeClassifier(d, 4, gate_form="concat_mlp").to(device)
        train(model, task_select, steps, batch, 0, device, lr=lr, Ns=64)
        acc = evaluate(model, task_select, 64, batch, 0, device, n_classes=4)
        out["exp3"].append({"lr": lr, "acc@N64": round(acc, 3)})
        print(f"  concat_mlp lr={lr:.0e} acc@N64={acc:.3f}", flush=True)

    # ---- 4. count with distinct signal IDs ----
    print("== 4. count with distinct signal IDs ==", flush=True)
    out["exp4"] = []
    for name, model in [
        ("tree_convex", TreeClassifier(d, 4, gate_form="A").to(device)),
        ("transformer_sum", TransformerClassifier(d, 4, pool="sum").to(device)),
    ]:
        train(model, task_count_distinct, steps, batch, 0, device, Ns=64)
        acc64 = evaluate(model, task_count_distinct, 64, batch, 0, device, n_classes=4)
        acc256 = evaluate(model, task_count_distinct, 256, batch, 0, device, n_classes=4)
        out["exp4"].append({"model": name, "acc@N64": round(acc64, 3), "acc@N256": round(acc256, 3)})
        print(f"  {name:16s} distinct-IDs count acc@N64={acc64:.3f} acc@N256={acc256:.3f}", flush=True)

    # ---- 5. confusion matrix for tree_convex count ----
    print("== 5. confusion matrix (tree_convex count) ==", flush=True)
    model = TreeClassifier(d, 4, gate_form="A").to(device)
    train(model, task_count, steps, batch, 0, device, Ns=64)
    cm64 = confusion(model, task_count, 64, batch, 0, device, n_classes=4)
    cm256 = confusion(model, task_count, 256, batch, 0, device, n_classes=4)
    out["exp5"] = {"cm@N64": cm64.tolist(), "cm@N256": cm256.tolist()}
    print("  count@N64 confusion (rows=true K, cols=pred):"); print(cm64)
    print("  count@N256 confusion:"); print(cm256)

    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/resolve.json", "w"), indent=2)
    print("\nwrote results/resolve.json")


if __name__ == "__main__":
    main()
