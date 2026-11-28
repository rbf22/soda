#!/usr/bin/env python3
"""Item 1: does the merge choice restore counting in the actual causal LM?

Runs the causal counting probe (from probe_recall_count.py) with gate_form in
{A (convex), sum, tanh (LimeTree residual)} on the full GTCausalLM (swiglu_mlp=True),
plus a Transformer reference. Answer is always the LAST token.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from baselines import TransformerLM  # noqa: E402

FILLERS = 16
X = 16
Q = 17
ANS0 = 18
COUNT_VOCAB = 22


def counting_batch(B, L, seed, max_count=4):
    g = torch.Generator().manual_seed(seed)
    N = L - 2
    x = torch.randint(0, FILLERS, (B, L), generator=g)
    for b in range(B):
        K = int(torch.randint(0, max_count, (1,), generator=g).item())
        pos = torch.randperm(N, generator=g)[:K]
        x[b, pos] = X
        x[b, N] = Q
        x[b, N + 1] = ANS0 + K
    return x


def build(kind, gate_form, d, layers, ctx):
    if kind == "transformer":
        return TransformerLM(COUNT_VOCAB, d, layers, n_heads=4, ctx=ctx)
    return GTCausalLM(GTCausalConfig(vocab_size=COUNT_VOCAB, d_model=d, n_layers=layers,
                                     max_train_len=ctx, gate_form=gate_form,
                                     swiglu_mlp=True, merge_mlp=False, use_expander=False))


def train_lm(model, B, L, steps, lr, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    grad_norms = []
    for s in range(steps):
        x = counting_batch(B, L, seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            return None, f"NaN at step {s}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        if s % 200 == 0:
            grad_norms.append(gn)
    return model, {"grad_norm_peak": max(grad_norms) if grad_norms else 0.0}


@torch.no_grad()
def eval_acc(model, B, L, seed, device, n_batches=200):
    model.eval()
    c = t = 0
    for i in range(n_batches):
        x = counting_batch(B, L, 10_000 + i).to(device)
        logits = model(x)
        pred = logits[:, -2].argmax(-1)
        c += (pred == x[:, -1]).sum().item()
        t += B
    return c / t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results/merge_in_lm.json")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    L_train, L_eval = 32 + 2, 128 + 2
    ctx = L_eval
    results = []
    for gate_form in ("A", "sum", "tanh"):
        model = build("gt", gate_form, args.d_model, args.n_layers, ctx).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        model, diag = train_lm(model, args.batch, L_train, args.steps, args.lr, 0, device)
        rec = {"merge": gate_form, "params": n_params}
        if model is None:
            rec["status"] = diag
            results.append(rec)
            print(f"{gate_form:5s} | {diag}", flush=True)
            continue
        acc_train = eval_acc(model, args.batch, L_train, 0, device)
        acc_eval = eval_acc(model, args.batch, L_eval, 0, device)
        rec.update({"acc_train": round(acc_train, 3), "acc_eval": round(acc_eval, 3),
                    "grad_norm_peak": round(diag["grad_norm_peak"], 1)})
        results.append(rec)
        print(f"{gate_form:5s} | count train={acc_train:.3f} eval={acc_eval:.3f} (chance 0.25) | grad_peak={diag['grad_norm_peak']:.1f}", flush=True)

    # transformer reference
    model = build("transformer", "A", args.d_model, args.n_layers, ctx).to(device)
    model, _ = train_lm(model, args.batch, L_train, args.steps, args.lr, 0, device)
    acc_train = eval_acc(model, args.batch, L_train, 0, device)
    acc_eval = eval_acc(model, args.batch, L_eval, 0, device)
    results.append({"merge": "transformer", "acc_train": round(acc_train, 3), "acc_eval": round(acc_eval, 3)})
    print(f"transformer | count train={acc_train:.3f} eval={acc_eval:.3f} (chance 0.25)", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
