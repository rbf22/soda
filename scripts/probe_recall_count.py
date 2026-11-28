#!/usr/bin/env python3
"""Probe the §4.3 LM for counting and associative recall (MQAR), causal form.

Question (task 1): does the stacked LM's cross-layer SwiGLU + token-level gating
already bypass the pure-tree convex bottleneck, or does counting still fail?

Models:
  paper        GTCausalLM, swiglu_mlp=False, merge_mlp=False  (pure convex tree)
  lm_swiglu    GTCausalLM, swiglu_mlp=True,  merge_mlp=False  (cross-layer SwiGLU)
  lm_full      GTCausalLM, swiglu_mlp=True,  merge_mlp=True
  transformer  TransformerLM (should count + recall)

Tasks (causal, answer is always the LAST token; task fns take the FULL length L):
  counting  [filler/X]*N ? answer(K)      -- count of 'X' among N = L-2 tokens
  mqar      [k1 v1 ... km vm] query value -- retrieve value for the queried key
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from baselines import TransformerLM  # noqa: E402


FILLERS = 16   # 0..15
X = 16         # token to count
Q = 17         # query marker
ANS0 = 18      # answers 18..21
COUNT_VOCAB = 22


def counting_batch(B, L, seed, max_count=4):
    """L = N + 2; positions 0..N-1 are filler/X, N is query, N+1 is answer."""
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


def make_mqar(n_keys, n_values):
    def mqar_batch(B, L, seed):
        g = torch.Generator().manual_seed(seed)
        n_pairs = (L - 2) // 2
        x = torch.zeros(B, L, dtype=torch.long)
        for b in range(B):
            keys = torch.randperm(n_keys, generator=g)[:n_pairs]
            vals = torch.randint(n_keys, n_keys + n_values, (n_pairs,), generator=g)
            for i in range(n_pairs):
                x[b, 2 * i] = keys[i]
                x[b, 2 * i + 1] = vals[i]
            qi = int(torch.randint(0, n_pairs, (1,), generator=g).item())
            x[b, 2 * n_pairs] = keys[qi]
            x[b, 2 * n_pairs + 1] = vals[qi]
        return x

    return mqar_batch


def build_model(kind, vocab, d_model, n_layers, ctx):
    if kind == "transformer":
        return TransformerLM(vocab, d_model, n_layers, n_heads=4, ctx=ctx)
    cfg = GTCausalConfig(
        vocab_size=vocab,
        d_model=d_model,
        n_layers=n_layers,
        max_train_len=ctx,
        gate_form="A",
        use_expander=False,
        swiglu_mlp=(kind != "paper"),
        merge_mlp=(kind == "lm_full"),
    )
    return GTCausalLM(cfg)


def train_lm(model, task_fn, B, L, steps, lr, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    for s in range(steps):
        x = task_fn(B, L, seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def eval_acc(model, task_fn, B, L, seed, device, n_batches=200):
    model.eval()
    correct = total = 0
    for i in range(n_batches):
        x = task_fn(B, L, 10_000 + i).to(device)
        logits = model(x)
        pred = logits[:, -2].argmax(-1)  # prediction for the last token (the answer)
        correct += (pred == x[:, -1]).sum().item()
        total += B
    return correct / total


def run_task(kind, task_name, d_model, n_layers, steps, B, lr, device):
    if task_name == "counting":
        vocab = COUNT_VOCAB
        L_train, L_eval = 32 + 2, 128 + 2
        task_fn = counting_batch
        chance = 1 / 4
    else:
        n_keys, n_values = 32, 16
        vocab = n_keys + n_values
        L_train, L_eval = 2 * 8 + 2, 2 * 32 + 2
        task_fn = make_mqar(n_keys, n_values)
        chance = 1 / n_values

    ctx = L_eval
    model = build_model(kind, vocab, d_model, n_layers, ctx).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    train_lm(model, task_fn, B, L_train, steps, lr, 0, device)
    acc_train = eval_acc(model, task_fn, B, L_train, 0, device)
    acc_eval = eval_acc(model, task_fn, B, L_eval, 0, device)
    return {"model": kind, "task": task_name, "params": n_params,
            "acc_train": round(acc_train, 3), "acc_eval": round(acc_eval, 3), "chance": round(chance, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results/probe_recall_count.json")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    models = ["paper", "lm_swiglu", "lm_full", "transformer"]
    tasks = ["counting", "mqar"]

    results = []
    for task_name in tasks:
        for kind in models:
            t0 = time.time()
            rec = run_task(kind, task_name, args.d_model, args.n_layers, args.steps, args.batch, args.lr, device)
            rec["wall_s"] = round(time.time() - t0, 1)
            results.append(rec)
            print(f"{kind:12s} {task_name:9s} | acc_train={rec['acc_train']:.3f} acc_eval={rec['acc_eval']:.3f} (chance={rec['chance']:.2f}) [{rec['wall_s']}s]", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
