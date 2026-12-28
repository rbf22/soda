#!/usr/bin/env python3
"""Gate the RWKV-7 delta-rule associative memory against exact-count/additive memory.

Diagnostic before any LM scaling run: the delta rule overwrites repeated keys
(``T <- diag(w) T - k (a*k)^T T + k v^T``), while the additive rule accumulates.
Counting relies on the additive ``c`` register (which is never decayed), and
associative recall (MQAR) is the delta rule's intended win. This probe trains a
tiny causal GTCausalLM (tree + associative memory, no tree-gate change) on:

  counting  N in {32, 128, 256}  (train N=32, eval N=32/128/256)
  mqar      8 / 32 key-value pairs (train 8 pairs, eval 8 and 32 pairs)
  mqar_easy 4 / 8 key-value pairs, 8 keys / 4 values (train 4 pairs, eval 4/8)
  mqar_overwrite repeated-key overwrite MQAR (answer = most recent value)

for ``--rules additive,delta`` and writes per-task accuracies + configs to JSON.

Example:
  python scripts/probe_delta_rule.py --quick --out results/probe_delta_rule_smoke.json
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from probe_recall_count import COUNT_VOCAB, counting_batch, make_mqar  # noqa: E402


def make_overwrite_mqar(n_keys=8, n_values=4):
    """Key-value pairs with replacement; query answer is the latest value for key."""
    def fn(B, L, seed):
        g = torch.Generator().manual_seed(seed)
        n_pairs = (L - 2) // 2
        x = torch.zeros(B, L, dtype=torch.long)
        for b in range(B):
            keys = torch.randint(0, n_keys, (n_pairs,), generator=g)
            vals = torch.randint(n_keys, n_keys + n_values, (n_pairs,), generator=g)
            for i in range(n_pairs):
                x[b, 2 * i] = keys[i]
                x[b, 2 * i + 1] = vals[i]
            qi = int(torch.randint(0, n_pairs, (1,), generator=g).item())
            qkey = int(keys[qi].item())
            last = (keys == qkey).nonzero(as_tuple=False)[-1].item()
            x[b, 2 * n_pairs] = qkey
            x[b, 2 * n_pairs + 1] = vals[last]
        return x
    return fn


def build(rule, vocab, d, layers, ctx, state, heads, chunk_size, device):
    cfg = GTCausalConfig(
        vocab_size=vocab,
        d_model=d,
        n_layers=layers,
        max_train_len=ctx,
        gate_form="A",
        use_expander=False,
        swiglu_mlp=True,
        merge_mlp=False,
        associative_mem_state=state,
        associative_mem_heads=heads,
        associative_mem_mode="global",
        associative_mem_qk_norm=True,
        associative_mem_value_norm=True,
        associative_mem_count=True,
        associative_mem_count_mode="unit",
        associative_mem_count_readout="saturating",
        associative_mem_rule=rule,
        associative_mem_chunk_size=chunk_size,
        seed=0,
    )
    return GTCausalLM(cfg).to(device)


def train_model(model, task_fn, B, L, steps, lr, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    peak = 0.0
    for s in range(steps):
        x = task_fn(B, L, seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                               x[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            return None, {"status": f"non-finite loss at step {s}"}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        peak = max(peak, gn)
    return model, {"grad_norm_peak": round(peak, 2), "final_loss": round(float(loss.item()), 4)}


@torch.no_grad()
def eval_acc(model, task_fn, B, L, device, n_batches=200, seed0=10_000):
    model.eval()
    correct = total = 0
    for i in range(n_batches):
        x = task_fn(B, L, seed0 + i).to(device)
        logits = model(x)
        pred = logits[:, -2].argmax(-1)   # answer is the last token
        correct += (pred == x[:, -1]).sum().item()
        total += B
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--state", type=int, default=32)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--chunk_size", type=int, default=16)
    ap.add_argument("--rules", default="additive,delta")
    ap.add_argument("--tasks", default="counting,mqar")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_batches", type=int, default=50)
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true",
                    help="tiny smoke run (few steps/batches), not a gate measurement")
    ap.add_argument("--out", default="results/probe_delta_rule.json")
    a = ap.parse_args()

    if a.quick:
        a.steps = min(a.steps, 8)
        a.batch = min(a.batch, 8)
        a.eval_batches = min(a.eval_batches, 3)
    device = a.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    rules = [r.strip() for r in a.rules.split(",") if r.strip()]
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]

    results = []
    for rule in rules:
        for task in tasks:
            torch.manual_seed(0)
            if task == "counting":
                vocab = COUNT_VOCAB
                task_fn = counting_batch
                L_train = 32 + 2
                evals = {"N32": (32 + 2), "N128": (128 + 2), "N256": (256 + 2)}
                chance = 0.25
            elif task == "mqar":
                n_keys, n_values = 32, 16
                vocab = n_keys + n_values
                task_fn = make_mqar(n_keys, n_values)
                L_train = 2 * 8 + 2
                evals = {"pairs8": L_train, "pairs32": 2 * 32 + 2}
                chance = 1 / n_values
            elif task == "mqar_easy":
                n_keys, n_values = 8, 4
                vocab = n_keys + n_values
                task_fn = make_mqar(n_keys, n_values)
                L_train = 2 * 4 + 2
                evals = {"pairs4": L_train, "pairs8": 2 * 8 + 2}
                chance = 1 / n_values
            elif task == "mqar_overwrite":
                n_keys, n_values = 8, 4
                vocab = n_keys + n_values
                task_fn = make_overwrite_mqar(n_keys, n_values)
                L_train = 2 * 4 + 2
                evals = {"pairs4": L_train, "pairs8": 2 * 8 + 2}
                chance = 1 / n_values
            else:
                raise ValueError(task)
            ctx = max(evals.values())
            t0 = time.time()
            model = build(rule, vocab, a.d_model, a.n_layers, ctx, a.state, a.heads,
                          a.chunk_size, device)
            n_params = sum(p.numel() for p in model.parameters())
            model, diag = train_model(model, task_fn, a.batch, L_train, a.steps,
                                      a.lr, 0, device)
            rec = {"rule": rule, "task": task, "params": n_params,
                   "chance": round(chance, 4), "train_len": L_train,
                   "steps": a.steps, **diag}
            if model is not None:
                for name, L in evals.items():
                    rec[f"acc_{name}"] = round(
                        eval_acc(model, task_fn, a.batch, L, device, n_batches=a.eval_batches), 3)
            rec["wall_s"] = round(time.time() - t0, 1)
            results.append(rec)
            accs = " ".join(f"{k}={v}" for k, v in rec.items() if k.startswith("acc_"))
            print(f"{rule:8s} {task:9s} | {accs} (chance {rec['chance']}) "
                  f"params={n_params} [{rec['wall_s']}s]", flush=True)

    cfg = {k: getattr(a, k) for k in (
        "d_model", "n_layers", "state", "heads", "chunk_size", "steps",
        "batch", "lr", "eval_batches", "quick")}
    payload = {"device": device, "config": cfg, "results": results}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
