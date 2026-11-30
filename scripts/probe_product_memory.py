#!/usr/bin/env python3
"""Multi-seed capability probe for matrix-valued Fenwick product memory.

Compares tree, raw matrix memory, normalized (M,z) memory, raw+normalized hybrid,
nonnegative-key normalization, and independent counting registers. MQAR measures
associative recall; cycled-N counting measures exact additive count. Both include a
Transformer control. No result is inferred from monoid correctness alone.
"""
import argparse
import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from baselines import TransformerLM  # noqa: E402
from probe_recall_count import make_mqar  # noqa: E402
from probe_merge_in_lm import counting_batch, eval_acc  # noqa: E402

N_KEYS, N_VALUES = 8, 4
MQAR_VOCAB = N_KEYS + N_VALUES

DEFAULT_KINDS = (
    "transformer",
    "tree",
    "mem",
    "mem_norm",
    "mem_count",
    "mem_norm_count",
    "mem_count_unit",
    "mem_norm_count_unit",
    "mem_count_sat",
    "mem_count_init_neg",
    "mem_norm_pos",
    "mem_hybrid",
)


def build(kind, vocab, d, layers, ctx):
    if kind == "transformer":
        return TransformerLM(vocab, d, layers, 4, ctx)

    normalize = kind in {"mem_norm", "mem_norm_count", "mem_norm_count_unit", "mem_norm_pos"}
    hybrid = kind == "mem_hybrid"
    state = 0 if kind == "tree" else 16
    count = kind in {
        "mem_count", "mem_norm_count", "mem_count_unit", "mem_norm_count_unit",
        "mem_count_sat", "mem_count_init_neg",
    }
    count_mode = "unit" if kind in {"mem_count_unit", "mem_norm_count_unit"} else "learned_softplus"
    count_readout = "identity" if kind in {"mem_count_unit", "mem_norm_count_unit"} else (
        "saturating" if kind in {"mem_count_sat", "mem_count_init_neg"} else "log1p"
    )
    key_feature = "relu" if kind == "mem_norm_pos" else "raw"

    return GTCausalLM(GTCausalConfig(
        vocab_size=vocab,
        d_model=d,
        n_layers=layers,
        gate_form="sum_rmsnorm",
        swiglu_mlp=True,
        merge_mlp=False,
        associative_mem_state=state,
        associative_mem_mode="fenwick",
        associative_mem_normalize=normalize,
        associative_mem_hybrid=hybrid,
        associative_mem_key_feature=key_feature,
        associative_mem_count=count,
        associative_mem_count_mode=count_mode,
        associative_mem_count_readout=count_readout,
        associative_mem_count_init_bias=-4.0 if kind == "mem_count_init_neg" else 0.0,
        max_train_len=ctx,
    ))


def train(model, task_fn, Ls, steps, batch, lr, seed, device):
    if isinstance(Ls, int):
        Ls = [Ls]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for s in range(steps):
        x = task_fn(batch, Ls[s % len(Ls)], seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {s}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def acc(model, task_fn, L, batch, device, n_batches=100):
    model.eval()
    c = t = 0
    for i in range(n_batches):
        x = task_fn(batch, L, 10_000 + i).to(device)
        pred = model(x)[:, -2].argmax(-1)
        c += (pred == x[:, -1]).sum().item()
        t += batch
    return c / t


def summarize(rows):
    keys = sorted({key for row in rows for key in row if key not in {"task", "model", "seed"}})
    grouped = {}
    for row in rows:
        grouped.setdefault((row["task"], row["model"]), []).append(row)
    summary = []
    for (task, model), values in sorted(grouped.items()):
        item = {"task": task, "model": model, "n_seeds": len(values)}
        for key in keys:
            vals = [v[key] for v in values if isinstance(v.get(key), (int, float))]
            if not vals:
                continue
            item[key + "_mean"] = statistics.fmean(vals)
            item[key + "_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        summary.append(item)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--kinds", default=",".join(DEFAULT_KINDS))
    ap.add_argument("--tasks", default="mqar,count")
    ap.add_argument("--mqar-steps", type=int, default=4000)
    ap.add_argument("--count-steps", type=int, default=2000)
    ap.add_argument("--eval-batches", type=int, default=100)
    ap.add_argument("--out", default="results/product_memory_probe_multiseed.json")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    tasks = {k.strip() for k in args.tasks.split(",") if k.strip()}
    rows = []

    task_fn = make_mqar(N_KEYS, N_VALUES)
    for seed in seeds:
        if "mqar" in tasks:
            for kind in kinds:
                torch.manual_seed(seed)
                model = build(kind, MQAR_VOCAB, 64, 2, 18).to(device)
                train(model, task_fn, 10, args.mqar_steps, 64, 1e-3, seed, device)
                row = {
                    "task": "mqar", "model": kind, "seed": seed,
                    "acc_4pairs": acc(model, task_fn, 10, 64, device, n_batches=args.eval_batches),
                    "acc_8pairs": acc(model, task_fn, 18, 64, device, n_batches=args.eval_batches),
                }
                rows.append(row)
                print(row, flush=True)

        if "count" in tasks:
            for kind in kinds:
                torch.manual_seed(seed)
                model = build(kind, 22, 96, 2, 514).to(device)
                train(model, counting_batch, [18, 34, 66, 130], args.count_steps, 64, 3e-4, seed, device)
                row = {"task": "count", "model": kind, "seed": seed}
                for N in (32, 128, 256, 512):
                    row[f"acc@N{N}"] = eval_acc(model, 64, N + 2, seed, device, n_batches=args.eval_batches)
                rows.append(row)
                print(row, flush=True)

    summary = summarize(rows)
    payload = {
        "device": device,
        "seeds": seeds,
        "kinds": kinds,
        "tasks": sorted(tasks),
        "mqar_steps": args.mqar_steps,
        "count_steps": args.count_steps,
        "eval_batches": args.eval_batches,
        "rows": rows,
        "summary": summary,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
