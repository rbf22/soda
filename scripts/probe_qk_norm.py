#!/usr/bin/env python3
"""Probe: does normalizing the associative memory's QK/values restore MQAR under
the unbounded ``pna`` merge (whose sum/max channels otherwise corrupt key geometry)?

Hypothesis (Dec 2026): plain ``pna`` collapses MQAR (0.42) because its unbounded
sum channels flow into the residual stream and into the memory's k/q/v projections,
making keys position-magnitude-dominated. RMSNorm-after-merge (``pna_rms``) restores
recall but surrenders ~0.96 LM. If we keep ``pna`` (LM/counting) but bound ONLY the
memory's QK/values, recall should be restored without touching the tree merge.

Runs the suite MQAR/counting protocol (d128 n4 state16, L=10 train / L=18 eval for
MQAR, cycled-N counting) across a set of memory-normalization variants.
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
from probe_merge_in_lm import counting_batch  # noqa: E402
from probe_recall_count import make_mqar  # noqa: E402


def make_model(vocab, ctx, gate_form, mem_kw):
    return GTCausalLM(GTCausalConfig(
        vocab_size=vocab, d_model=128, n_layers=4, max_train_len=ctx,
        gate_form=gate_form, swiglu_mlp=True, merge_mlp=False,
        associative_mem_state=16, associative_mem_mode="global", **mem_kw))


def train(model, fn, Ls, steps, batch, lr, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for s in range(steps):
        L = Ls[s % len(Ls)]
        x = fn(batch, L, seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def acc(model, fn, L, batch, device, n_batches=20):
    model.eval()
    c = t = 0
    for i in range(n_batches):
        x = fn(batch, L, 10_000 + i).to(device)
        pred = model(x)[:, -2].argmax(-1)
        c += (pred == x[:, -1]).sum().item()
        t += batch
    return c / t


VARIANTS = {
    "pna_baseline": {},
    "pna_qk_norm": {"associative_mem_qk_norm": True},
    "pna_qkv_norm": {"associative_mem_qk_norm": True, "associative_mem_value_norm": True},
    "pna_input_norm": {"associative_mem_input_norm": True},
    "pna_input_qk_norm": {"associative_mem_input_norm": True, "associative_mem_qk_norm": True},
    "pna_qkv_norm_count": {
        "associative_mem_qk_norm": True,
        "associative_mem_value_norm": True,
        "associative_mem_count": True,
        "associative_mem_count_mode": "learned_softplus",
        "associative_mem_count_readout": "log1p",
    },
}

# (name, gate_form, mem_kw) — positive control that pins down the suite reference.
CONTROL_VARIANTS = {
    "pna_rms_control": ("pna_rms", {}),
    "sum_rmsnorm_control": ("sum_rmsnorm", {}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate_form", default="pna")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--variants", default=",".join(VARIANTS.keys()))
    ap.add_argument("--controls", default="pna_rms_control")
    ap.add_argument("--task", default="both", choices=["mqar", "counting", "both"])
    ap.add_argument("--out", default="results/probe_qk_norm.json")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    variants = [v for v in args.variants.split(",") if v in VARIANTS]
    controls = [c for c in args.controls.split(",") if c in CONTROL_VARIANTS]

    mqar_fn = make_mqar(8, 4)
    results = []
    os.makedirs("results", exist_ok=True)

    def save():
        json.dump(results, open(args.out, "w"), indent=2)

    for name in variants:
        mem_kw = VARIANTS[name]
        row = {"variant": name, "gate_form": args.gate_form, "steps": args.steps, "seeds": seeds}
        # MQAR (train L=10, eval L=18 -> 8 pairs)
        if args.task in ("mqar", "both"):
            mq = []
            for seed in seeds:
                torch.manual_seed(seed)
                m = make_model(12, 18, args.gate_form, mem_kw).to(device)
                train(m, mqar_fn, [10], args.steps, args.batch, 1e-3, seed, device)
                mq.append(acc(m, mqar_fn, 18, args.batch, device))
            row["mqar8"] = round(sum(mq) / len(mq), 4)
            row["mqar8_seeds"] = [round(x, 4) for x in mq]
        # Counting (cycled-N train, eval N256)
        if args.task in ("counting", "both"):
            cnt = []
            for seed in seeds:
                torch.manual_seed(seed)
                m = make_model(22, 258, args.gate_form, mem_kw).to(device)
                train(m, counting_batch, [18, 34, 66, 130], args.steps, args.batch, 3e-4, seed, device)
                cnt.append(acc(m, counting_batch, 258, args.batch, device))
            row["count_N256"] = round(sum(cnt) / len(cnt), 4)
            row["count_N256_seeds"] = [round(x, 4) for x in cnt]
        results.append(row)
        print(json.dumps(row), flush=True)
        save()
    for name in controls:
        gate_form, mem_kw = CONTROL_VARIANTS[name]
        row = {"variant": name, "gate_form": gate_form, "steps": args.steps, "seeds": seeds}
        if args.task in ("mqar", "both"):
            mq = []
            for seed in seeds:
                torch.manual_seed(seed)
                m = make_model(12, 18, gate_form, mem_kw).to(device)
                train(m, mqar_fn, [10], args.steps, args.batch, 1e-3, seed, device)
                mq.append(acc(m, mqar_fn, 18, args.batch, device))
            row["mqar8"] = round(sum(mq) / len(mq), 4)
            row["mqar8_seeds"] = [round(x, 4) for x in mq]
        if args.task in ("counting", "both"):
            cnt = []
            for seed in seeds:
                torch.manual_seed(seed)
                m = make_model(22, 258, gate_form, mem_kw).to(device)
                train(m, counting_batch, [18, 34, 66, 130], args.steps, args.batch, 3e-4, seed, device)
                cnt.append(acc(m, counting_batch, 258, args.batch, device))
            row["count_N256"] = round(sum(cnt) / len(cnt), 4)
            row["count_N256_seeds"] = [round(x, 4) for x in cnt]
        results.append(row)
        print(json.dumps(row), flush=True)
        save()
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
