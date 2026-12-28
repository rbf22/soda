#!/usr/bin/env python3
"""Per-loop-index (LI) loss-by-position diagnostic for weight-tied looping.

Trains a small looped GTCausalLM (the same layer stack applied ``n_loops``
times, with per-LI heads) on a synthetic structured sequence task and reports:

* validation LM loss for each loop index (LI draft logits) and the final head,
* loss by token position bucket for each LI,
* the greedy per-LI token agreement (early LIs are the cheap drafts used by
  self-speculative decoding).

The task is a synthetic "copy with lag" language: tokens alternate between a
random content token and its delayed repetition, so deeper loops have something
real to improve and per-LI losses are not all at the random floor.

Example:
  python scripts/probe_looping.py --quick --out results/probe_looping_smoke.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402

VOCAB = 64
LAG = 4


def structured_batch(B, T, seed, lag=LAG):
    """Half the positions are fresh content; the next token copies token t-lag."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, VOCAB, (B, T), generator=g)
    # positions with (t % 2 == 1) are deterministic copies from lag tokens earlier
    for t in range(lag, T, 2):
        x[:, t] = x[:, t - lag]
    return x


def build(d, layers, n_loops, vocab, ctx, state, heads, chunk_size, li_heads, device,
          mem_rule="additive", seed=0):
    cfg = GTCausalConfig(
        vocab_size=vocab,
        d_model=d,
        n_layers=layers,
        max_train_len=ctx,
        gate_form="pna",
        tree_context=False,
        swiglu_mlp=True,
        merge_mlp=False,
        use_expander=False,
        n_loops=n_loops,
        loop_li_heads=li_heads,
        associative_mem_state=state,
        associative_mem_heads=heads,
        associative_mem_mode="global",
        associative_mem_qk_norm=True,
        associative_mem_value_norm=True,
        associative_mem_count=True,
        associative_mem_count_mode="unit",
        associative_mem_count_readout="saturating",
        associative_mem_chunk_size=chunk_size,
        associative_mem_rule=mem_rule,
        sliding_attn_window=8,
        sliding_attn_heads=4 if d % 4 == 0 else 1,
        seed=seed,
    )
    return GTCausalLM(cfg).to(device)


def train_model(model, B, T, steps, lr, seed, device, aux_weight):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    for s in range(steps):
        x = structured_batch(B, T, seed + s).to(device)
        if aux_weight > 0 and model.n_loops > 1:
            final, per_li = model.forward_aux(x)
            loss = F.cross_entropy(final[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
            aux = sum(F.cross_entropy(lp[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
                      for lp in per_li) / max(1, len(per_li))
            loss = loss + aux_weight * aux
        else:
            logits = model(x)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s == 0 or (s + 1) % max(1, steps // 5) == 0:
            print(f"  step {s + 1}/{steps} loss={loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def eval_by_position(model, B, T, device, n_batches=8, seed0=50_000):
    """Return per-loop per-bucket loss, greedy agreement, and acceptance curves."""
    model.eval()
    n_loops = model.n_loops
    # bucket positions at prediction index p (predicting token p+1)
    edges = [0, 8, 16, 32, T]
    edges = sorted(set(e for e in edges if e <= T))
    buckets = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    sums = [[0.0] * len(buckets) for _ in range(n_loops + 1)]
    counts = [0] * len(buckets)
    agree = [0] * n_loops
    total = 0
    max_k = 4
    accept = [{k: 0 for k in range(1, max_k + 1)} for _ in range(n_loops)]
    accept_total = {k: 0 for k in range(1, max_k + 1)}
    with torch.no_grad():
        for i in range(n_batches):
            x = structured_batch(B, T, seed0 + i).to(device)
            final, per_li = model.forward_aux(x)
            final_logits = final[:, :-1]
            final_loss = F.cross_entropy(
                final_logits.reshape(-1, VOCAB), x[:, 1:].reshape(-1), reduction="none"
            ).view(B, T - 1)
            li_losses = []
            for lp in per_li:
                li_losses.append(F.cross_entropy(
                    lp[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1), reduction="none"
                ).view(B, T - 1))
            # per-bucket sums
            for bi, (lo, hi) in enumerate(buckets):
                lo = min(lo, T - 1)
                hi = min(hi, T - 1)
                if hi <= lo:
                    continue
                counts[bi] += B * (hi - lo)
                sums[n_loops][bi] += float(final_loss[:, lo:hi].sum().item())
                for li in range(n_loops):
                    sums[li][bi] += float(li_losses[li][:, lo:hi].sum().item())
            pred_final = final_logits.argmax(-1)
            for li in range(n_loops):
                pred_li = per_li[li][:, :-1].argmax(-1)
                agree[li] += int((pred_li == pred_final).sum().item())
                match = (pred_li == pred_final)
                # teacher-forced greedy block acceptance: first k draft tokens all match
                for k in range(1, max_k + 1):
                    if match.shape[1] >= k:
                        all_k = match.unfold(1, k, 1).all(-1)
                        accept[li][k] += int(all_k.sum())
            for k in range(1, max_k + 1):
                if T - 1 >= k:
                    accept_total[k] += B * (T - k)
            total += B * (T - 1)
    out = {"buckets": buckets,
           "overall": {"final": sums[n_loops]}, "by_position": {}}
    # compute means
    for bi, (lo, hi) in enumerate(buckets):
        c = counts[bi]
        name = f"{lo}-{hi}"
        out["by_position"][name] = {
            "final": round(sums[n_loops][bi] / c, 4) if c else None,
            **{f"li{li + 1}": round(sums[li][bi] / c, 4) if c else None
               for li in range(n_loops)},
        }
    # overall per-LI loss = weighted mean across buckets
    tot = sum(counts)
    out["per_li_loss"] = {
        **{f"li{li + 1}": round(sum(sums[li]) / tot, 4) for li in range(n_loops)},
        "final": round(sum(sums[n_loops]) / tot, 4),
    }
    out["li_greedy_agreement_with_final"] = {
        f"li{li + 1}": round(agree[li] / max(1, total), 4) for li in range(n_loops)}
    # block acceptance curves and expected accepted tokens per verification block
    spec = {}
    for li in range(n_loops):
        at_k = {}
        mean_acc = {}
        running = 0.0
        for k in range(1, max_k + 1):
            frac = (accept[li][k] / accept_total[k]) if accept_total[k] else 0.0
            at_k[str(k)] = round(frac, 4)
            running += frac
            mean_acc[str(k)] = round(running, 4)
        spec[f"li{li + 1}"] = {"accept_at_k": at_k, "mean_accepted_per_block": mean_acc}
    out["speculative_acceptance"] = spec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_loops", type=int, default=2)
    ap.add_argument("--state", type=int, default=16)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--chunk_size", type=int, default=16)
    ap.add_argument("--no_li_heads", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--aux_weight", type=float, default=0.1)
    ap.add_argument("--mem_rule", choices=["additive", "delta"], default="additive")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_batches", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/probe_looping.json")
    a = ap.parse_args()
    if a.quick:
        a.steps = min(a.steps, 6)
        a.batch = min(a.batch, 4)
        a.seq_len = min(a.seq_len, 32)
        a.eval_batches = min(a.eval_batches, 2)
        a.n_loops = min(a.n_loops, 2)
    device = a.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    if a.heads > 0 and a.state % a.heads != 0:
        a.heads = 1
    torch.manual_seed(a.seed)
    t0 = time.time()
    model = build(a.d_model, a.n_layers, a.n_loops, VOCAB, a.seq_len, a.state,
                  a.heads, a.chunk_size, not a.no_li_heads, device,
                  mem_rule=a.mem_rule, seed=a.seed)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"looped model: n_layers={a.n_layers} n_loops={a.n_loops} "
          f"mem_rule={a.mem_rule} params={n_params:,} li_heads={model.li_heads is not None}", flush=True)
    model = train_model(model, a.batch, a.seq_len, a.steps, a.lr, a.seed, device, a.aux_weight)
    metrics = eval_by_position(model, a.batch, a.seq_len, device,
                               n_batches=a.eval_batches)
    result = {
        "config": {"d_model": a.d_model, "n_layers": a.n_layers, "n_loops": a.n_loops,
                   "state": a.state, "heads": a.heads, "chunk_size": a.chunk_size,
                   "loop_li_heads": not a.no_li_heads, "steps": a.steps,
                   "batch": a.batch, "seq_len": a.seq_len, "aux_weight": a.aux_weight,
                   "mem_rule": a.mem_rule, "seed": a.seed,
                   "params": n_params, "quick": a.quick},
        "device": device,
        "wall_s": round(time.time() - t0, 1),
        **metrics,
    }
    print("per_li_loss:", json.dumps(result["per_li_loss"]))
    print("by_position:", json.dumps(result["by_position"]))
    print("agreement:", json.dumps(result["li_greedy_agreement_with_final"]))
    print("speculative_acceptance:", json.dumps(result["speculative_acceptance"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
