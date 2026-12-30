#!/usr/bin/env python3
"""Eval-only component ablation + branch/attention diagnostics for Stage-1 checkpoints.

Loads a trained checkpoint, evaluates it on a fixed set of validation windows (paired
across configurations), then re-evaluates with individual GT components zeroed:
  sliding  -> drop the sliding-window attention branch (SlidingWindowAttention)
  tree     -> tree_context=False (prefix context P zeroed; leaf/token-output path kept)
  memory   -> drop the associative memory branch
  all      -> sliding + tree + memory (token pathway + MLP only)

With --stats, also reports per-layer branch output RMS relative to the residual stream
and sliding-attention statistics (entropy / self-attention mass / attended distance) on
the first validation batch.

The same windows are used for every config so delta losses are paired; we report the
mean paired delta and its batch-level standard error.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import run_arm  # noqa: E402
import train  # noqa: E402
from gtcausal.data import load_token_store  # noqa: E402

VOCAB = 50304
BUCKETS = [0, 1, 4, 16, 64, 256, 1024, 2048]


def build_model(arm: str, data_dir: str, ctx: int, device: str):
    ra = run_arm.parse_args(["--arm", arm, "--data_dir", data_dir, "--ctx", str(ctx)])
    args = train.build_parser().parse_args(run_arm.build_arm_args(arm, ra))
    torch.manual_seed(0)
    return train.build_model(args)


def load_weights(model, checkpoint: str, device: str):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"WARN load_state_dict missing={len(missing)} unexpected={len(unexpected)}", flush=True)


def gt_layers(model):
    layers = getattr(model, "layers", None)
    if layers is None:
        blocks = getattr(model, "blocks", None)
        if blocks is not None:
            return []
        return []
    return list(layers)


def apply_ablation(model, name: str):
    """Mutate GT model in place; returns a restore callable."""
    restores = []
    for layer in gt_layers(model):
        if name in ("sliding", "all") and hasattr(layer, "sliding_attn"):
            old = layer.sliding_attn
            layer.sliding_attn = None
            restores.append((layer, "sliding_attn", old))
        if name in ("tree", "all"):
            old = layer.tree_context
            layer.tree_context = False
            restores.append((layer, "tree_context", old))
        if name in ("memory", "all") and hasattr(layer, "assoc_mem"):
            old = layer.assoc_mem
            layer.assoc_mem = None
            restores.append((layer, "assoc_mem", old))

    def restore():
        for layer, attr, old in restores:
            setattr(layer, attr, old)

    return restore


@torch.no_grad()
def eval_config(model, batches, device, buckets, amp=False):
    """Returns total loss, per-bucket loss, and per-batch total losses."""
    bsums = [0.0] * (len(buckets) - 1)
    bn = [0] * (len(buckets) - 1)
    batch_losses = []
    ctx_amp = torch.autocast("cuda", dtype=torch.bfloat16) if (amp and device == "cuda") else None
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        if ctx_amp is not None:
            with ctx_amp:
                logits = model(x)
        else:
            logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1), reduction="none").view(x.shape[0], x.shape[1])
        loss = loss.float().cpu()
        batch_losses.append(loss.mean().item())
        for i in range(len(buckets) - 1):
            lo, hi = buckets[i], buckets[i + 1]
            bsums[i] += loss[:, lo:hi].sum().item()
            bn[i] += loss.shape[0] * (hi - lo)
    total = sum(bsums) / sum(bn)
    per_bucket = [bsums[i] / bn[i] for i in range(len(bsums))]
    return {"total": total, "buckets": per_bucket, "batch_losses": batch_losses}


def paired_delta(base, other, buckets):
    b = np.asarray(base["batch_losses"])
    o = np.asarray(other["batch_losses"])
    d = o - b
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    bd = [other["buckets"][i] - base["buckets"][i] for i in range(len(base["buckets"]))]
    return {"delta_total": float(o.mean() - b.mean()), "se_total": se, "delta_buckets": bd}


@torch.no_grad()
def branch_stats(model, x_batch, buckets):
    """Per-layer branch output RMS / residual RMS + sliding attention statistics."""
    layers = gt_layers(model)
    if not layers:
        return transformer_stats(model, x_batch)
    x = x_batch
    # We re-run the model layer-by-layer manually via forward hooks on the full model is
    # awkward because TreeMixerLayer hides the residual add; instead run the full forward
    # with hooks that capture module outputs and the layer input norm.
    cur_stats = []
    handles = []
    layer_input_rms = {}

    def make_io_hook(idx):
        def hook(module, inp, out):
            t = inp[0] if isinstance(inp, (tuple, list)) else inp
            layer_input_rms[idx] = float(t.detach().float().pow(2).mean().sqrt().item())
        return hook

    def make_out_hook(idx, name, store):
        def hook(module, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            store.setdefault(idx, {})[name] = float(t.detach().float().pow(2).mean().sqrt().item())
        return hook

    branch_rms = {}
    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_io_hook(i)))
        if getattr(layer, "sliding_attn", None) is not None:
            handles.append(layer.sliding_attn.register_forward_hook(make_out_hook(i, "sliding", branch_rms)))
        if getattr(layer, "assoc_mem", None) is not None:
            handles.append(layer.assoc_mem.register_forward_hook(make_out_hook(i, "memory", branch_rms)))
        if getattr(layer, "swiglu", None) is not None:
            handles.append(layer.swiglu.register_forward_hook(make_out_hook(i, "swiglu", branch_rms)))
        if getattr(layer, "tok_out", None) is not None:
            # tok_out output is tree_out pre-memory; includes u gate + prefix context
            handles.append(layer.tok_out.register_forward_hook(make_out_hook(i, "tok_out", branch_rms)))

    model(x_batch)
    for h in handles:
        h.remove()

    for i in range(len(layers)):
        d = {"layer_input_rms": layer_input_rms.get(i)}
        for name, v in branch_rms.get(i, {}).items():
            d[f"{name}_rms"] = v
            if d["layer_input_rms"]:
                d[f"{name}_ratio"] = v / max(d["layer_input_rms"], 1e-8)
        cur_stats.append(d)

    # Sliding attention diagnostics (explicit softmax per window) on a smaller slice:
    # use up to 4 sequences and positions 0..ctx.
    B, T = x_batch.shape
    T_use = min(T, 2048)
    W = None
    diag = []
    # Re-run forward capture of sliding inputs/outputs via hooks on sliding modules:
    # we recompute q,k,v from the captured input to each sliding module.
    # Simplest reliable route: hook the sliding module's forward to intercept its input x.
    # We attach a pre-hook to stash the input, then recompute attention stats.
    stash = {}

    def make_pre_hook(i):
        def hook(module, inp):
            stash[i] = inp[0].detach()
        return hook

    sh = []
    for i, layer in enumerate(layers):
        if getattr(layer, "sliding_attn", None) is not None:
            sh.append(layer.sliding_attn.register_forward_pre_hook(make_pre_hook(i)))
    model(x_batch)
    for h in sh:
        h.remove()

    for i, layer in enumerate(layers):
        attn = getattr(layer, "sliding_attn", None)
        if attn is None or i not in stash:
            continue
        inp = stash[i]  # [B, T_use, D] post norm_sliding
        Bx, Tx, D = inp.shape
        W = attn.window
        pos = torch.arange(0, Tx, device=inp.device)
        q, k, v = attn.qkv_heads(inp, pos)  # [B,H,T,hd]
        scout = 0.0
        ent_acc = 0.0
        self_acc = 0.0
        dist_acc = 0.0
        max_acc = 0.0
        arg_acc = 0.0
        n_tok = 0
        scale = 1.0 / (attn.head_dim ** 0.5)
        for s0 in range(0, Tx, W):
            s1 = min(Tx, s0 + W)
            qpos = pos[s0:s1]
            ki0 = max(0, s0 - W + 1)
            kpos = pos[ki0:s1]
            allowed = (kpos[None, :] <= qpos[:, None]) & (kpos[None, :] > qpos[:, None] - W)
            # manual attention in float32
            qs = q[:, :, s0:s1].float()
            ks = k[:, :, ki0:s1].float()
            scores = torch.einsum("bhid,bhjd->bhij", qs, ks) * scale
            scores = scores.masked_fill(~allowed[None, None], float("-inf"))
            probs = torch.softmax(scores, dim=-1)  # [B,H,Lq,Lk]
            logp = torch.log(probs.clamp_min(1e-12))
            ent = -(probs * logp).sum(-1)  # [B,H,Lq]
            ent_acc += ent.sum().item()
            # self attention mass (current key included at diagonal)
            self_acc += probs.diagonal(dim1=-2, dim2=-1).sum().item()
            # expected distance: qpos - kpos
            dist = (qpos[:, None] - kpos[None, :]).float()  # [Lq,Lk]
            dist_acc += (probs * dist[None, None]).sum(-1).sum().item()
            max_acc += probs.max(-1).values.sum().item()
            argmax_idx = probs.argmax(-1)
            arg_dist = dist.unsqueeze(0).unsqueeze(0).expand_as(probs).gather(-1, argmax_idx[..., None])
            arg_acc += arg_dist.float().sum().item()
            n_tok += probs.shape[0] * probs.shape[1] * (s1 - s0)
        diag.append({
            "layer": i,
            "window": W,
            "entropy_nats": ent_acc / n_tok,
            "entropy_frac_logW": (ent_acc / n_tok) / np.log(max(W, 2)),
            "self_attn_mass": self_acc / n_tok,
            "mean_attended_distance": dist_acc / n_tok,
            "mean_max_weight": max_acc / n_tok,
            "mean_argmax_distance": arg_acc / n_tok,
        })
    # free stash
    stash.clear()
    return {"branches": cur_stats, "sliding_diag": diag}



@torch.no_grad()
def transformer_stats(model, x_batch):
    """Branch RMS ratios and causal attention statistics for baseline TransformerLM."""
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        return None
    blocks = list(blocks)
    B, T = x_batch.shape
    T_use = min(T, 2048)
    x_batch = x_batch[:, :T_use]
    layer_in, br, stash = {}, {}, {}

    def mk_io(i):
        def h(mod, inp, out):
            t = inp[0] if isinstance(inp, (tuple, list)) else inp
            layer_in[i] = float(t.detach().float().pow(2).mean().sqrt().item())
        return h

    def mk_out(i, name):
        def h(mod, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            br.setdefault(i, {})[name] = float(t.detach().float().pow(2).mean().sqrt().item())
        return h

    def mk_pre(i):
        def h(mod, inp):
            stash[i] = inp[0].detach()
        return h

    hs = []
    for i, blk in enumerate(blocks):
        hs.append(blk.register_forward_hook(mk_io(i)))
        hs.append(blk.attn.register_forward_hook(mk_out(i, "attn")))
        hs.append(blk.mlp.register_forward_hook(mk_out(i, "mlp")))
        hs.append(blk.attn.register_forward_pre_hook(mk_pre(i)))
    model(x_batch)
    for h in hs:
        h.remove()

    branches = []
    for i in range(len(blocks)):
        d = {"layer_input_rms": layer_in.get(i)}
        for name, v in br.get(i, {}).items():
            d[f"{name}_rms"] = v
            if d["layer_input_rms"]:
                d[f"{name}_ratio"] = v / max(d["layer_input_rms"], 1e-8)
        branches.append(d)

    diag = []
    for i, blk in enumerate(blocks):
        attn = blk.attn
        inp = stash[i]
        Tx = inp.shape[1]
        pos = torch.arange(0, Tx, device=inp.device)
        qkv = attn.qkv(inp).reshape(B, Tx, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        q = attn._rope(qkv[0], pos)
        k = attn._rope(qkv[1], pos)
        scale = 1.0 / (attn.head_dim ** 0.5)
        ent_acc = self_acc = dist_acc = max_acc = arg_acc = 0.0
        n_tok = 0
        step = 256
        for s0 in range(0, Tx, step):
            s1 = min(Tx, s0 + step)
            qs = q[:, :, s0:s1].float()
            ks = k[:, :, :s1].float()
            scores = torch.einsum("bhid,bhjd->bhij", qs, ks) * scale
            qpos = pos[s0:s1]
            allowed = pos[:s1][None, :] <= qpos[:, None]
            scores = scores.masked_fill(~allowed[None, None], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            logp = torch.log(probs.clamp_min(1e-12))
            ent_acc += (-(probs * logp).sum(-1)).sum().item()
            self_acc += probs.diagonal(dim1=-2, dim2=-1).sum().item()
            dist = (qpos[:, None] - pos[:s1][None, :]).float()
            dist_acc += (probs * dist[None, None]).sum(-1).sum().item()
            max_acc += probs.max(-1).values.sum().item()
            argmax_idx = probs.argmax(-1)
            arg_dist = dist.unsqueeze(0).unsqueeze(0).expand_as(probs).gather(-1, argmax_idx[..., None])
            arg_acc += arg_dist.float().sum().item()
            n_tok += probs.shape[0] * probs.shape[1] * (s1 - s0)
        diag.append({
            "layer": i,
            "window": Tx,
            "entropy_nats": ent_acc / n_tok,
            "entropy_frac_logW": (ent_acc / n_tok) / np.log(max(Tx, 2)),
            "self_attn_mass": self_acc / n_tok,
            "mean_attended_distance": dist_acc / n_tok,
            "mean_max_weight": max_acc / n_tok,
            "mean_argmax_distance": arg_acc / n_tok,
        })
    return {"branches": branches, "sliding_diag": diag}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default=None)
    p.add_argument("--ablate", default="sliding,tree,memory,all",
                   help="comma list of configs: none,sliding,tree,memory,all")
    p.add_argument("--stats", action="store_true")
    p.add_argument("--window_override", default="", help="comma list of sliding windows to try at eval")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    device = a.device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = build_model(a.arm, a.data_dir, a.ctx, device)
    load_weights(model, a.checkpoint, device)
    model.to(device).eval()

    val = load_token_store(a.data_dir, "val")
    gen = torch.Generator().manual_seed(a.seed)
    batches = []
    for _ in range(a.iters):
        x, y = val.get_batch(a.ctx, a.batch, generator=gen)
        batches.append((x, y))

    buckets = [b for b in BUCKETS if b < a.ctx] + [a.ctx]
    configs = [c.strip() for c in a.ablate.split(",") if c.strip()]
    if "none" not in configs:
        configs = ["none"] + [c for c in configs if c != "none"]
    results = {}
    base_res = None
    for cfg in configs:
        restore = apply_ablation(model, cfg) if cfg != "none" else (lambda: None)
        try:
            res = eval_config(model, batches, device, buckets, amp=a.amp)
        finally:
            restore()
        if cfg == "none":
            base_res = res
            results[cfg] = {"total": res["total"], "buckets": res["buckets"]}
        else:
            results[cfg] = {"total": res["total"], "buckets": res["buckets"],
                            **paired_delta(base_res, res, buckets)}
        print(f"{a.arm} cfg={cfg:<8} val={res['total']:.4f}", flush=True)
    if a.window_override:
        wins = [int(x) for x in a.window_override.split(",") if x.strip()]
        for W in wins:
            saved = []
            for layer in gt_layers(model):
                sa = getattr(layer, "sliding_attn", None)
                if sa is not None:
                    saved.append((sa, sa.window))
                    sa.window = W
            try:
                res = eval_config(model, batches, device, buckets, amp=a.amp)
            finally:
                for sa, old_w in saved:
                    sa.window = old_w
            results[f"window_{W}"] = {"total": res["total"], "buckets": res["buckets"],
                                      **paired_delta(base_res, res, buckets)}
            print(f"{a.arm} window={W:<5} val={res['total']:.4f} delta={results[f'window_{W}']['delta_total']:+.4f}", flush=True)
    out = {
        "arm": a.arm, "checkpoint": a.checkpoint, "device": device,
        "ctx": a.ctx, "batch": a.batch, "iters": a.iters, "seed": a.seed,
        "tokens": a.iters * a.batch * a.ctx,
        "buckets": buckets,
        "configs": results,
    }
    if a.stats:
        x0, _ = batches[0]
        out["stats"] = branch_stats(model, x0.to(device), buckets)
    json.dump(out, open(a.out, "w"), indent=2)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
