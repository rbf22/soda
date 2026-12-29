#!/usr/bin/env python3
"""Train a SODA smoke LM (GT tree-mixer or a baseline) on a tokenized slice.

Usage examples:
    python scripts/train.py --model gt  --out_dir results/smoke_gt  --max_steps 2000
    python scripts/train.py --model b1  --out_dir results/smoke_b1  --max_steps 2000
    python scripts/train.py --model b2  --out_dir results/smoke_b2  --max_steps 2000 --window 128
    python scripts/train.py --model b3  --out_dir results/smoke_b3  --max_steps 2000
"""
import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from gtcausal.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from gtcausal.data import TokenStore, load_token_store  # noqa: E402
from baselines import LinearAttentionLM, SlidingWindowLM, TransformerLM  # noqa: E402

VOCAB = 50304


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(args):
    if args.model == "gt":
        cfg = GTCausalConfig(
            vocab_size=VOCAB,
            d_model=args.d_model,
            n_layers=args.n_layers,
            max_train_len=args.ctx,
            gate_form=args.gate_form,
            merge_mlp=args.merge_mlp,
            use_expander=args.use_expander,
            leaf_mlp_hidden=args.leaf_mlp_hidden,
            gate_mlp_hidden=args.gate_mlp_hidden,
            local_attn_block=args.local_attn_block,
            local_attn_heads=args.local_attn_heads,
            prefix_attention=args.prefix_attention,
            block_readout=args.block_readout,
            node_channels=args.node_channels,
            associative_mem_state=args.associative_mem_state,
            associative_mem_heads=args.associative_mem_heads,
            associative_mem_mode=args.associative_mem_mode,
            associative_mem_normalize=args.associative_mem_normalize,
            associative_mem_hybrid=args.associative_mem_hybrid,
            associative_mem_key_feature=args.associative_mem_key_feature,
            associative_mem_count=args.associative_mem_count,
            associative_mem_count_mode=args.associative_mem_count_mode,
            associative_mem_count_readout=args.associative_mem_count_readout,
            associative_mem_count_init_bias=args.associative_mem_count_init_bias,
            associative_mem_readout_scale=args.associative_mem_readout_scale,
            associative_mem_small_o_init=args.associative_mem_small_o_init,
            associative_mem_qk_norm=args.associative_mem_qk_norm,
            associative_mem_value_norm=args.associative_mem_value_norm,
            associative_mem_input_norm=args.associative_mem_input_norm,
            associative_mem_decay=args.associative_mem_decay,
            associative_mem_decay_half_life_min=args.associative_mem_decay_half_life_min,
            associative_mem_decay_half_life_max=args.associative_mem_decay_half_life_max,
            associative_mem_chunk_size=args.associative_mem_chunk_size,
            associative_mem_rule=args.associative_mem_rule,
            associative_mem_delta_a_bias_init=args.associative_mem_delta_a_bias_init,
            tree_context=args.tree_context,
            sliding_attn_window=args.sliding_attn_window,
            sliding_attn_heads=args.sliding_attn_heads,
            n_loops=args.n_loops,
            loop_li_heads=args.loop_li_heads,
        )
        return GTCausalLM(cfg)
    if args.model == "b1":
        return TransformerLM(VOCAB, args.d_model, args.n_layers, args.n_heads, args.ctx)
    if args.model == "b2":
        return SlidingWindowLM(VOCAB, args.d_model, args.n_layers, args.n_heads, args.ctx, args.window)
    if args.model == "b3":
        return LinearAttentionLM(VOCAB, args.d_model, args.n_layers, args.n_heads, args.ctx,
                                 chunk_size=args.linear_attn_chunk_size)
    raise ValueError(args.model)


def get_batch(data, ctx, batch_size, generator=None):
    if isinstance(data, TokenStore):
        return data.get_batch(ctx, batch_size, generator=generator)
    ix = torch.randint(0, len(data) - ctx - 1, (batch_size,), generator=generator)
    xs = torch.stack([torch.from_numpy(data[i : i + ctx].astype(np.int64)) for i in ix])
    ys = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + ctx].astype(np.int64)) for i in ix])
    return xs, ys


@torch.no_grad()
def estimate_loss(model, data, ctx, batch_size, eval_iters, device, generator=None,
                  amp_ctx_factory=nullcontext):
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(data, ctx, batch_size, generator=generator)
        x, y = x.to(device), y.to(device)
        with amp_ctx_factory():
            logits = model(x)
        losses.append(F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1)).item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def generate(model, tok, prompt, max_new, ctx, device, temperature=0.9,
             amp_ctx_factory=nullcontext):
    model.eval()
    ids = tok.encode(prompt, add_special_tokens=False)
    if not ids:
        ids = [tok.eos_token_id]
    for _ in range(max_new):
        if len(ids) >= ctx:
            ids = ids[-ctx + 1 :]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with amp_ctx_factory():
            logits = model(x)[0, -1]
        probs = F.softmax(logits / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1).item()
        ids.append(nxt)
        if nxt == tok.eos_token_id:
            break
    model.train()
    return tok.decode(ids, skip_special_tokens=False)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gt", "b1", "b2", "b3"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_dir", default="data/smoke")
    ap.add_argument("--max_train_shards", type=int, default=0,
                    help="use only the first N train shards (0 = all; Stage 1 uses 1)")
    ap.add_argument("--d_model", type=int, default=96)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=2000)
    ap.add_argument("--target_tokens", type=int, default=0,
                    help="if >0, set max_steps so bs*grad_accum*ctx*steps >= target_tokens")
    ap.add_argument("--eval_interval", type=int, default=100)
    ap.add_argument("--ckpt_interval", type=int, default=0,
                    help="save full optimizer ckpt.pt every N steps (0 = every eval interval)")
    ap.add_argument("--eval_iters", type=int, default=20)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup_frac", type=float, default=0.01)
    ap.add_argument("--min_lr_frac", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--gate_form", default="sum_rmsnorm")  # FLM; was "A"
    ap.add_argument("--merge_mlp", action="store_true")
    ap.add_argument("--use_expander", action="store_true")
    ap.add_argument("--leaf_mlp_hidden", type=int, default=0)   # 0 => 4*d_model
    ap.add_argument("--gate_mlp_hidden", type=int, default=0)   # 0 => 4*d_model
    ap.add_argument("--local_attn_block", type=int, default=0)  # 0 = off; e.g. 64
    ap.add_argument("--local_attn_heads", type=int, default=4)
    ap.add_argument("--prefix_attention", action="store_true")  # attend over Fenwick prefix blocks
    ap.add_argument("--block_readout", action="store_true")      # widen readout: concat(fold P, block-attended)
    ap.add_argument("--node_channels", type=int, default=1)      # K channel vectors per tree node (multi-slot block bank)
    ap.add_argument("--associative_mem_state", type=int, default=0)  # 0=off; e.g. 32/64
    ap.add_argument("--associative_mem_heads", type=int, default=1)  # split state into h heads
    ap.add_argument("--associative_mem_mode", default="fenwick", choices=["fenwick", "global"])
    ap.add_argument("--associative_mem_normalize", action="store_true")  # z register + normalized readout
    ap.add_argument("--associative_mem_hybrid", action="store_true")     # raw + normalized recall
    ap.add_argument("--associative_mem_key_feature", default="raw", choices=["raw", "relu", "softplus"])
    ap.add_argument("--associative_mem_count", action="store_true")      # exactly associative c register
    ap.add_argument("--associative_mem_count_mode", default="learned_softplus", choices=["learned_softplus", "unit"])
    ap.add_argument("--associative_mem_count_readout", default="log1p", choices=["identity", "log1p", "saturating"])
    ap.add_argument("--associative_mem_count_init_bias", type=float, default=0.0)
    ap.add_argument("--associative_mem_readout_scale", action="store_true")  # raw readout / sqrt(d_state)
    ap.add_argument("--associative_mem_small_o_init", action="store_true")  # o_proj init std 0.02/sqrt(d_state)
    ap.add_argument("--associative_mem_qk_norm", action="store_true")       # RMSNorm queries & keys (unit-norm QK)
    ap.add_argument("--associative_mem_value_norm", action="store_true")    # RMSNorm values (bounds M)
    ap.add_argument("--associative_mem_input_norm", action="store_true")    # RMSNorm memory input u
    ap.add_argument("--associative_mem_decay", action="store_true")         # per-head fixed recency decay (needs chunk_size>0)
    ap.add_argument("--associative_mem_decay_half_life_min", type=float, default=64.0)
    ap.add_argument("--associative_mem_decay_half_life_max", type=float, default=4096.0)
    ap.add_argument("--associative_mem_chunk_size", type=int, default=0)    # >0 = chunkwise memory (linear memory at long ctx)
    ap.add_argument("--associative_mem_rule", default="additive", choices=["additive", "delta"])
    ap.add_argument("--associative_mem_delta_a_bias_init", type=float, default=-1.0)
    ap.add_argument("--n_loops", type=int, default=1)                      # >1 = weight-tied looping over the layer stack
    ap.add_argument("--loop_li_heads", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--loop_aux_weight", type=float, default=0.0)          # auxiliary loss weight on per-LI heads
    ap.add_argument("--tree_context", action=argparse.BooleanOptionalAction, default=True)  # --no-tree_context removes the tree pathway
    ap.add_argument("--sliding_attn_window", type=int, default=0)           # 0 = off; e.g. 256 causal sliding-window attention
    ap.add_argument("--sliding_attn_heads", type=int, default=8)
    ap.add_argument("--linear_attn_chunk_size", type=int, default=64)     # b3 GLA chunk size
    ap.add_argument("--max_grad_norm_skip", type=float, default=0.0)  # >0: skip optimizer step when pre-clip grad norm exceeds this
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="float32")  # FLM default; float32 avoids Kaggle fp16 NaN; bf16 needs CUDA-Ampere
    ap.add_argument("--amp", action="store_true",
                    help="mixed precision autocast with fp32 master weights/optimizer")
    ap.add_argument("--amp_dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the model for training/eval (CUDA only; large speedup for the tree pathway)")
    ap.add_argument("--resume", default=None, help="checkpoint to resume (model+optimizer+step+RNG)")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--sample_len", type=int, default=80)
    ap.add_argument("--prompt", default="Once upon a time")
    return ap


def main():
    args = build_parser().parse_args()
    if args.target_tokens > 0:
        tokens_per_step = args.batch_size * args.grad_accum * args.ctx
        args.max_steps = math.ceil(args.target_tokens / tokens_per_step)
        print(f"target_tokens={args.target_tokens:,} -> max_steps={args.max_steps:,} "
              f"({tokens_per_step:,} tokens/step)", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))  # Kaggle/CUDA first; NOT silent-CPU
    device_type = device.type if isinstance(device, torch.device) else device.split(":")[0]
    if args.ckpt_interval < 0:
        raise ValueError("--ckpt_interval must be >= 0")
    if (args.ckpt_interval > 0 and args.eval_interval > 0
            and args.ckpt_interval % args.eval_interval != 0):
        print(f"warning: ckpt_interval={args.ckpt_interval} is not a multiple of "
              f"eval_interval={args.eval_interval}; checkpoints save only on matching eval steps",
              flush=True)
    dtype = getattr(torch, args.dtype)
    amp_dtype = getattr(torch, args.amp_dtype)
    amp_enabled = bool(args.amp)
    if amp_enabled and device_type not in ("cuda", "cpu"):
        print(f"warning: --amp supports cuda/cpu, disabling on {device_type}", flush=True)
        amp_enabled = False
    if amp_enabled and dtype != torch.float32:
        print(f"warning: --amp expects fp32 master weights (--dtype float32), got {args.dtype}", flush=True)
    amp_ctx_factory = (
        (lambda: torch.autocast(device_type=device_type, dtype=amp_dtype))
        if amp_enabled else nullcontext
    )
    print(f"device={device} dtype={args.dtype} amp={'on:'+args.amp_dtype if amp_enabled else 'off'} model={args.model}", flush=True)

    model = build_model(args).to(device).to(dtype)
    n_params = count_params(model)
    print(f"params={n_params:,}", flush=True)

    train_data = load_token_store(args.data_dir, "train",
                                  max_shards=args.max_train_shards or None)
    val_data = load_token_store(args.data_dir, "val")
    print(f"train_tokens={len(train_data):,} val_tokens={len(val_data):,} "
          f"train_shards={len(train_data.paths)} val_shards={len(val_data.paths)}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    summary_path = os.path.join(args.out_dir, "summary.json")

    # optimizer (only dense params with grad); per-head decay rates are log-rates, not
    # weights, so they are excluded from AdamW weight decay.
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    decay_params = [p for n, p in named if "decay_rate" not in n]
    no_decay_params = [p for n, p in named if "decay_rate" in n]
    clip_params = decay_params + no_decay_params
    if no_decay_params:
        groups = [
            {"params": decay_params, "weight_decay": args.wd},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
    else:
        groups = decay_params
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))

    start_step = 0
    best_val = float("inf")
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, opt, map_location=device)
        start_step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("best_val", float("inf")))
        # ckpt.pt stores the pre-eval best_val; best.pt may hold a better value from the
        # last eval before a crash/interruption. Don't let a resumed run regress best.pt.
        sibling_best = os.path.join(os.path.dirname(os.path.abspath(args.resume)), "best.pt")
        if os.path.exists(sibling_best) and os.path.abspath(sibling_best) != os.path.abspath(args.resume):
            bckpt = torch.load(sibling_best, map_location="cpu", weights_only=False)
            best_val = min(best_val, float(bckpt.get("best_val", float("inf"))))
            del bckpt
        extra = ckpt.get("extra", {})
        if "torch_rng" in extra:
            torch.set_rng_state(extra["torch_rng"].cpu())
        if "numpy_rng" in extra:
            np.random.set_state(extra["numpy_rng"])
        print(f"resumed from {args.resume} at step {start_step}", flush=True)

    raw_model = model
    if args.compile:
        if device_type == "cuda":
            model = torch.compile(raw_model)
            print("torch.compile enabled", flush=True)
        else:
            print(f"warning: --compile only supported on cuda, ignoring on {device_type}", flush=True)

    warmup = max(1, int(args.warmup_frac * args.max_steps))
    min_lr = args.lr * args.min_lr_frac

    def lr_at(step):
        if step < warmup:
            return args.lr * step / warmup
        t = (step - warmup) / max(1, args.max_steps - warmup)
        return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * t))

    if device_type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tokens_seen = 0
    skipped_steps = 0
    # Dedicated data RNGs so batches are comparable across architectures/seeds setup
    # (global RNG consumption differs by model init; dedicated gens do not). Note: these
    # generators are not checkpointed, so a resumed run's batch sequence diverges from an
    # uninterrupted run with the same seed.
    train_gen = torch.Generator().manual_seed(args.seed + 777)
    eval_gen = torch.Generator().manual_seed(args.seed + 888)
    model.train()
    for step in range(start_step + 1, args.max_steps + 1):
        lr = lr_at(step - 1)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_accum = torch.zeros((), device=device, dtype=torch.float32)
        for _micro in range(args.grad_accum):
            x, y = get_batch(train_data, args.ctx, args.batch_size, generator=train_gen)
            x, y = x.to(device), y.to(device)
            with amp_ctx_factory():
                if args.n_loops > 1 and args.loop_aux_weight > 0:
                    logits, li_logits = model.forward_aux(x)
                    loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
                    if li_logits:
                        aux = sum(F.cross_entropy(lp.reshape(-1, VOCAB), y.reshape(-1))
                                  for lp in li_logits) / len(li_logits)
                        loss = loss + args.loop_aux_weight * aux
                else:
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
            loss_accum = loss_accum + loss.detach().float()
            (loss / args.grad_accum).backward()
            tokens_seen += x.numel()
        train_loss = (loss_accum / args.grad_accum).item()  # single sync per optimizer step
        if not math.isfinite(train_loss):
            print(f"step {step}: NON-FINITE LOSS {train_loss}; aborting", flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"event": "nan", "step": step}) + "\n")
            sys.exit(1)
        grad_norm = torch.nn.utils.clip_grad_norm_(clip_params, args.clip).item()
        if args.max_grad_norm_skip > 0 and grad_norm > args.max_grad_norm_skip:
            skipped_steps += 1
            print(f"step {step}: GRAD SKIP norm={grad_norm:.1f} > {args.max_grad_norm_skip}; skipping update", flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"event": "grad_skip", "step": step, "grad_norm": grad_norm}) + "\n")
            continue
        opt.step()

        if step % args.eval_interval == 0 or step == args.max_steps:
            val_loss = estimate_loss(model, val_data, args.ctx, args.batch_size, args.eval_iters,
                                     device, generator=eval_gen, amp_ctx_factory=amp_ctx_factory)
            dt = time.time() - t0
            tok_s = tokens_seen / dt
            rec = {
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": lr,
                "grad_norm": grad_norm,
                "tokens_s": tok_s,
                "tokens_seen": tokens_seen,
                "wall_s": dt,
                "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1e9
                                  if device_type == "cuda" else None),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step}/{args.max_steps} | loss {train_loss:.4f} val {val_loss:.4f} | {tok_s:.0f} tok/s | {dt:.0f}s", flush=True)
            ckpt_extra = {"torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state()}
            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss
            save_full = (
                args.ckpt_interval <= 0
                or step % args.ckpt_interval == 0
                or step == args.max_steps
            )
            if save_full:
                save_checkpoint(
                    os.path.join(args.out_dir, "ckpt.pt"), raw_model, opt, step=step, best_val=best_val,
                    extra=ckpt_extra,
                )
            if is_best:
                # Best model is exported without optimizer state: enough for evaluation,
                # generation, and release; resume still uses the full ckpt.pt above.
                save_checkpoint(
                    os.path.join(args.out_dir, "best.pt"), raw_model, optimizer=None,
                    step=step, best_val=best_val, extra=ckpt_extra,
                )

    json.dump(
        {
            "model": args.model,
            "params": n_params,
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "ctx": args.ctx,
            "best_val_loss": best_val,
            "max_steps": args.max_steps,
            "tokens_seen": tokens_seen,
            "wall_s": time.time() - t0,
            "device": device,
            "dtype": args.dtype,
            "seed": args.seed,
            "skipped_steps": skipped_steps,
            "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1e9
                              if device_type == "cuda" else None),
            "args": vars(args),
        },
        open(summary_path, "w"),
        indent=2,
    )
    print(f"done. best_val_loss={best_val:.4f}", flush=True)

    # optional text samples (load tokenizer once at the end)
    if args.samples > 0:
        try:
            from transformers import GPT2TokenizerFast
            tok = GPT2TokenizerFast.from_pretrained("gpt2")
        except Exception as exc:  # sampling is optional; don't fail a finished run
            print(f"skipping samples ({type(exc).__name__}: {exc})", flush=True)
            return
        tok.model_max_length = 10 ** 9
        samples_path = os.path.join(args.out_dir, "samples.txt")
        load_checkpoint(os.path.join(args.out_dir, "best.pt"), raw_model, map_location=device)
        with open(samples_path, "w") as f:
            for i in range(args.samples):
                text = generate(raw_model, tok, args.prompt, args.sample_len, args.ctx, device,
                                amp_ctx_factory=amp_ctx_factory)
                f.write(f"--- sample {i} ---\n{text}\n\n")
                print(f"sample {i}: {text[:120]}...", flush=True)


if __name__ == "__main__":
    main()
