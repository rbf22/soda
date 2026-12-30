#!/usr/bin/env python3
"""Launch the long-context architecture comparison arms (Stage 1 decomposition).

Each arm is a named configuration of the GT causal model (or a transformer control)
built on top of ``scripts/train.py``. All GT arms share the tree token pathway
(leaf/gate MLPs with 2x widths, ``pna`` gates, d512/n16/ctx2048 by default) and
differ only in the context pathway switches:

  memv3_delta             tree + small memory (state 64, 1 head) RWKV-7 delta-rule (chunked)
  memv3_delta_s512        tree + delta-rule state 512 (8x64)
  memv3_delta_s1024       tree + delta-rule state 1024 (16x64)
  memv3_delta_s1024_w512  tree + delta state 1024 + sliding window 512
  memv3_delta_s1024_w1024 tree + delta state 1024 + sliding window 1024
  looped_memv3            half the unique layers looped twice (weight-tied) + per-LI heads
  looped_memv3_delta      looped_memv3 with delta-rule memory
  tree_only               tree, no associative memory
  mem_only_small          no tree + small additive memory (legacy reference)
  mem_only_small_delta    no tree + small delta-rule memory (tree-off decomposition)
  mem_only_large          no tree + large memory (state=d_model, 8 heads, decay, chunked)
  mem_only_large_delta    no tree + large delta-rule memory (chunked)
  tree_mem_large          tree + large decayed additive memory
  tree_mem_large_delta    tree + large delta-rule memory
  sliding_mem_large       no tree + sliding window + large decayed additive memory
  sliding_mem_large_delta no tree + sliding window 512 + large delta-rule memory
  sliding_tree_mem_large  tree + sliding window + large decayed additive memory
  sliding_tree_mem_large_delta       tree + sliding window 512 + large delta memory
  sliding_tree_mem_large_delta_w1024 tree + sliding window 1024 + large delta memory
  sliding_mem_small       no tree + sliding window + small additive memory
  sliding_only            no tree + no memory + sliding window 512 (GT token pathway control)
  sliding_transformer     sliding-window transformer control at d512 (baseline b2)
  sliding_transformer_768 parameter-matched sliding-window control at d768
  gla_512                 gated linear attention control at d512 (baseline b3, 8 heads)
  gla_768                 parameter-matched GLA control at d768 (12 heads)
  transformer_512         full transformer control at d512 (baseline b1)
  transformer_768         full transformer control at d768 (baseline b1, prior scaling control)

Usage:
    python scripts/run_arm.py --list
    python scripts/run_arm.py --arm memv3_delta --data_dir /path/to/data --out_dir results/arms
    python scripts/run_arm.py --arm memv3_delta --dry_run
    python scripts/run_arm.py --arm all --smoke          # tiny local build/train check

Arm names accept an optional ``:seed`` suffix (e.g. ``memv3:1``); the seed is
forwarded to ``train.py``. ``--smoke`` overrides the sizes to a tiny local preset.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = dict(
    d_model=512, n_layers=16, ctx=2048, batch_size=1, grad_accum=16,
    # 1B tokens at bs1 * ga16 * ctx2048 = 30,518 steps. Override for pilots/smoke.
    max_steps=30518, eval_interval=100, ckpt_interval=0, eval_iters=20, lr=6e-4, wd=0.1,
    seed=0,
)
SMOKE = dict(
    d_model=64, n_layers=2, ctx=128, batch_size=2, grad_accum=1,
    max_steps=4, eval_interval=2, eval_iters=1, lr=6e-4, wd=0.1,
    sliding_window=32, chunk_size=16, max_len=128,
)

# shared associative memory suffix: QK/value normalization + exact unit count with
# saturating readout (the v27/v35 mem-v3 recipe).
MEM_COMMON = [
    "--associative_mem_mode", "global",
    "--associative_mem_qk_norm",
    "--associative_mem_value_norm",
    "--associative_mem_count",
    "--associative_mem_count_mode", "unit",
    "--associative_mem_count_readout", "saturating",
]

ARMS = [
    "memv3_delta",
    "memv3_delta_s512",
    "memv3_delta_s1024",
    "memv3_delta_s1024_w512",
    "memv3_delta_s1024_w1024",
    "looped_memv3",
    "looped_memv3_delta",
    "tree_only",
    "mem_only_small",
    "mem_only_small_delta",
    "mem_only_large",
    "mem_only_large_delta",
    "tree_mem_large",
    "tree_mem_large_delta",
    "sliding_mem_large",
    "sliding_mem_large_delta",
    "sliding_tree_mem_large",
    "sliding_tree_mem_large_delta",
    "sliding_tree_mem_large_delta_w1024",
    "sliding_mem_small",
    "sliding_only",
    "sliding_transformer",
    "sliding_transformer_768",
    "gla_512",
    "gla_768",
    "transformer_512",
    "transformer_768",
]


def _gt_base(a, out_dir: str, n_layers: int | None = None) -> list[str]:
    return [
        "--model", "gt",
        "--out_dir", out_dir,
        "--d_model", str(a.d_model),
        "--n_layers", str(n_layers if n_layers is not None else a.n_layers),
        "--ctx", str(a.ctx),
        "--gate_form", "pna",
        "--leaf_mlp_hidden", str(2 * a.d_model),
        "--gate_mlp_hidden", str(2 * a.d_model),
    ]


def _common_train_args(a) -> list[str]:
    return [
        "--data_dir", a.data_dir,
        "--batch_size", str(a.batch_size),
        "--grad_accum", str(a.grad_accum),
        "--max_steps", str(a.max_steps),
        "--eval_interval", str(a.eval_interval),
        "--ckpt_interval", str(a.ckpt_interval),
        "--eval_iters", str(a.eval_iters),
        "--lr", str(a.lr),
        "--wd", str(a.wd),
        "--seed", str(a.seed),
        "--dtype", a.dtype,
        "--amp_dtype", a.amp_dtype,
    ] + (["--max_train_shards", str(a.max_train_shards)]
         if getattr(a, "max_train_shards", 0) else []) \
      + (["--target_tokens", str(a.target_tokens)]
         if getattr(a, "target_tokens", 0) else []) \
      + (["--compile"] if getattr(a, "compile", False) else []) \
      + (["--amp"] if getattr(a, "amp", False) else []) \
      + (["--device", a.device] if a.device else []) \
      + (["--resume", a.resume] if getattr(a, "resume", None) else [])


def _small_mem_args(a) -> list[str]:
    state = min(64, a.d_model) if a.smoke else 64
    return ["--associative_mem_state", str(state), "--associative_mem_heads", "1"] + MEM_COMMON


def _large_mem_args(a, delta: bool = False) -> list[str]:
    args = ["--associative_mem_state", str(a.d_model), "--associative_mem_heads", "8"] + MEM_COMMON
    if delta:
        args += ["--associative_mem_rule", "delta", "--associative_mem_chunk_size", str(a.chunk_size)]
    else:
        args += ["--associative_mem_decay", "--associative_mem_chunk_size", str(a.chunk_size)]
    return args


def _delta_state_args(a, state: int, heads: int) -> list[str]:
    if a.smoke:
        state = min(state, a.d_model)
        heads = 1 if state <= 64 else max(1, state // 32)
    return (
        ["--associative_mem_state", str(state), "--associative_mem_heads", str(heads)]
        + MEM_COMMON
        + ["--associative_mem_rule", "delta",
           "--associative_mem_chunk_size", str(a.chunk_size)]
    )


def _delta_small_mem_args(a) -> list[str]:
    return _delta_state_args(a, 64, 1)


def _sliding_args_window(a, window: int) -> list[str]:
    w = a.sliding_window if a.smoke else window
    heads = 8 if a.d_model % 8 == 0 else 4
    return ["--sliding_attn_window", str(w), "--sliding_attn_heads", str(heads)]


def _sliding_args(a) -> list[str]:
    return _sliding_args_window(a, a.sliding_window)


def build_arm_args(arm: str, a) -> list[str]:
    out_dir = os.path.join(a.out_dir, arm)
    if arm in ("transformer_512", "transformer_768"):
        d = a.d_model if a.smoke else (512 if arm.endswith("512") else 768)
        heads = max(1, d // (32 if a.smoke else 64))
        return (
            [
                "--model", "b1", "--out_dir", out_dir,
                "--d_model", str(d), "--n_layers", str(a.n_layers),
                "--n_heads", str(heads), "--ctx", str(a.ctx),
            ]
            + _common_train_args(a)
        )
    if arm in ("sliding_transformer", "sliding_transformer_768"):
        d = a.d_model if a.smoke else (512 if arm == "sliding_transformer" else 768)
        heads = max(1, d // (32 if a.smoke else 64))
        return (
            [
                "--model", "b2", "--out_dir", out_dir,
                "--d_model", str(d), "--n_layers", str(a.n_layers),
                "--n_heads", str(heads), "--ctx", str(a.ctx),
                "--window", str(a.sliding_window),
            ]
            + _common_train_args(a)
        )
    if arm in ("gla_512", "gla_768"):
        d = a.d_model if a.smoke else (512 if arm == "gla_512" else 768)
        heads = max(1, d // (32 if a.smoke else 64))
        return (
            [
                "--model", "b3", "--out_dir", out_dir,
                "--d_model", str(d), "--n_layers", str(a.n_layers),
                "--n_heads", str(heads), "--ctx", str(a.ctx),
                "--linear_attn_chunk_size", str(a.chunk_size),
            ]
            + _common_train_args(a)
        )

    looped = arm in ("looped_memv3", "looped_memv3_delta")
    args = _gt_base(a, out_dir, n_layers=max(1, a.n_layers // 2) if looped else None)
    loop_args = ["--n_loops", "2", "--loop_aux_weight", "0.1"] if looped else []
    tree_off = ["--no-tree_context"]
    if arm == "memv3_delta":
        args += _delta_small_mem_args(a)
    elif arm == "memv3_delta_s512":
        args += _delta_state_args(a, 512, 8)
    elif arm == "memv3_delta_s1024":
        args += _delta_state_args(a, 1024, 16)
    elif arm == "memv3_delta_s1024_w512":
        args += _delta_state_args(a, 1024, 16) + _sliding_args_window(a, 512)
    elif arm == "memv3_delta_s1024_w1024":
        args += _delta_state_args(a, 1024, 16) + _sliding_args_window(a, 1024)
    elif arm == "looped_memv3":
        args += _small_mem_args(a) + loop_args
    elif arm == "looped_memv3_delta":
        args += _delta_small_mem_args(a) + loop_args
    elif arm == "tree_only":
        args += ["--associative_mem_state", "0"]
    elif arm == "mem_only_small":
        args += tree_off + _small_mem_args(a)
    elif arm == "mem_only_small_delta":
        args += tree_off + _delta_small_mem_args(a)
    elif arm == "mem_only_large":
        args += tree_off + _large_mem_args(a)
    elif arm == "mem_only_large_delta":
        args += tree_off + _large_mem_args(a, delta=True)
    elif arm == "tree_mem_large":
        args += _large_mem_args(a)
    elif arm == "tree_mem_large_delta":
        args += _large_mem_args(a, delta=True)
    elif arm == "sliding_mem_large":
        args += tree_off + _sliding_args(a) + _large_mem_args(a)
    elif arm == "sliding_tree_mem_large":
        args += _sliding_args(a) + _large_mem_args(a)
    elif arm == "sliding_mem_large_delta":
        args += tree_off + _sliding_args_window(a, 512) + _large_mem_args(a, delta=True)
    elif arm == "sliding_tree_mem_large_delta":
        args += _sliding_args_window(a, 512) + _large_mem_args(a, delta=True)
    elif arm == "sliding_tree_mem_large_delta_w1024":
        args += _sliding_args_window(a, 1024) + _large_mem_args(a, delta=True)
    elif arm == "sliding_mem_small":
        args += tree_off + _sliding_args(a) + _small_mem_args(a)
    elif arm == "sliding_only":
        args += tree_off + ["--associative_mem_state", "0"] + _sliding_args_window(a, 512)
    else:
        raise SystemExit(f"unknown arm: {arm} (choices: {', '.join(ARMS)})")
    return args + _common_train_args(a)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="memv3_delta", help="arm name, ``name:seed``, or ``all``")
    ap.add_argument("--list", action="store_true", help="list arms and exit")
    ap.add_argument("--smoke", action="store_true", help="tiny local preset (build/train check)")
    ap.add_argument("--dry_run", action="store_true", help="print commands without running")
    ap.add_argument("--data_dir", default="data/smoke")
    ap.add_argument("--out_dir", default="results/arms")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                    help="mixed precision autocast with fp32 master weights (default on for cuda)")
    ap.add_argument("--amp_dtype", default="bfloat16", choices=["bfloat16", "float16"])
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--sliding_window", type=int, default=256)
    ap.add_argument("--chunk_size", type=int, default=256)
    ap.add_argument("--max_train_shards", type=int, default=0,
                    help="use only the first N train shards (0 = all; Stage 1 uses 1)")
    ap.add_argument("--target_tokens", type=int, default=0,
                    help="if >0, override max_steps from bs*grad_accum*ctx to reach this token budget")
    ap.add_argument("--compile", action="store_true",
                    help="enable torch.compile on CUDA (large speedup for tree arms)")
    ap.add_argument("--resume", default=None, help="resume from a full ckpt.pt")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(ARMS))
        raise SystemExit(0)
    if a.smoke:
        for k, v in SMOKE.items():
            if k == "max_len":
                continue
            setattr(a, k, v)
        a.device = a.device or "cpu"
        a.dtype = a.dtype or "float32"
        if a.amp is None:
            a.amp = False
    else:
        a.dtype = a.dtype or "float32"
        if a.amp is None:
            a.amp = ((a.device or "cuda") == "cuda") and a.dtype == "float32"
    return a


def main(argv=None):
    a = parse_args(argv)
    arms = ARMS if a.arm == "all" else [x.strip() for x in a.arm.split(",") if x.strip()]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(REPO, "src")
    failures = []
    for spec in arms:
        arm, _, seed_s = spec.partition(":")
        if seed_s:
            a.seed = int(seed_s)
        cmd = [sys.executable, os.path.join(REPO, "scripts", "train.py")] + build_arm_args(arm, a)
        print("$ " + shlex.join(cmd), flush=True)
        if a.dry_run:
            continue
        rc = subprocess.call(cmd, cwd=REPO, env=env)
        if rc != 0:
            failures.append((spec, rc))
            print(f"[fail] {spec}: exit {rc}", flush=True)
        else:
            print(f"[ok] {spec}", flush=True)
    if failures:
        print(f"failed arms: {failures}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
