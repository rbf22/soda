#!/usr/bin/env python3
"""Launch the long-context architecture comparison arms (Stage 1 decomposition).

Each arm is a named configuration of the GT causal model (or a transformer control)
built on top of ``scripts/train.py``. All GT arms share the tree token pathway
(leaf/gate MLPs with 2x widths, ``pna`` gates, d512/n16/ctx2048 by default) and
differ only in the context pathway switches:

  memv3_delta             tree + small memory (state 64, 1 head) RWKV-7 delta-rule (chunked)
  looped_memv3            half the unique layers looped twice (weight-tied) + per-LI heads
  looped_memv3_delta      looped_memv3 with delta-rule memory
  tree_only               tree, no associative memory
  mem_only_small          no tree + small memory
  mem_only_large          no tree + large memory (state=d_model, 8 heads, decay, chunked)
  mem_only_large_delta    no tree + large delta-rule memory (chunked)
  tree_mem_large          tree + large memory
  sliding_mem_large       no tree + sliding window + large memory
  sliding_tree_mem_large  tree + sliding window + large memory
  sliding_mem_small       no tree + sliding window + small memory
  sliding_transformer     sliding-window transformer control (baseline b2)
  gla_512                 gated linear attention control at d512 (baseline b3, 8 heads)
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
    max_steps=20000, eval_interval=100, ckpt_interval=0, eval_iters=20, lr=6e-4, wd=0.1,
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
    "looped_memv3",
    "looped_memv3_delta",
    "tree_only",
    "mem_only_small",
    "mem_only_large",
    "mem_only_large_delta",
    "tree_mem_large",
    "sliding_mem_large",
    "sliding_tree_mem_large",
    "sliding_mem_small",
    "sliding_transformer",
    "gla_512",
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
    ] + (["--amp"] if getattr(a, "amp", False) else []) \
      + (["--device", a.device] if a.device else [])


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


def _delta_small_mem_args(a) -> list[str]:
    return (
        ["--associative_mem_state", str(min(64, a.d_model) if a.smoke else 64),
         "--associative_mem_heads", "1"]
        + MEM_COMMON
        + ["--associative_mem_rule", "delta", "--associative_mem_chunk_size", str(a.chunk_size)]
    )


def _sliding_args(a) -> list[str]:
    add = ["--sliding_attn_window", str(a.sliding_window), "--sliding_attn_heads", "8"]
    return add if a.d_model % 8 == 0 else ["--sliding_attn_window", str(a.sliding_window),
                                          "--sliding_attn_heads", "4"]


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
    if arm == "sliding_transformer":
        d = a.d_model if a.smoke else 512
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
    if arm == "gla_512":
        d = a.d_model if a.smoke else 512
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
    elif arm == "looped_memv3":
        args += _small_mem_args(a) + loop_args
    elif arm == "looped_memv3_delta":
        args += _delta_small_mem_args(a) + loop_args
    elif arm == "tree_only":
        args += ["--associative_mem_state", "0"]
    elif arm == "mem_only_small":
        args += tree_off + _small_mem_args(a)
    elif arm == "mem_only_large":
        args += tree_off + _large_mem_args(a)
    elif arm == "mem_only_large_delta":
        args += tree_off + _large_mem_args(a, delta=True)
    elif arm == "tree_mem_large":
        args += _large_mem_args(a)
    elif arm == "sliding_mem_large":
        args += tree_off + _sliding_args(a) + _large_mem_args(a)
    elif arm == "sliding_tree_mem_large":
        args += _sliding_args(a) + _large_mem_args(a)
    elif arm == "sliding_mem_small":
        args += tree_off + _sliding_args(a) + _small_mem_args(a)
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
