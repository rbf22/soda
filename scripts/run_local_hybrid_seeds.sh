#!/bin/bash
# Multi-seed confirmation for tree + local64 (seed 0 already in smoke_gt_*local64).
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

COMMON="--model gt --d_model 96 --n_layers 2 --ctx 256 --batch_size 16 --max_steps 600 --eval_interval 100 --eval_iters 20 --samples 0 --local_attn_block 64 --local_attn_heads 4"

for seed in 1 2; do
  python3 scripts/train.py --gate_form A   --seed $seed --out_dir results/seeds/gt_local64_s${seed} $COMMON
  python3 scripts/train.py --gate_form sum --seed $seed --out_dir results/seeds/gt_sum_local64_s${seed} $COMMON
done

python3 - <<'PY'
import json, glob, statistics
specs = [
    ("tree_only", ["results/seeds/gt_s[0-9]/summary.json"]),
    ("convex_local64", ["results/smoke_gt_local64/summary.json", "results/seeds/gt_local64_s*/summary.json"]),
    ("sum_local64", ["results/smoke_gt_sum_local64/summary.json", "results/seeds/gt_sum_local64_s*/summary.json"]),
]
for name, patterns in specs:
    paths = sorted({p for pat in patterns for p in glob.glob(pat)})
    vals = [json.load(open(p))["best_val_loss"] for p in paths]
    print(name, "mean", statistics.mean(vals), "std", statistics.stdev(vals), "n", len(vals), vals)
PY
