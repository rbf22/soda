#!/bin/bash
# Items 2-3: LM perplexity per merge (A / sum / tanh) + stability at depth.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

COMMON="--model gt --d_model 96 --n_layers 2 --ctx 256 --batch_size 16 --max_steps 600 --eval_interval 100 --eval_iters 20 --samples 0"

echo "=== A (convex) ==="
python3 scripts/train.py --gate_form A   --out_dir results/smoke_merge_A   $COMMON
echo "=== sum ==="
python3 scripts/train.py --gate_form sum --out_dir results/smoke_merge_sum $COMMON
echo "=== tanh (LimeTree residual) ==="
python3 scripts/train.py --gate_form tanh --out_dir results/smoke_merge_tanh $COMMON

echo "=== stability: sum at depth (n_layers=6, ctx=512) ==="
python3 scripts/train.py --gate_form sum --d_model 96 --n_layers 6 --ctx 512 --batch_size 8 --max_steps 300 --eval_interval 100 --eval_iters 10 --samples 0 --out_dir results/smoke_merge_sum_deep

echo "=== merge smoke complete ==="
