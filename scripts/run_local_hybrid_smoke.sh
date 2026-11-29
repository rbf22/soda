#!/bin/bash
# Reviewer idea #4: tree + exact block-local attention smoke comparison.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

COMMON="--model gt --d_model 96 --n_layers 2 --ctx 256 --batch_size 16 --max_steps 600 --eval_interval 100 --eval_iters 20 --samples 0 --seed 0"

python3 scripts/train.py --gate_form A   --local_attn_block 64 --local_attn_heads 4 --out_dir results/smoke_gt_local64 $COMMON
python3 scripts/train.py --gate_form sum --local_attn_block 64 --local_attn_heads 4 --out_dir results/smoke_gt_sum_local64 $COMMON
