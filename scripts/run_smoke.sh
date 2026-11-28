#!/bin/bash
# SODA smoke LM: GT tree-mixer vs B1 (Transformer++) vs B2 (sliding window).
# Same data, tokenizer, ctx, optimizer, and (approximately) matched size.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

COMMON="--ctx 256 --batch_size 16 --max_steps 1200 --eval_interval 100 --eval_iters 20 --samples 2"

echo "=== GT (tree-mixer) ==="
python3 scripts/train.py --model gt --out_dir results/smoke_gt $COMMON

echo "=== B1 (Transformer++) ==="
python3 scripts/train.py --model b1 --out_dir results/smoke_b1 $COMMON --n_heads 6

echo "=== B2 (sliding window 128) ==="
python3 scripts/train.py --model b2 --out_dir results/smoke_b2 $COMMON --n_heads 6 --window 128

echo "=== smoke run complete ==="
