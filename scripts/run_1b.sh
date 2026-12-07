#!/bin/bash
# SODA 1B training run — launch script for a CUDA GPU (NOT runnable on MPS).
# Config: docs/fenwick_language_model.md / configs/tierC/soda-1b.yaml (~983M params).
#
# Data requirement: ~20B tokens (20 tok/param). The 7.8M-token smoke shard is
# NOT sufficient -- scale scripts/prepare_data.py --max_tokens ~20e9 (or use a
# pre-tokenized FineWeb-Edu / SlimPajama shard) before launching.
#
# Rough compute (bf16, ~40-50% MFU): 1.2e20 FLOPs -> ~3-11 days on H100/A100 for
# an equivalent-size Transformer; the tree's ~78d^2 vs 32d^2 per-token overhead
# makes it ~2x that at ctx 2048. See docs/fenwick_language_model.md "Compute estimate".
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

python3 scripts/train.py \
  --model gt \
  --out_dir results/1b \
  --data_dir data/1b \
  --d_model 1024 \
  --n_layers 24 \
  --ctx 2048 \
  --gate_form sum \
  --leaf_mlp_hidden 2048 \
  --gate_mlp_hidden 2048 \
  --batch_size 64 \
  --max_steps 600000 \
  --lr 6e-4 \
  --wd 0.1 \
  --warmup_frac 0.01 \
  --min_lr_frac 0.1 \
  --clip 1.0 \
  --dtype bfloat16 \
  --eval_interval 500 \
  --eval_iters 20 \
  --samples 1 \
  --seed 0
