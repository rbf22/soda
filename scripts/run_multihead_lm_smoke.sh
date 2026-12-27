#!/usr/bin/env bash
# v32: d512/ctx256 300-step LM smoke of multi-head assoc memory
# (state=64: single-wide 1x64 vs 4x16, identical params/seed) on the 2 GPUs,
# plus preserve v30 memv3_br checkpoints from the mounted previous version.
set -u -o pipefail

DATA_DIR=$(python3 - <<'PY'
import os
cands = []
for root, dirs, files in os.walk("/kaggle/input"):
    if "train.bin" in files and "val.bin" in files:
        cands.append(root)
print(sorted(cands, key=len)[0] if cands else "/kaggle/input/soda-1b-finewebedu")
PY
)
echo "DATA_DIR=$DATA_DIR"

COMMON=(
  --model gt
  --data_dir "$DATA_DIR" --device cuda --dtype float32
  --ctx 256 --batch_size 8 --grad_accum 1
  --max_steps 300 --eval_interval 100 --eval_iters 20
  --lr 6e-4 --wd 0.1 --warmup_frac 0.01 --min_lr_frac 0.1 --clip 1.0
  --gate_form pna --associative_mem_state 64 --associative_mem_mode global
  --associative_mem_qk_norm --associative_mem_value_norm
  --associative_mem_count --associative_mem_count_mode unit
  --associative_mem_count_readout saturating
  --d_model 512 --n_layers 16 --seed 0 --samples 0
)

mkdir -p /kaggle/working/results/multihead_lm_smoke/d512_ctx256_300

(CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/train.py \
  --out_dir /kaggle/working/results/multihead_lm_smoke/d512_ctx256_300/single_64 \
  --associative_mem_heads 1 "${COMMON[@]}" 2>&1 | sed -u 's/^/[h1] /') &
P0=$!
(CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python3 scripts/train.py \
  --out_dir /kaggle/working/results/multihead_lm_smoke/d512_ctx256_300/h4_4x16 \
  --associative_mem_heads 4 "${COMMON[@]}" 2>&1 | sed -u 's/^/[h4] /') &
P1=$!
wait $P0; RC0=$?
wait $P1; RC1=$?
echo "SMOKE_RC h1=$RC0 h4=$RC1"

python3 - <<'PY'
import json
for arm in ("single_64", "h4_4x16"):
    p = f"/kaggle/working/results/multihead_lm_smoke/d512_ctx256_300/{arm}/summary.json"
    try:
        d = json.load(open(p))
        print(f"SUMMARY {arm}: best_val={d['best_val_loss']:.4f} wall_s={d['wall_s']:.1f} params={d['params']}")
    except Exception as e:
        print(f"SUMMARY {arm}: MISSING {e}")
PY

# Preserve previous version's memv3_br checkpoints in this version's output.
python3 - <<'PY'
import os, shutil
srcs = []
for root, dirs, _files in os.walk("/kaggle/input"):
    if os.path.basename(root) == "memv3_br" and {"mem", "transformer"} <= set(dirs):
        srcs.append(root)
print("memv3_br src candidates:", srcs, flush=True)
for src in srcs:
    for arm in ("mem", "transformer"):
        dst = os.path.join("/kaggle/working/results/memv3_br", arm)
        os.makedirs(dst, exist_ok=True)
        for fn in ("ckpt.pt", "best.pt", "train_log.jsonl", "summary.json"):
            s = os.path.join(src, arm, fn)
            d = os.path.join(dst, fn)
            if os.path.exists(s) and not os.path.exists(d):
                shutil.copy2(s, d)
                print("copied", d, flush=True)
PY
echo "PRESERVE_DONE"
