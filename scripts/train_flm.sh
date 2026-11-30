#!/bin/bash
# Fenwick Language Model (FLM) — one-command smoke pretraining.
#   sum_rmsnorm causal Fenwick tree + mem(A=I, s=16, mode=fenwick) + causal next-token CE
#   CUDA if available; float32 (NaN-safe on Kaggle T4/P100); mem extras OFF by default.
#
# Kaggle single command:
#   cd /kaggle/working/soda && git pull && bash scripts/train_flm.sh
#
# override via env: DATA_DIR OUT_DIR DEVICE DTYPE MAX_TOKENS VAL_TOKENS GATE_FORM ...
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

# --- knobs (env-overridable) ---
DATA_DIR=${DATA_DIR:-/kaggle/working/data/smoke}
SEED=${SEED:-0}
OUT_DIR=${OUT_DIR:-/kaggle/working/results/smoke_flm_seed${SEED}}
DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-float32}
MAX_TOKENS=${MAX_TOKENS:-1000000}
VAL_TOKENS=${VAL_TOKENS:-100000}
GATE_FORM=${GATE_FORM:-sum_rmsnorm}
MEM_STATE=${MEM_STATE:-16}
MEM_MODE=${MEM_MODE:-fenwick}            # "fenwick" DEFAULT ; "global" speed
CTX=${CTX:-256}
BATCH_SIZE=${BATCH_SIZE:-16}
MAX_STEPS=${MAX_STEPS:-1200}
D_MODEL=${D_MODEL:-96}
N_LAYERS=${N_LAYERS:-2}
LR=${LR:-3e-4}
LOCAL64=${LOCAL64:-0}                     # 64 to enable local attention hybrid

# fall back to CPU/MPS if CUDA isn't there
if [ "$DEVICE" = "cuda" ] && ! python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  DEVICE=cpu
fi

# --- deps (Kaggle has torch; add data/tokenizer extras) ---
python3 -m pip install -q "numpy>=1.24" "transformers" "tokenizers" >/dev/null 2>&1 || true

# --- data: prepare FineWeb-Edu slice if train.bin/val.bin missing ---
mkdir -p "$DATA_DIR"
if [ ! -f "$DATA_DIR/train.bin" ] || [ ! -f "$DATA_DIR/val.bin" ]; then
  python3 scripts/prepare_data.py --out_dir "$DATA_DIR" --max_tokens "$MAX_TOKENS" --val_tokens "$VAL_TOKENS"
fi

# --- single FLM training command ---
python3 scripts/train.py \
  --model gt \
  --out_dir "$OUT_DIR" \
  --data_dir "$DATA_DIR" \
  --device "$DEVICE" --dtype "$DTYPE" \
  --gate_form "$GATE_FORM" \
  --ctx "$CTX" --batch_size "$BATCH_SIZE" --max_steps "$MAX_STEPS" \
  --eval_interval 100 --eval_iters 20 --samples 2 \
  --d_model "$D_MODEL" --n_layers "$N_LAYERS" \
  --associative_mem_state "$MEM_STATE" --associative_mem_mode "$MEM_MODE" \
  --local_attn_block "$LOCAL64" \
  --lr "$LR" --wd 0.1 --warmup_frac 0.01 --min_lr_frac 0.1 --clip 1.0 \
  --seed "$SEED"
  # FLM extras OFF by default. To test (unproven), append:
  #   --associative_mem_normalize | --associative_mem_hybrid | --associative_mem_key_feature relu|softplus
  #   --associative_mem_count --associative_mem_count_mode unit|learned_softplus
  #   --associative_mem_count_readout identity|log1p|saturating --associative_mem_count_init_bias -4.0
  #   --associative_mem_state 0 (tree only) | MEM_MODE=global (speed) | DTYPE=bfloat16 (CUDA-Ampere only)
