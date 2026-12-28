#!/usr/bin/env bash
# Focused CUDA smoke test for AMP fp32-master training + sync-free delta fast path.
# Works on Kaggle (sodacan T4); DEVICE/RESULTS_DIR/DATA_DIR can be overridden.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
DEVICE="${DEVICE:-cuda}"
RESULTS_DIR="${RESULTS_DIR:-/kaggle/working/results/amp_smoke}"
mkdir -p "$RESULTS_DIR"
LOG="$RESULTS_DIR/status.txt"
: > "$LOG"
FAIL=0
run_step() {
  local name="$1"; shift
  echo
  echo "==================== $name ===================="
  echo "$ $*"
  "$@"
  local rc=$?
  echo "$name rc=$rc" | tee -a "$LOG"
  if [ "$rc" -ne 0 ]; then FAIL=$((FAIL + 1)); fi
  return 0
}

run_step "pytest (full suite)" python3 -m pytest -q
run_step "probe_delta_rule quick ($DEVICE)" \
  python3 scripts/probe_delta_rule.py --quick --device "$DEVICE" \
    --out "$RESULTS_DIR/probe_delta_quick.json"
run_step "probe_looping quick ($DEVICE)" \
  python3 scripts/probe_looping.py --quick --device "$DEVICE" \
    --out "$RESULTS_DIR/probe_looping_quick.json"

if [ -n "${DATA_DIR:-}" ]; then
  :
elif [ -f /kaggle/input/datasets/rfenwick/soda-1b-finewebedu/train.bin ]; then
  DATA_DIR=/kaggle/input/datasets/rfenwick/soda-1b-finewebedu
else
  TRAIN_BIN=$(find /kaggle/input -name train.bin 2>/dev/null | head -1)
  if [ -n "$TRAIN_BIN" ]; then DATA_DIR=$(dirname "$TRAIN_BIN"); else DATA_DIR=data/smoke; fi
fi
echo "DATA_DIR=$DATA_DIR"

for arm in memv3_delta looped_memv3_delta; do
  run_step "$DEVICE AMP smoke: $arm" \
    python3 scripts/run_arm.py --arm "$arm" \
      --device "$DEVICE" --dtype float32 --amp --amp_dtype bfloat16 \
      --data_dir "$DATA_DIR" --out_dir "$RESULTS_DIR/arms" \
      --d_model 128 --n_layers 4 --ctx 256 --batch_size 2 --grad_accum 2 \
      --max_steps 4 --eval_interval 2 --eval_iters 1 --lr 0.0006 --chunk_size 64
done

echo
echo "==================== summaries ===================="
for arm in memv3_delta looped_memv3_delta; do
  echo "--- $arm ---"
  cat "$RESULTS_DIR/arms/$arm/summary.json" 2>/dev/null || true
  echo
  cat "$RESULTS_DIR/arms/$arm/train_log.jsonl" 2>/dev/null || true
  echo
done
echo "==================== status ===================="
cat "$LOG"
echo "FAILED_STEPS=$FAIL"
exit 0
