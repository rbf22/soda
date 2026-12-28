#!/usr/bin/env bash
# Kaggle validation job for the delta-rule / looping / rollback extensions.
#
# The same script works on both sodacan kernels:
#   * CPU sibling (sodacan-cpu-eval): full tests + quick probe smokes + cost checks
#   * GPU kernel (sodacan, T4): full tests + real delta gate probe + loop probe +
#     short realistic-arm memory/runtime smokes.
#
# Env: DEVICE=auto|cpu|cuda (default auto), RESULTS_DIR=/kaggle/working/results,
#      SKIP_ARM_SMOKES=1 to skip the T4 4-step arm smokes (probes only)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
RESULTS_DIR="${RESULTS_DIR:-/kaggle/working/results}"
mkdir -p "$RESULTS_DIR"
LOG="$RESULTS_DIR/validation_status.txt"
: > "$LOG"
FAIL=0

run_step() {
  local name="$1"; shift
  echo
  echo "==================== $name ===================="
  echo "\$ $*"
  "$@"
  local rc=$?
  echo "$name rc=$rc" | tee -a "$LOG"
  if [ "$rc" -ne 0 ]; then FAIL=$((FAIL + 1)); fi
  return 0
}

DEVICE="${DEVICE:-auto}"
if [ "$DEVICE" = "auto" ]; then
  if python3 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    DEVICE=cuda
  else
    DEVICE=cpu
  fi
fi
echo "device=$DEVICE results_dir=$RESULTS_DIR"
if [ "$DEVICE" = "cuda" ]; then
  python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count()); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])" || true
fi

# --- checks that need no training data / no GPU ---
run_step "pytest (full suite)" python3 -m pytest -q
run_step "run_arm all smoke dry-run" python3 scripts/run_arm.py --arm all --smoke --dry_run
run_step "cost_report looped_memv3_delta" python3 scripts/cost_report.py --arm looped_memv3_delta --json "$RESULTS_DIR/cost_looped_memv3_delta.json"
run_step "cost_report memv3_delta" python3 scripts/cost_report.py --arm memv3_delta --json "$RESULTS_DIR/cost_memv3_delta.json"

if [ "$DEVICE" = "cpu" ]; then
  run_step "probe_delta_rule quick (cpu)" \
    python3 scripts/probe_delta_rule.py --quick --device cpu \
      --out "$RESULTS_DIR/probe_delta_rule_smoke.json"
  run_step "probe_looping quick (cpu)" \
    python3 scripts/probe_looping.py --quick --device cpu \
      --out "$RESULTS_DIR/probe_looping_smoke.json"
else
  # Real gate probe: additive vs delta on counting N=32/128/256 and MQAR 8/32.
  run_step "probe_delta_rule (cuda, 800 steps)" \
    python3 scripts/probe_delta_rule.py --device cuda \
      --d_model 64 --n_layers 2 --state 32 --heads 2 --chunk_size 16 \
      --rules additive,delta --tasks counting,mqar \
      --steps 800 --batch 64 --lr 3e-4 --eval_batches 100 \
      --out "$RESULTS_DIR/probe_delta_rule.json"
  run_step "probe_delta_rule mqar_easy/overwrite (cuda, 800 steps)" \
    python3 scripts/probe_delta_rule.py --device cuda \
      --d_model 64 --n_layers 2 --state 32 --heads 2 --chunk_size 16 \
      --rules additive,delta --tasks mqar_easy,mqar_overwrite \
      --steps 800 --batch 64 --lr 1e-3 --eval_batches 100 \
      --out "$RESULTS_DIR/probe_delta_rule_mqar.json"
  run_step "probe_looping (cuda, 300 steps)" \
    python3 scripts/probe_looping.py --device cuda \
      --steps 300 --batch 16 --seq_len 64 --eval_batches 8 \
      --out "$RESULTS_DIR/probe_looping.json"

  # Short realistic-config arm smokes (d512/n16/ctx2048/bs1xga16, 4 steps each).
  # Resolve the dataset mount (self/cross-kernel paths differ).
  DATA_DIR="${DATA_DIR:-}"
  if [ -z "$DATA_DIR" ]; then
    TRAIN_BIN=$(find /kaggle/input -name train.bin 2>/dev/null | head -1)
    if [ -n "$TRAIN_BIN" ]; then
      DATA_DIR=$(dirname "$TRAIN_BIN")
    else
      DATA_DIR="data/smoke"
    fi
  fi
  echo "DATA_DIR=$DATA_DIR"
  if [ "${SKIP_ARM_SMOKES:-0}" = "1" ]; then
    echo "SKIP_ARM_SMOKES=1: skipping T4 arm smokes"
  else
    for arm in memv3_delta looped_memv3_delta mem_only_large_delta; do
      run_step "arm smoke: $arm" \
        python3 scripts/run_arm.py --arm "$arm" --data_dir "$DATA_DIR" \
          --device cuda --dtype float32 --max_steps 4 --eval_interval 2 --eval_iters 1 \
          --out_dir "$RESULTS_DIR/arm_smoke"
    done
  fi
fi

echo
echo "==================== collected outputs ===================="
ls -la "$RESULTS_DIR"
for f in "$RESULTS_DIR"/*.json; do
  [ -f "$f" ] || continue
  echo "--- $f ---"
  cat "$f"
  echo
done
echo "==================== status ===================="
cat "$LOG"
echo "VALIDATION_FAILED_STEPS=$FAIL"
exit 0
