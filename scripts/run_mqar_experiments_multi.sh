#!/bin/bash
# MQAR experiments on 2 GPUs — run in order, pairs of arms.
# Auto-clones/pulls, runs each experiment, writes results incrementally,
# commits and pushes after EVERY experiment so results survive session timeout.
#
# Kaggle single cell:
#   cd /kaggle/working && (git clone https://github.com/rbf22/soda.git soda || (cd soda && git pull origin main)) && cd soda && bash scripts/run_mqar_experiments_multi.sh
#
# Override via env: STEPS, SEEDS, D_MODEL, N_LAYERS, D_STATE, NB, ...
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

# --- knobs (env-overridable) ---
STEPS=${STEPS:-2000}
SEEDS=${SEEDS:-"0,1,2"}
NB=${NB:-20}
D_MODEL=${D_MODEL:-128}
N_LAYERS=${N_LAYERS:-4}
D_STATE=${D_STATE:-16}
KEY_FEATURE=${KEY_FEATURE:-raw}

# --- git identity ---
git config user.name "${GIT_USER_NAME:-soda agent}" 2>/dev/null || true
git config user.email "${GIT_USER_EMAIL:-soda agent <agent@soda.local>}" 2>/dev/null || true

# --- clone or pull (if not in repo) ---
if [ ! -d .git ]; then
  echo "== no git repo here; cloning https://github.com/rbf22/soda.git =="
  cd /kaggle/working 2>/dev/null || cd /
  git clone https://github.com/rbf22/soda.git soda 2>/dev/null || true
  cd soda 2>/dev/null || cd "$(dirname "$0")/.."
fi
git pull origin main 2>/dev/null || git pull 2>/dev/null || echo "pull failed (may be offline); continuing"

mkdir -p results

# --- helper: commit+push results after each experiment ---
push_results() {
  local msg="$1"
  git add results/ 2>/dev/null || true
  if git diff --cached --quiet 2>/dev/null; then
    echo "  (no new results to commit)"
  else
    git commit -m "$msg" 2>/dev/null || true
    git push origin main 2>/dev/null && echo "  pushed to origin" || echo "  push failed (offline?); results saved locally"
  fi
}

echo "== MQAR experiments: STEPS=$STEPS SEEDS=$SEEDS d=$D_MODEL n=$N_LAYERS ds=$D_STATE =="

# --- Experiment 1: MQAR curriculum ---
echo ""
echo "=== Experiment 1: MQAR curriculum (mem, mem_norm, mem_norm_pos, transformer) ==="
EXP=1
ARMS="mem mem_norm mem_norm_pos transformer"
read -ra ARM_ARRAY <<< "$ARMS"

i=0
while [ $i -lt ${#ARM_ARRAY[@]} ]; do
    arm0="${ARM_ARRAY[$i]}"
    arm1="${ARM_ARRAY[$((i+1))]:-}"

    a0_name="${arm0%%:*}"; rest0="${arm0#*:}"; a0_kf="${rest0%%:*}"; a0_ds="${rest0##*:}"
    a0_script="$a0_name"; [ "$a0_name" = "mem_norm_pos" ] && a0_script="mem_norm"; [ "$a0_kf" = "pos" ] && a0_kf="relu"

    if [ -n "$arm1" ]; then
        a1_name="${arm1%%:*}"; rest1="${arm1#*:}"; a1_kf="${rest1%%:*}"; a1_ds="${rest1##*:}"
        a1_script="$a1_name"; [ "$a1_name" = "mem_norm_pos" ] && a1_script="mem_norm"; [ "$a1_kf" = "pos" ] && a1_kf="relu"
    fi

    echo "-- pair: $arm0 (GPU0) + ${arm1:-none} (GPU1) --"
    CUDA_VISIBLE_DEVICES=0 STEPS=$STEPS SEEDS="$SEEDS" NB=$NB D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS \
      python3 scripts/probe_mqar_experiments.py --exp $EXP --arm "$a0_script" \
        --d_state "$a0_ds" --key_feature "$a0_kf" \
        --out "results/mqar_exp${EXP}_${arm0}_gpu0.json" \
        > "results/mqar_exp${EXP}_${arm0}_gpu0.log" 2>&1 &
    GPU0_PID=$!

    if [ -n "$arm1" ]; then
        CUDA_VISIBLE_DEVICES=1 STEPS=$STEPS SEEDS="$SEEDS" NB=$NB D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS \
          python3 scripts/probe_mqar_experiments.py --exp $EXP --arm "$a1_script" \
            --d_state "$a1_ds" --key_feature "$a1_kf" \
            --out "results/mqar_exp${EXP}_${arm1}_gpu1.json" \
            > "results/mqar_exp${EXP}_${arm1}_gpu1.log" 2>&1 &
        GPU1_PID=$!
    else
        GPU1_PID=""
    fi

    wait $GPU0_PID
    if [ -n "$GPU1_PID" ]; then wait $GPU1_PID; fi
    echo "  pair done"

    i=$((i + 2))
done

# Merge exp 1
python3 - <<'PYEOF'
import json, glob, os
from collections import defaultdict
files = sorted(glob.glob("results/mqar_exp1_*.json"))
rows = []
for f in files:
    try:
        data = json.load(open(f))
        if isinstance(data, dict): rows.append(data)
    except Exception: pass
groups = defaultdict(list)
for r in rows:
    groups[(r.get("arm"), r.get("key_feature"), r.get("d_state"))].append(r)
merged = []
for key, rs in groups.items():
    out = {"arm": key[0], "key_feature": key[1], "d_state": key[2]}
    for k in ("acc_L10", "acc_L18", "chance"):
        vals = [r.get("avg", {}).get(k) for r in rs if r.get("avg", {}).get(k) is not None]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    out["n_runs"] = len(rs)
    merged.append(out)
os.makedirs("results", exist_ok=True)
with open("results/mqar_exp1_merged.json", "w") as f:
    json.dump(merged, f, indent=2)
print("exp1 merged -> results/mqar_exp1_merged.json")
for r in merged:
    print(f"  {r['arm']:18s} kf={r['key_feature']:8s} ds={r['d_state']:3d}  L10={r['acc_L10']} L18={r['acc_L18']}")
PYEOF

echo "=== Experiment 1 complete ==="
push_results "MQAR exp1 Kaggle results: curriculum L=10->L=16"

# --- Experiment 2: d_state sweep ---
echo ""
echo "=== Experiment 2: d_state sweep (mem at ds=8/16/32/64) ==="
EXP=2
ARMS="mem_8 mem_16 mem_32 mem_64"
read -ra ARM_ARRAY <<< "$ARMS"

i=0
while [ $i -lt ${#ARM_ARRAY[@]} ]; do
    arm0="${ARM_ARRAY[$i]}"
    arm1="${ARM_ARRAY[$((i+1))]:-}"

    a0_ds="${arm0##*_}"; a1_ds="${arm1##*_}"
    a0_ds="${a0_ds//[^0-9]/}"; a1_ds="${a1_ds//[^0-9]/}"
    [ -z "$a1_ds" ] && a1_ds="$a0_ds"

    echo "-- pair: $arm0 (GPU0) + ${arm1:-none} (GPU1) --"
    CUDA_VISIBLE_DEVICES=0 STEPS=$STEPS SEEDS="$SEEDS" NB=$NB D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS \
      python3 scripts/probe_mqar_experiments.py --exp $EXP --arm mem \
        --d_state "$a0_ds" --key_feature raw \
        --out "results/mqar_exp${EXP}_${arm0}_gpu0.json" \
        > "results/mqar_exp${EXP}_${arm0}_gpu0.log" 2>&1 &
    GPU0_PID=$!

    if [ -n "$arm1" ]; then
        CUDA_VISIBLE_DEVICES=1 STEPS=$STEPS SEEDS="$SEEDS" NB=$NB D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS \
          python3 scripts/probe_mqar_experiments.py --exp $EXP --arm mem \
            --d_state "$a1_ds" --key_feature raw \
            --out "results/mqar_exp${EXP}_${arm1}_gpu1.json" \
            > "results/mqar_exp${EXP}_${arm1}_gpu1.log" 2>&1 &
        GPU1_PID=$!
    else
        GPU1_PID=""
    fi

    wait $GPU0_PID
    if [ -n "$GPU1_PID" ]; then wait $GPU1_PID; fi
    echo "  pair done"

    i=$((i + 2))
done

python3 - <<'PYEOF'
import json, glob, os
from collections import defaultdict
files = sorted(glob.glob("results/mqar_exp2_*.json"))
rows = []
for f in files:
    try:
        data = json.load(open(f))
        if isinstance(data, dict): rows.append(data)
    except Exception: pass
groups = defaultdict(list)
for r in rows:
    groups[(r.get("arm"), r.get("d_state"))].append(r)
merged = []
for key, rs in groups.items():
    out = {"arm": key[0], "d_state": key[1]}
    for k in ("acc_L10", "acc_L18", "chance"):
        vals = [r.get("avg", {}).get(k) for r in rs if r.get("avg", {}).get(k) is not None]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    out["n_runs"] = len(rs)
    merged.append(out)
os.makedirs("results", exist_ok=True)
with open("results/mqar_exp2_merged.json", "w") as f:
    json.dump(merged, f, indent=2)
print("exp2 merged -> results/mqar_exp2_merged.json")
for r in merged:
    print(f"  ds={r['d_state']:3d}  L10={r['acc_L10']} L18={r['acc_L18']}")
PYEOF

echo "=== Experiment 2 complete ==="
push_results "MQAR exp2 Kaggle results: d_state sweep"

# --- Experiment 3: nonneg key feature ---
echo ""
echo "=== Experiment 3: nonneg key feature (mem_norm raw/relu/softplus) ==="
EXP=3
ARMS="mem_norm_raw mem_norm_relu mem_norm_softplus mem_raw"
read -ra ARM_ARRAY <<< "$ARMS"

i=0
while [ $i -lt ${#ARM_ARRAY[@]} ]; do
    arm0="${ARM_ARRAY[$i]}"
    arm1="${ARM_ARRAY[$((i+1))]:-}"

    a0_kf="${arm0##*_}"; [ "$a0_kf" = "raw" ] || [ "$a0_kf" = "relu" ] || [ "$a0_kf" = "softplus" ] || a0_kf="raw"
    [ "$arm0" = "mem_raw" ] && a0_kf="raw"
    a0_script="mem_norm"; [ "$arm0" = "mem_raw" ] && a0_script="mem"

    if [ -n "$arm1" ]; then
        a1_kf="${arm1##*_}"; [ "$a1_kf" = "raw" ] || [ "$a1_kf" = "relu" ] || [ "$a1_kf" = "softplus" ] || a1_kf="raw"
        [ "$arm1" = "mem_raw" ] && a1_kf="raw"
        a1_script="mem_norm"; [ "$arm1" = "mem_raw" ] && a1_script="mem"
    fi

    echo "-- pair: $arm0 (GPU0) + ${arm1:-none} (GPU1) --"
    CUDA_VISIBLE_DEVICES=0 STEPS=$STEPS SEEDS="$SEEDS" NB=$NB D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS \
      python3 scripts/probe_mqar_experiments.py --exp $EXP --arm "$a0_script" \
        --d_state "$D_STATE" --key_feature "$a0_kf" \
        --out "results/mqar_exp${EXP}_${arm0}_gpu0.json" \
        > "results/mqar_exp${EXP}_${arm0}_gpu0.log" 2>&1 &
    GPU0_PID=$!

    if [ -n "$arm1" ]; then
        CUDA_VISIBLE_DEVICES=1 STEPS=$STEPS SEEDS="$SEEDS" NB=$NB D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS \
          python3 scripts/probe_mqar_experiments.py --exp $EXP --arm "$a1_script" \
            --d_state "$D_STATE" --key_feature "$a1_kf" \
            --out "results/mqar_exp${EXP}_${arm1}_gpu1.json" \
            > "results/mqar_exp${EXP}_${arm1}_gpu1.log" 2>&1 &
        GPU1_PID=$!
    else
        GPU1_PID=""
    fi

    wait $GPU0_PID
    if [ -n "$GPU1_PID" ]; then wait $GPU1_PID; fi
    echo "  pair done"

    i=$((i + 2))
done

python3 - <<'PYEOF'
import json, glob, os
from collections import defaultdict
files = sorted(glob.glob("results/mqar_exp3_*.json"))
rows = []
for f in files:
    try:
        data = json.load(open(f))
        if isinstance(data, dict): rows.append(data)
    except Exception: pass
groups = defaultdict(list)
for r in rows:
    groups[(r.get("arm"), r.get("key_feature"))].append(r)
merged = []
for key, rs in groups.items():
    out = {"arm": key[0], "key_feature": key[1]}
    for k in ("acc_L10", "acc_L18", "chance"):
        vals = [r.get("avg", {}).get(k) for r in rs if r.get("avg", {}).get(k) is not None]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    out["n_runs"] = len(rs)
    merged.append(out)
os.makedirs("results", exist_ok=True)
with open("results/mqar_exp3_merged.json", "w") as f:
    json.dump(merged, f, indent=2)
print("exp3 merged -> results/mqar_exp3_merged.json")
for r in merged:
    print(f"  {r['arm']:18s} kf={r['key_feature']:8s}  L10={r['acc_L10']} L18={r['acc_L18']}")
PYEOF

echo "=== Experiment 3 complete ==="
push_results "MQAR exp3 Kaggle results: nonneg key feature"

echo ""
echo "=== ALL MQAR EXPERIMENTS COMPLETE ==="
push_results "MQAR all experiments Kaggle results"
echo "done"