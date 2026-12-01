#!/bin/bash
# MQAR experiments on 2 GPUs — run in order, pairs of arms.
#
# Usage (Kaggle single cell):
#   cd /kaggle/working && (git clone https://github.com/rbf22/soda.git soda || (cd soda && git pull origin main)) && cd soda && bash scripts/run_mqar_experiments_multi.sh
#
# Override via env: EXP (1,2,3), STEPS, SEEDS, D_MODEL, N_LAYERS, D_STATE, NB, ...
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

# --- knobs (env-overridable) ---
EXP=${EXP:-1}
STEPS=${STEPS:-2000}
SEEDS=${SEEDS:-"0,1,2"}
NB=${NB:-20}
D_MODEL=${D_MODEL:-128}
N_LAYERS=${N_LAYERS:-4}
D_STATE=${D_STATE:-16}
KEY_FEATURE=${KEY_FEATURE:-raw}

mkdir -p results

echo "== MQAR exp $EXP on 2 GPUs: STEPS=$STEPS SEEDS=$SEEDS d=$D_MODEL n=$N_LAYERS ds=$D_STATE =="

# Define arms per experiment (arm_name:key_feature:d_state_override)
if [ "$EXP" = "1" ]; then
    ARMS="mem:raw:16 mem_norm:raw:16 mem_norm_pos:relu:16 transformer:raw:0"
elif [ "$EXP" = "2" ]; then
    ARMS="mem:raw:8 mem:raw:16 mem:raw:32 mem:raw:64"
elif [ "$EXP" = "3" ]; then
    ARMS="mem_norm:raw:16 mem_norm:relu:16 mem_norm:softplus:16 mem:raw:16"
else
    echo "Unknown EXP=$EXP (1,2,3)"; exit 1
fi

read -ra ARM_ARRAY <<< "$ARMS"

i=0
while [ $i -lt ${#ARM_ARRAY[@]} ]; do
    arm0="${ARM_ARRAY[$i]}"
    arm1="${ARM_ARRAY[$((i+1))]:-}"

    # Parse arm0
    a0_name="${arm0%%:*}"; rest0="${arm0#*:}"; a0_kf="${rest0%%:*}"; a0_ds="${rest0##*:}"
    # Normalize arm name for script
    a0_script="$a0_name"
    [ "$a0_name" = "mem_norm_pos" ] && a0_script="mem_norm"

    # Parse arm1
    if [ -n "$arm1" ]; then
        a1_name="${arm1%%:*}"; rest1="${arm1#*:}"; a1_kf="${rest1%%:*}"; a1_ds="${rest1##*:}"
        a1_script="$a1_name"
        [ "$a1_name" = "mem_norm_pos" ] && a1_script="mem_norm"
    fi

    echo "== pair: $arm0 (GPU0) + ${arm1:-none} (GPU1) =="

    # GPU 0
    CUDA_VISIBLE_DEVICES=0 STEPS=$STEPS SEEDS="$SEEDS" NB=$NB D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS \
      python3 scripts/probe_mqar_experiments.py --exp $EXP --arm "$a0_script" \
        --d_state "$a0_ds" --key_feature "$a0_kf" \
        --out "results/mqar_exp${EXP}_${arm0}_gpu0.json" \
        > "results/mqar_exp${EXP}_${arm0}_gpu0.log" 2>&1 &
    GPU0_PID=$!

    # GPU 1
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

# Merge all result files
echo "== merging =="
python3 - <<'PYEOF'
import json, glob, os

files = sorted(glob.glob(f"results/mqar_exp{os.environ.get('EXP','1')}_*.json"))
rows = []
for f in files:
    try:
        data = json.load(open(f))
        if isinstance(data, dict):
            rows.append(data)
    except Exception:
        pass

# Group by (arm, key_feature, d_state) and average
from collections import defaultdict
groups = defaultdict(list)
for r in rows:
    key = (r.get("arm"), r.get("key_feature"), r.get("d_state"))
    groups[key].append(r)

merged = []
for key, rs in groups.items():
    out = {"arm": key[0], "key_feature": key[1], "d_state": key[2]}
    for k in ("acc_L10", "acc_L18", "chance"):
        vals = [r.get("avg", {}).get(k) for r in rs if r.get("avg", {}).get(k) is not None]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    out["n_runs"] = len(rs)
    merged.append(out)

os.makedirs("results", exist_ok=True)
with open("results/mqar_exp_merged.json", "w") as f:
    json.dump(merged, f, indent=2)
print("merged -> results/mqar_exp_merged.json")
for r in merged:
    print(f"  {r['arm']:18s} kf={r['key_feature']:8s} ds={r['d_state']:3d}  L10={r['acc_L10']} L18={r['acc_L18']}")
PYEOF

echo "done"