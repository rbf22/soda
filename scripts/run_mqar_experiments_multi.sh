#!/bin/bash
# MQAR experiments on 2 GPUs — run in order, pairs of arms.
# Auto-clones/pulls, runs each experiment, writes results incrementally,
# commits and pushes after EVERY experiment so results survive session timeout.
#
# Kaggle single cell:
#   cd /kaggle/working && (git clone https://github.com/rbf22/soda.git soda || (cd soda && git pull origin main)) && cd soda && bash scripts/run_mqar_experiments_multi.sh
#
# Override via env: EXP (1,2,3), STEPS, SEEDS, D_MODEL, N_LAYERS, D_STATE, NB, ...
set -e
cd "$(dirname "$0")/.." || cd /kaggle/working/soda 2>/dev/null || true
export PYTHONPATH=src

# --- auto clone/pull (handle local changes) ---
if [ ! -d .git ]; then
  cd /kaggle/working 2>/dev/null || cd /app 2>/dev/null || cd /
  git clone https://github.com/rbf22/soda.git soda 2>/dev/null || true
  cd soda 2>/dev/null || cd "$(dirname "$0")/.." || true
  export PYTHONPATH=src
fi
# Stash ALL local changes (tracked + untracked) so pull succeeds
git stash -u 2>/dev/null || true
git pull origin main 2>/dev/null || git pull 2>/dev/null || echo "pull failed (may be offline); continuing"
git stash pop 2>/dev/null || true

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

# Clean up stale result files from previous runs (prevents merge pollution)
rm -f results/mqar_exp${EXP}_*.json results/mqar_exp${EXP}_*.log results/mqar_exp${EXP}_merged.json 2>/dev/null || true

echo "== MQAR exp $EXP on 2 GPUs: STEPS=$STEPS SEEDS=$SEEDS d=$D_MODEL n=$N_LAYERS ds=$D_STATE =="

# Define arms per experiment as simple names (no colons)
if [ "$EXP" = "1" ]; then
    ARMS="mem mem_norm mem_norm_pos transformer"
elif [ "$EXP" = "2" ]; then
    ARMS="mem8 mem16 mem32 mem64"
elif [ "$EXP" = "3" ]; then
    ARMS="mem_norm_raw mem_norm_relu mem_norm_softplus mem"
else
    echo "Unknown EXP=$EXP (1,2,3)"; exit 1
fi

read -ra ARM_ARRAY <<< "$ARMS"

# Function to set a0_script, a0_kf, a0_ds from arm name
set_arm_params() {
    # args: arm_name var_prefix
    local arm="$1"
    local prefix="$2"
    case "$arm" in
        mem) eval "${prefix}_script=mem; ${prefix}_kf=raw; ${prefix}_ds=$D_STATE" ;;
        mem_norm) eval "${prefix}_script=mem_norm; ${prefix}_kf=raw; ${prefix}_ds=$D_STATE" ;;
        mem_norm_pos) eval "${prefix}_script=mem_norm; ${prefix}_kf=relu; ${prefix}_ds=$D_STATE" ;;
        transformer) eval "${prefix}_script=transformer; ${prefix}_kf=raw; ${prefix}_ds=0" ;;
        mem8) eval "${prefix}_script=mem; ${prefix}_kf=raw; ${prefix}_ds=8" ;;
        mem16) eval "${prefix}_script=mem; ${prefix}_kf=raw; ${prefix}_ds=16" ;;
        mem32) eval "${prefix}_script=mem; ${prefix}_kf=raw; ${prefix}_ds=32" ;;
        mem64) eval "${prefix}_script=mem; ${prefix}_kf=raw; ${prefix}_ds=64" ;;
        mem_norm_raw) eval "${prefix}_script=mem_norm; ${prefix}_kf=raw; ${prefix}_ds=$D_STATE" ;;
        mem_norm_relu) eval "${prefix}_script=mem_norm; ${prefix}_kf=relu; ${prefix}_ds=$D_STATE" ;;
        mem_norm_softplus) eval "${prefix}_script=mem_norm; ${prefix}_kf=softplus; ${prefix}_ds=$D_STATE" ;;
        *) eval "${prefix}_script=$arm; ${prefix}_kf=raw; ${prefix}_ds=$D_STATE" ;;
    esac
}

i=0
while [ $i -lt ${#ARM_ARRAY[@]} ]; do
    arm0="${ARM_ARRAY[$i]}"
    arm1="${ARM_ARRAY[$((i+1))]:-}"

    set_arm_params "$arm0" "a0"
    if [ -n "$arm1" ]; then
        set_arm_params "$arm1" "a1"
    fi

    echo "-- pair: $arm0 (GPU0) + ${arm1:-none} (GPU1) --"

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
from collections import defaultdict

exp = os.environ.get("EXP", "1")
files = sorted(glob.glob(f"results/mqar_exp{exp}_*.json"))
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
with open(f"results/mqar_exp{exp}_merged.json", "w") as f:
    json.dump(merged, f, indent=2)
print(f"exp{exp} merged -> results/mqar_exp{exp}_merged.json")
for r in merged:
    print(f"  {r['arm']:18s} kf={r['key_feature']:8s} ds={r['d_state']:3d}  L10={r['acc_L10']} L18={r['acc_L18']}")
PYEOF

echo "=== Experiment $EXP complete ==="

# Commit and push
git add scripts/probe_mqar_experiments.py scripts/run_mqar_experiments_multi.sh results/ 2>/dev/null || true
if git diff --cached --quiet 2>/dev/null; then
  echo "no new results to commit"
else
  git commit -m "MQAR exp$EXP Kaggle results: $(date -u +%Y-%m-%dT%H:%M:%SZ)" 2>/dev/null || true
  git push origin main 2>/dev/null && echo "pushed to origin" || echo "push failed; results saved locally"
fi

echo "done"