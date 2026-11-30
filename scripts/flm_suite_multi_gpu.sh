#!/bin/bash
# FLM experiment suite — run on BOTH GPUs in parallel, then merge results.
# Splits seeds across GPUs: GPU0 gets seeds 0,1 ; GPU1 gets seeds 2,3 .
# Each GPU processes ALL arms, so both processes write full result files.
# Final merged result averages counts across all 4 seeds.
#
# Kaggle single command:
#   cd /kaggle/working/soda && git pull origin main && bash scripts/flm_suite_multi_gpu.sh
#
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

# --- knobs (env-overridable) ---
STEPS=${STEPS:-5000}
NB=${NB:-20}
D_MODEL=${D_MODEL:-128}
N_LAYERS=${N_LAYERS:-4}
MEM_STATE=${MEM_STATE:-16}
CTX=${CTX:-1024}

mkdir -p results

echo "== FLM suite on 2 GPUs: STEPS=$STEPS NB=$NB d=$D_MODEL n=$N_LAYERS mem=$MEM_STATE ctx=$CTX =="

# GPU 0: seeds 0,1
CUDA_VISIBLE_DEVICES=0 STEPS=$STEPS SEEDS="0,1" NB=$NB D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS \
  MEM_STATE=$MEM_STATE CTX=$CTX \
  python3 scripts/flm_suite.py --out results/flm_suite_gpu0.json > results/flm_suite_gpu0.log 2>&1 &
GPU0_PID=$!

# GPU 1: seeds 2,3
CUDA_VISIBLE_DEVICES=1 STEPS=$STEPS SEEDS="2,3" NB=$NB D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS \
  MEM_STATE=$MEM_STATE CTX=$CTX \
  python3 scripts/flm_suite.py --out results/flm_suite_gpu1.json > results/flm_suite_gpu1.log 2>&1 &
GPU1_PID=$!

echo "launched GPU0 pid=$GPU0_PID, GPU1 pid=$GPU1_PID"

wait $GPU0_PID $GPU1_PID
echo "both GPU processes finished"

# Merge: average per-arm metrics across all seeds (0,1 from GPU0; 2,3 from GPU1)
python3 - <<'PYEOF'
import json, os, math

def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return []

g0 = load("results/flm_suite_gpu0.json")
g1 = load("results/flm_suite_gpu1.json")
rows = {}
for r in g0 + g1:
    if "arm" not in r:
        continue
    if r["arm"] not in rows:
        rows[r["arm"]] = []
    rows[r["arm"]].append(r)

merged = []
for arm, rs in rows.items():
    n_seeds = sum(r.get("n_seeds", 0) for r in rs if isinstance(r.get("n_seeds"), int))
    out = {"arm": arm, "n_seeds": n_seeds, "seeds": sorted({s for r in rs for s in r.get("seeds", [])})}
    for k in ("count_N32", "count_N128", "count_N256", "mqar8"):
        vals = [r[k] for r in rs if k in r and isinstance(r[k], (int, float))]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    merged.append(out)

merged.sort(key=lambda r: r["arm"] != "transformer")
os.makedirs("results", exist_ok=True)
with open("results/flm_suite.json", "w") as f:
    json.dump(merged, f, indent=2)

print("merged results written to results/flm_suite.json")
for r in merged:
    print(f"  {r['arm']:22s} cN32={r['count_N32']} cN128={r['count_N128']} cN256={r['count_N256']} MQAR8={r['mqar8']} seeds={r['seeds']}")
PYEOF

echo "done"
