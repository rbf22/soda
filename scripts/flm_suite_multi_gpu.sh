#!/bin/bash
# FLM experiment suite — run on BOTH GPUs in parallel, then merge results AND push back to origin.
#
# Kaggle single cell (one command, handles clone/pull/run/commit/push):
#   bash scripts/flm_suite_multi_gpu.sh
#
# Splits seeds across GPUs: GPU0 gets seeds 0,1 ; GPU1 gets seeds 2,3 .
# Each GPU processes ALL arms, so both processes write full result files.
# Final merged result averages counts across all 4 seeds.
#
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src
REPO_DIR="$(pwd)"

# --- knobs (env-overridable) ---
STEPS=${STEPS:-5000}
NB=${NB:-20}
D_MODEL=${D_MODEL:-128}
N_LAYERS=${N_LAYERS:-4}
MEM_STATE=${MEM_STATE:-16}
CTX=${CTX:-1024}

# --- git identity ---
git config user.name "${GIT_USER_NAME:-soda agent}" 2>/dev/null || true
git config user.email "${GIT_USER_EMAIL:-soda agent <agent@soda.local>}" 2>/dev/null || true

# --- clone or pull ---
if [ ! -d .git ]; then
  echo "== no git repo here; cloning https://github.com/rbf22/soda.git =="
  cd /kaggle/working 2>/dev/null || cd /
  git clone https://github.com/rbf22/soda.git soda 2>/dev/null || true
  cd soda 2>/dev/null || cd "$REPO_DIR"
fi
git pull origin main 2>/dev/null || git pull 2>/dev/null || echo "pull failed (may be offline); continuing with local changes"

echo "== FLM suite on 2 GPUs: STEPS=$STEPS NB=$NB d=$D_MODEL n=$N_LAYERS mem=$MEM_STATE ctx=$CTX =="

# --- run both GPUs in parallel ---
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

# --- merge results ---
python3 - <<'PYEOF'
import json, os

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
    for k in ("count_N32", "count_N128", "count_N256", "mqar4", "mqar8"):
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

echo "done merging"

# --- commit and push back to origin ---
git add scripts/flm_suite.py scripts/flm_suite_multi_gpu.sh results/flm_suite.json results/flm_suite_gpu0.json results/flm_suite_gpu1.json results/flm_suite_gpu0.log results/flm_suite_gpu1.log 2>/dev/null || true
if git diff --cached --quiet 2>/dev/null; then
  echo "no changes to commit"
else
  git commit -m "FLM suite Kaggle results: STEPS=$STEPS D_MODEL=$D_MODEL N_LAYERS=$N_LAYERS SEEDS=0,1,2,3" 2>/dev/null || true
  git push origin main 2>/dev/null && echo "pushed to origin/main" || echo "push failed (may be offline or no remote); results are in results/flm_suite.json locally"
fi

echo "all done"
