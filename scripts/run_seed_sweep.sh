#!/bin/bash
# Reviewer follow-up: multi-seed smoke perplexity (3 seeds x GT/B1/B2).
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH=src

COMMON="--d_model 96 --n_layers 2 --ctx 256 --batch_size 16 --max_steps 600 --eval_interval 100 --eval_iters 20 --samples 0"

for seed in 0 1 2; do
  python3 scripts/train.py --model gt --out_dir results/seeds/gt_s${seed} --seed $seed $COMMON
  python3 scripts/train.py --model b1 --out_dir results/seeds/b1_s${seed} --seed $seed $COMMON --n_heads 6
  python3 scripts/train.py --model b2 --out_dir results/seeds/b2_s${seed} --seed $seed $COMMON --n_heads 6 --window 128
done

python3 - <<'PY'
import json, glob, statistics
summary = {}
for model in ("gt", "b1", "b2"):
    vals = [json.load(open(p))["best_val_loss"] for p in sorted(glob.glob(f"results/seeds/{model}_s*/summary.json"))]
    mean, std = statistics.mean(vals), statistics.stdev(vals)
    summary[model] = {"mean": mean, "std": std, "n": len(vals), "values": vals}
    print(f"{model}: mean={mean:.4f} std={std:.4f} n={len(vals)} vals={vals}")
json.dump(summary, open("results/seed_sweep_summary.json", "w"), indent=2)
PY
