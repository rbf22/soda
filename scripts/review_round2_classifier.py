#!/usr/bin/env python3
"""Review round 2 (classifier): multi-seed extended counting + selection to 8k,
including normalized additive merges (fixed scaling and RMSNorm)."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synthetic_stress.merge_comparison import MergeClassifier, acc, train  # noqa: E402
from synthetic_stress.stress import TASKS  # noqa: E402


def run(task, merges, seeds, Ns, d=64, steps=800):
    task_fn, n_classes = TASKS[task]
    rows = []
    for merge in merges:
        for seed in seeds:
            torch.manual_seed(seed)
            model = MergeClassifier(d, n_classes, merge)
            train(model, task_fn, steps, 128, seed, Ns=[16, 32, 64, 128, 256])
            row = {"task": task, "merge": merge, "seed": seed}
            for N in Ns:
                row[f"acc@N{N}"] = acc(model, task_fn, N, 128, 0, n_batches=30)
            rows.append(row)
            print(row, flush=True)
    return rows


def main():
    rows = []
    rows += run("count_multitype", ("convex", "sum_merge"), (0, 1, 2), (64, 256, 1024))
    rows += run("select", ("convex", "sum_merge", "sum_scaled", "sum_rmsnorm"),
                (0, 1, 2), (1024, 2048, 4096, 8192))
    os.makedirs("results", exist_ok=True)
    json.dump(rows, open("results/review_round2_classifier.json", "w"), indent=2)


if __name__ == "__main__":
    main()
