#!/usr/bin/env python3
"""Selection at 2k-8k: does additive merge lose its length-robust routing?"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synthetic_stress.merge_comparison import MergeClassifier, acc, train  # noqa: E402
from synthetic_stress.stress import TASKS  # noqa: E402


def main():
    task_fn, n_classes = TASKS["select"]
    d, batch, steps = 64, 128, 800
    results = []
    for merge in ("convex", "sum_merge", "tanh_residual"):
        torch.manual_seed(0)
        model = MergeClassifier(d, n_classes, merge)
        train(model, task_fn, steps, batch, 0, Ns=[16, 32, 64, 128, 256])
        row = {"merge": merge}
        for N in (1024, 2048, 4096, 8192):
            row[f"acc@N{N}"] = round(acc(model, task_fn, N, batch, 0, n_batches=50), 3)
        results.append(row)
        print(row, flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/selection_length.json", "w"), indent=2)


if __name__ == "__main__":
    main()
