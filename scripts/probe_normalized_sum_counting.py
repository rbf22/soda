#!/usr/bin/env python3
"""Counting counterpart to the normalized-sum selection probe."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synthetic_stress.merge_comparison import MergeClassifier, acc, train  # noqa: E402
from synthetic_stress.stress import TASKS  # noqa: E402


def main():
    task_fn, n_classes = TASKS["count"]
    rows = []
    for merge in ("sum_merge", "sum_scaled", "sum_rmsnorm"):
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            model = MergeClassifier(128, n_classes, merge)
            train(model, task_fn, 800, 128, seed, Ns=[16, 32, 64, 128, 256])
            row = {"merge": merge, "seed": seed}
            for N in (64, 256, 1024):
                row[f"acc@N{N}"] = acc(model, task_fn, N, 128, 0, n_batches=30)
            rows.append(row)
            print(row, flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(rows, open("results/normalized_sum_counting.json", "w"), indent=2)


if __name__ == "__main__":
    main()
