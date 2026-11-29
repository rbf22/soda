#!/usr/bin/env python3
"""Reviewer follow-up: counting beyond a single token type / value range."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synthetic_stress.merge_comparison import MergeClassifier, acc, train  # noqa: E402
from synthetic_stress.stress import TASKS  # noqa: E402


def main():
    d, batch, steps = 64, 128, 800
    results = []
    for merge in ("convex", "sum_merge"):
        for task in ("count_multitype", "sum_varied"):
            torch.manual_seed(0)
            task_fn, n_classes = TASKS[task]
            model = MergeClassifier(d, n_classes, merge)
            train(model, task_fn, steps, batch, 0, Ns=[16, 32, 64, 128, 256])
            row = {"merge": merge, "task": task}
            for N in (64, 256, 1024):
                row[f"acc@N{N}"] = round(acc(model, task_fn, N, batch, 0, n_batches=50), 3)
            results.append(row)
            print(row, flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(results, open("results/extended_counting.json", "w"), indent=2)


if __name__ == "__main__":
    main()
