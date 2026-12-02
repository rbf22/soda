#!/usr/bin/env python3
"""Plot FLM training curves and benchmark comparisons from run logs.

Reads kernel run logs for the FLM suite, extracts per-(arm, seed, pass) training
loss curves, and plots them. Also plots benchmark metric comparisons from the
merged results JSON.

Log line formats expected (produced by scripts/flm_suite.py + run_flm_kaggle.py):
  [arm] <arm_name> seed=<n> START train            # counting pass
  [arm] <arm_name> seed=<n> START train mqar      # MQAR pass
  [GPU<x>] [train] seed=<n> step=<s>/<m> loss=<l> L=<L>

Usage:
  python3 scripts/plot_flm_training.py \
      --log-gpu0 results/flm_suite_gpu0.log \
      --log-gpu1 results/flm_suite_gpu1.log \
      --results results/flm_suite.json \
      --out results/plots
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAIN_RE = re.compile(r"^\[(?:GPU\d+)\] \[train\] seed=(\d+) step=(\d+)/(\d+) loss=([\d.]+) L=([\d.]+)")
ARM_TRAIN_RE = re.compile(r"^\[(?:GPU\d+)\] \[arm\] (?P<arm>.+?)\s+seed=(?P<seed>\d+) START train(?P<pass>\s+mqar)?")


def parse_train_log(path):
    """Return {(arm, seed, pass): [(step, loss), ...]} from a kernel run log.

    Each (arm, seed) trains TWICE: once for the counting evals (pass="counting",
    marker without "mqar") and once for the MQAR evals (pass="mqar", marker with
    "mqar"). The passes are separate training runs under different objectives, so
    their loss trajectories differ from each other.
    """
    series = {}
    arm = None
    pass_name = "counting"
    with open(path, "r") as f:
        for line in f:
            line = line.rstrip("\n")
            m = ARM_TRAIN_RE.match(line)
            if m:
                arm = m.group("arm")
                seed = int(m.group("seed"))
                pass_name = (m.group("pass") or "").strip() or "counting"
                series.setdefault((arm, seed, pass_name), [])
                continue
            m = TRAIN_RE.match(line)
            if m:
                seed = int(m.group(1))
                step = int(m.group(2))
                loss = float(m.group(4))
                series.setdefault((arm, seed, pass_name), []).append((step, loss))
    return series


def plot_training_curves(series, out_dir):
    """One figure per (arm, pass): loss vs step for each seed."""
    by_key = {}
    for (arm, seed, p), pts in series.items():
        if not pts:
            continue
        by_key.setdefault((arm, p), {}).setdefault(seed, pts)

    os.makedirs(out_dir, exist_ok=True)
    for (arm, p), seeds in sorted(by_key.items()):
        fig, ax = plt.subplots(figsize=(8, 5))
        for seed, pts in sorted(seeds.items()):
            xs = [q[0] for q in pts]
            ys = [q[1] for q in pts]
            ax.plot(xs, ys, marker="o", label=f"seed={seed}")
        ax.set_title(f"FLM training curve: {arm} ({p})")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        out = os.path.join(out_dir, f"train_curve_{arm}_{p}.png")
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)
        print(f"wrote {out}")


def plot_benchmark_comparison(merged, out_dir):
    """Bar chart of final benchmark metrics per arm from merged results."""
    if not merged or not merged.get("arms"):
        print("no benchmark data found; skipping comparison plot")
        return
    arms = merged["arms"]
    names = [a["arm"] for a in arms]
    metrics = {
        "cN32": "count_N32",
        "cN128": "count_N128",
        "cN256": "count_N256",
        "mqar4": "mqar4",
        "mqar8": "mqar8",
    }
    data = {m: [] for m in metrics}
    for a in arms:
        for m, key in metrics.items():
            data[m].append((a.get("arm"), a.get(key)))
    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(names))
    width = 0.8 / len(metrics)
    for i, (m, key) in enumerate(metrics.items()):
        vals = [v for _, v in data[m] if v is not None]
        ax.bar([x[j] + i * width for j in range(len(names))], vals, width, label=m)
    ax.set_xticks([x[j] + width * (len(metrics) - 1) / 2 for j in range(len(names))])
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("metric value")
    ax.set_title("FLM benchmark comparison across arms")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    out = os.path.join(out_dir, "bench_comparison.png")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-gpu0", default="results/flm_suite_gpu0.log")
    ap.add_argument("--log-gpu1", default="results/flm_suite_gpu1.log")
    ap.add_argument("--results", default="results/flm_suite.json")
    ap.add_argument("--out-dir", default="results/plots")
    args = ap.parse_args()

    series = {}
    for p in [args.log_gpu0, args.log_gpu1]:
        if os.path.exists(p):
            series.update(parse_train_log(p))

    plot_training_curves(series, args.out_dir)

    merged = None
    if os.path.exists(args.results):
        with open(args.results) as f:
            merged = json.load(f)
    plot_benchmark_comparison(merged, args.out_dir)


if __name__ == "__main__":
    main()
