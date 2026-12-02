# Kaggle FLM Suite Results — 2026-12-02

**Status:** FINAL — Kaggle kernel run `rfenwick/notebooke10dc3828d` (kernel **v3**) finished with
status `COMPLETE` and no failure message. The 2-GPU run processed all 9 arms and emitted a merged
benchmark summary (`[bench] merged_all_arms_json=...`, `n_arms=9`, `all_correct=true`).

## Run parameters

| Field | Value |
|---|---|
| `STEPS` | 5000 |
| `SEEDS` | 0, 1 (GPU 0) ; 2, 3 (GPU 1) — 4 seeds total |
| `NB` | 20 |
| `D_MODEL` | 128 |
| `N_LAYERS` | 4 |
| `MEM_STATE` | 16 |
| `CTX` | 1024 |
| `DEVICE` | cuda (2 GPUs) |

## Results (merged, 4 seeds)

| Arm | count_N32 | count_N128 | count_N256 | mqar4 | mqar8 |
|---|---:|---:|---:|---:|---:|
| tree | 0.9977 | 1.0000 | 0.9409 | 0.9823 | 0.5659 |
| mem | 1.0000 | 1.0000 | 0.9896 | 0.9969 | 0.9755 |
| mem_norm | 0.7336 | 0.7167 | 0.6901 | 0.3565 | 0.2992 |
| mem_hybrid | 0.7878 | 0.5604 | 0.3878 | 0.2516 | 0.2469 |
| mem_count_unit | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9758 |
| mem_norm_count_unit | 0.5753 | 0.3326 | 0.2818 | 0.2638 | 0.2542 |
| mem_hybrid_count | 0.4565 | 0.4143 | 0.3542 | 0.2958 | 0.2706 |
| mem+local64 | 0.9995 | 0.9990 | 0.8156 | 0.9979 | 0.9961 |
| transformer | 1.0000 | 1.0000 | 0.5193 | 0.3128 | 0.2708 |

## Benchmark output

```
[bench] merged_all_arms_json={"run_params": {"steps": 5000, "nb": 20, "d_model": 128, "n_layers": 4, "mem_state": 16, "ctx": 1024, "gate_form": "sum_rmsnorm", "mem_mode": "global", "mode": "resume", "seeds_gpu0": "0,1", "seeds_gpu1": "2,3"}, "n_arms": 9, "all_correct": true, "arms": [{"arm": "tree", "n_runs": 2, "n_errors": 0, "seeds": [0, 1, 2, 3], ...}, ...]}
```

Per-arm `[bench] arm=<name> full_json=<json>` lines were also emitted by `scripts/flm_suite.py` as
each arm completed (e.g. `[bench] arm=tree full_json={...}`).

## Key takeaways

- **Strongest overall:** `mem_count_unit` (perfect counting across N32/N128/N256; near-perfect MQAR8 0.976). `mem` is close behind (0.990 at N256, 0.976 MQAR8).
- **Best MQAR8:** `mem+local64` (0.996) with excellent MQAR4/counting up to N128, but counting drops at N256 (0.816) — local attention helps retrieval, long-range counting is harder.
- **Baseline reference:** `transformer` is perfect on N32/N128 but falls to 0.519 at N256 and is weak on MQAR (0.313/0.271), consistent with counting/retrieval difficulty at longer ranges.
- **Tree:** solid counting (0.941 at N256) and strong MQAR4 (0.982), but MQAR8 lags (0.566).
- **Weaker variants:** `mem_norm`, `mem_hybrid`, `mem_norm_count_unit`, `mem_hybrid_count` underperform in this run/config on both counting and MQAR — worth investigating (normalization/hybrid interaction, training stability, or hyperparam sensitivity).
- **Caveat:** single run configuration (STEPS=5000, d=128, 4 layers, mem=16, 4 seeds). Treat as directional; confirm with reruns/ablations before strong claims.

## Notes

- The Kaggle run finished with status `COMPLETE` and no failure message.
- The `[bench]` lines appear in the Kaggle logs once an arm completes; the final line is the
  merged-all-arms summary (`[bench] merged_all_arms_json=...`).
- Training-curve plots were generated per (arm, pass): `results/plots/train_curve_<arm>_<pass>.png`.

## Related files

- `scripts/flm_suite.py` — ordered arm runner (writes results JSON + `[bench]` marker per arm)
- `scripts/run_flm_kaggle.py` — 2-GPU runner, tees child output to notebook + log, merges results
- `scripts/plot_flm_training.py` — plots training curves per (arm, pass) + benchmark comparison
- `results/flm_suite.json` — merged benchmark results
- `results/plots/` — generated training-curve + benchmark-comparison plots
- `docs/flm_benchmark_results.md` — companion results write-up
