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

## Benchmark output

```
[bench] merged_all_arms_json={"run_params": {"steps": 5000, "nb": 20, "d_model": 128, "n_layers": 4, "mem_state": 16, "ctx": 1024, "gate_form": "sum_rmsnorm", "mem_mode": "global", "mode": "resume", "seeds_gpu0": "0,1", "seeds_gpu1": "2,3"}, "n_arms": 9, "all_correct": true, "arms": [{"arm": "tree", "n_runs": 2, "n_errors": 0, "seeds": [0, 1, 2, 3], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000, "count_N32": 0.9977, ...}, ...]}
```

Per-arm `[bench] arm=<name> full_json=<json>` lines were also emitted by `scripts/flm_suite.py` as
each arm completed (e.g. `[bench] arm=tree full_json={...}`).

## Arms

All 9 arms benchmarked — each with 2 runs (counting + MQAR) over seeds 0–3:

- `tree` ✅
- `mem` ✅
- `mem_norm` ✅
- `mem_hybrid` ✅
- `mem_count_unit` ✅
- `mem_norm_count_unit` ✅
- `mem_hybrid_count` ✅
- `mem+local64` ✅
- `transformer` ✅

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
