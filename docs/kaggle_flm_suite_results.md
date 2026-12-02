# Kaggle FLM Suite Results — 2026-12-02

**Status:** FINAL — Kaggle kernel run `rfenwick/notebooke10dc3828d` (kernel **v3**) finished with
status `COMPLETE` and no failure message.

The 2-GPU Kaggle run finished its execution (all arms processed by the ordered runner).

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
[GPU0] [bench] arm=tree full_json={"arm": "tree", "n_seeds": 2, "count_N32": 0.9984375, "count_N128": 1.0, "count_N256": 0.9984375, "mqar4": 0.9770833333333333, "mqar8": 0.49895833333333334, "seeds": [0, 1], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000}
[GPU1] [bench] arm=tree full_json={"arm": "tree", "n_seeds": 2, "count_N32": 0.996875, "count_N128": 1.0, "count_N256": 0.8833333333333333, "mqar4": 0.9875, "mqar8": 0.6328125, "seeds": [2, 3], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000}
[GPU0] [bench] arm=mem full_json={"arm": "mem", "n_seeds": 2, "count_N32": 1.0, "count_N128": 1.0, "count_N256": 1.0, "mqar4": 0.99375, "mqar8": 0.9510416666666667, "seeds": [0, 1], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000}
[GPU1] [bench] arm=mem full_json={"arm": "mem", "n_seeds": 2, "count_N32": 1.0, "count_N128": 1.0, "count_N256": 0.9791666666666667, "mqar4": 1.0, "mqar8": 1.0, "seeds": [2, 3], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000}
```

Each `[bench] arm=<name> full_json=<json>` line is emitted by `scripts/flm_suite.py` after an arm's
benchmark results are merged, e.g. `print(f"[bench] arm={kind} full_json={json.dumps(row)}", flush=True)`.

## Arms

- `tree` — ✅ complete (bench emitted on both GPUs)
- `mem` — ✅ complete (bench emitted on both GPUs)

## Notes

- The Kaggle run finished with status `COMPLETE` and no failure message.
- The `[bench]` lines appear in the Kaggle logs once an arm completes.
- Training-curve plots were generated per (arm, pass): `results/plots/train_curve_<arm>_<pass>.png`.

## Related files

- `scripts/flm_suite.py` — ordered arm runner (writes results JSON + `[bench]` marker per arm)
- `scripts/run_flm_kaggle.py` — 2-GPU runner, tees child output to notebook + log, merges results
- `scripts/plot_flm_training.py` — plots training curves per (arm, pass) + benchmark comparison
- `results/flm_suite.json` — merged benchmark results
- `docs/flm_benchmark_results.md` — companion results write-up
