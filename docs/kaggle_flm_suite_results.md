# Kaggle FLM Suite Results — 2026-12-01

**Status:** RESULTS FROM THE CURRENT / MOST RECENT KAGGLE RUN — kernel v3 (resubmitted via
`kaggle kernels push -p /tmp/kaggle_kernel` from the Kaggle CLI), currently executing.

A 2-GPU Kaggle run was submitted and is currently in progress.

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
[GPU1] [bench] arm=tree full_json={"arm": "tree", "n_seeds": 2, "count_N32": 0.996875, "count_N128": 1.0, "count_N256": 0.8833333333333333, "mqar4": 0.9875, "mqar8": 0.6328125, "seeds": [2, 3], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000}
```

Each `[bench] arm=<name> full_json=<json>` line is emitted by `scripts/flm_suite.py` after an arm's
benchmark results are merged, e.g. `print(f"[bench] arm={kind} full_json={json.dumps(row)}", flush=True)`.

## Notes

- This is the **updated** results file from the current output; the previous version's numbers are
  superseded by the bench lines captured from the current run.
- The `[bench]` lines appear in the Kaggle logs once an arm completes.
- For the current run: run in progress; training/bench output streaming.

## Related files

- `scripts/flm_suite.py` — ordered arm runner (writes results JSON + `[bench]` marker per arm)
- `scripts/run_flm_kaggle.py` — 2-GPU runner, tees child output to notebook + log, merges results
- `results/flm_suite.json` — merged benchmark results
- `docs/flm_benchmark_results.md` — this file
