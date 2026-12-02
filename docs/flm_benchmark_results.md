# FLM Benchmark Results — Kaggle Run (`rfenwick/notebooke10dc3828d`)

**Source:** Kaggle kernel run `rfenwick/notebooke10dc3828d` — streamed via the Kaggle CLI
(`kaggle kernels logs` / live log stream from `scripts/flm_suite.py` + `scripts/run_flm_kaggle.py`).

**Status:** FINAL — the Kaggle run finished with status `COMPLETE` and no failure message; all 9 arms
were benchmarked and the final merged summary (`[bench] merged_all_arms_json=...`) reported
`"n_arms": 9, "all_correct": true`.

## Benchmark output

```
[bench] merged_all_arms_json={"run_params": {"steps": 5000, ...}, "n_arms": 9, "all_correct": true, "arms": [...]}
```

Per-arm `[bench] arm=<name> full_json=<json>` lines were also emitted by `scripts/flm_suite.py` as
each arm completed (e.g. `[bench] arm=tree full_json={...}`).

## Run parameters (final Kaggle run)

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

## How to reproduce the bench output

```bash
# stream / fetch the kernel logs (includes [bench] lines once arms complete)
kaggle kernels logs rfenwick/notebooke10dc3828d

# or run the suite directly and capture the [bench] lines
bash scripts/flm_suite_multi_gpu.sh
```

The `[bench]` marker is emitted in `scripts/flm_suite.py` right after each arm's benchmark row is
written, e.g.:

```python
print(f"[bench] arm={kind} full_json={json.dumps(row)}", flush=True)
```

## Related

- `scripts/flm_suite.py` — ordered arm runner (writes results JSON + `[bench]` marker per arm)
- `scripts/run_flm_kaggle.py` — 2-GPU runner, tees child output to notebook + log, merges results
- `scripts/plot_flm_training.py` — plots training curves per (arm, pass) + benchmark comparison
- `results/flm_suite.json` — merged benchmark results
- `results/plots/` — generated training-curve + benchmark-comparison plots
- `docs/kaggle_flm_suite_results.md` — fuller FLM suite results write-up
