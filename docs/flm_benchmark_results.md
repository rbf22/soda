# FLM Benchmark Results — Kaggle Run (`rfenwick/notebooke10dc3828d`)

**Source:** Kaggle kernel run `rfenwick/notebooke10dc3828d` — streamed via the Kaggle CLI
(`kaggle kernels logs` / live log stream from `scripts/flm_suite.py` + `scripts/run_flm_kaggle.py`).

**Status:** FINAL — the Kaggle run finished with status `COMPLETE` and no failure message.

## Benchmark output

```
[GPU0] [bench] arm=tree full_json={"arm": "tree", "n_seeds": 2, "count_N32": 0.9984375, "count_N128": 1.0, "count_N256": 0.9984375, "mqar4": 0.9770833333333333, "mqar8": 0.49895833333333334, "seeds": [0, 1], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000}
[GPU1] [bench] arm=tree full_json={"arm": "tree", "n_seeds": 2, "count_N32": 0.996875, "count_N128": 1.0, "count_N256": 0.8833333333333333, "mqar4": 0.9875, "mqar8": 0.6328125, "seeds": [2, 3], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000}
[GPU0] [bench] arm=mem full_json={"arm": "mem", "n_seeds": 2, "count_N32": 1.0, "count_N128": 1.0, "count_N256": 1.0, "mqar4": 0.99375, "mqar8": 0.9510416666666667, "seeds": [0, 1], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000}
[GPU1] [bench] arm=mem full_json={"arm": "mem", "n_seeds": 2, "count_N32": 1.0, "count_N128": 1.0, "count_N256": 0.9791666666666667, "mqar4": 1.0, "mqar8": 1.0, "seeds": [2, 3], "d_model": 128, "n_layers": 4, "mem_state": 16, "steps": 5000}
```

Each `[bench] arm=<name> full_json=<json>` line is printed by `scripts/flm_suite.py` after an arm's
benchmark results are merged, e.g. `[bench] arm=tree full_json=...`. The JSON contains the arm's
final metrics (`count_N32/N128/N256`, `mqar4/mqar8`), seed count, seeds used, and run parameters.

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
