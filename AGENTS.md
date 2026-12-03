# AGENTS.md — SODA / FLM repo workflow

## What this repo is
SODA/FLM experiments: causal Fenwick-tree / associative-memory language model code, probes, training scripts, and Kaggle run tooling.

## Key locations
- `src/` — model/code (e.g. `gtcausal.py`, baselines)
- `scripts/` — training/probes/runners (`train.py`, `flm_suite.py`, `run_scaling_kaggle.py`, `kaggle_job.py`)
- `results/` — JSON logs, plots, CSV outputs
- `docs/` — design notes/results writeups
- `article/` — article/scaling proposal

## Local environment
- Python deps are managed with Poetry in this workspace. Use the repo’s configured Poetry env when running Python tools.
- Kaggle CLI is available; credentials live in `~/.kaggle/kaggle.json` (do **not** commit secrets).
- Prefer `rg` for search; avoid destructive git commands unless explicitly requested.

## Kaggle “sodacan” job engine (preferred for remote runs)

`sodacan` is a permanent Kaggle notebook used as a generic job runner so you don’t have to edit the Kaggle UI for every run.

- **Kernel:** `rfenwick/sodacan` — https://www.kaggle.com/code/rfenwick/sodacan
- **Notebook behavior:** clones/pulls `https://github.com/rbf22/soda.git` into `/kaggle/working/soda`, then runs `python3 /kaggle/working/soda/scripts/kaggle_job.py`.
- **Attached dataset:** `rfenwick/soda-1b-finewebedu` (mounted under `/kaggle/input/soda-1b-finewebedu`)
- **Settings:** GPU T4 x2, Internet On, private

### Run a job (normal workflow)
1. Edit `scripts/kaggle_job.json` in the repo to define the job.
2. Commit and push to GitHub `main`.
3. Trigger the kernel run:
   ```bash
   kaggle kernels push -p /tmp/sodacan
   ```
   (Use the prepared `/tmp/sodacan` kernel dir containing `sodacan.ipynb` and `kernel-metadata.json`, or recreate it from the known kernel metadata.)
4. Monitor:
   ```bash
   kaggle kernels status rfenwick/sodacan
   kaggle kernels output rfenwick/sodacan -p /tmp/sodacan_out
   ```
   For live logs, use KaggleApi `kernels_logs_stream`.

### Job config format (`scripts/kaggle_job.json`)
```json
{
  "job": "smoke",
  "smoke": {
    "data_dir": "/kaggle/input/soda-1b-finewebedu",
    "out_dir": "/kaggle/working/results/smoke",
    "max_steps": 2
  },
  "scaling_pilot": {
    "DATA_DIR": "/kaggle/input/soda-1b-finewebedu",
    "OUT_DIR": "/kaggle/working/results/scaling_pilot",
    "MAX_STEPS": "1000",
    "DTYPE": "float32",
    "RESUME": "1"
  },
  "command": "echo hello"
}
```

Supported jobs:
- `smoke` — verifies dataset presence, torch/cuda, runs tiny 2-GPU mem+transformer sanity via `scripts/run_scaling_kaggle.py`.
- `scaling_pilot` — runs `scripts/run_scaling_kaggle.py` with env vars from config (mem on GPU0, transformer on GPU1).
- `command` — runs an arbitrary shell command (escape hatch).

## Training/logging conventions
- `scripts/train.py` saves **overwriting `ckpt.pt` every eval interval** (crash recovery) and `best.pt` on val-loss improvement; writes `train_log.jsonl`.
- Keep outputs in `/kaggle/working/results/...` on Kaggle so they are included in notebook output; **Save Version** / publish output as a Kaggle Dataset for persistence across sessions.
- Prefer logging benchmark data to stdout/logs; Kaggle logs are the main observable artifact.

## Data
- Tokenized FineWeb-Edu shard dataset: `rfenwick/soda-1b-finewebedu` (files `train.bin`, `val.bin`, uint16 GPT-2 tokenized).
- Prepare locally/Kaggle with `scripts/prepare_data.py` if needed.

## Safety / hygiene
- Do not commit secrets (`~/.kaggle/kaggle.json`, tokens).
- Be careful with Kaggle quota (30 GPU hrs/week); check status before long runs.
- Prefer small smoke tests (`MAX_STEPS=2`/`200`) before full pilot/stage runs.
- When changing remote-run behavior, prefer changing repo scripts/config + git push, not ad-hoc Kaggle UI edits.
