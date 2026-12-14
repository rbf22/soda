# Kaggle job submission — instructions for agents

> How to submit/monitor jobs on this repo's Kaggle kernels, as used Dec 2026
> (sodacan v3–v24). Pair with `AGENTS.md` (pitfalls) and `docs/scaling_ablation_review.md`
> (results). **Standing rules:** never commit `~/.kaggle/kaggle.json`; repo-driven config only
> (no ad-hoc Kaggle UI edits); check quota + session count before every push.

## 0. Can we submit right now? (check first)

```bash
# 1) Quota (window refreshes weekly; API figure may lag/be advisory — Dec 19, 2026 refresh;
#    totalTimeAllowed was 21600s = 6h GPU/window; pushes are the real test)
poetry run python -c "
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate(); print(api.quota_view())"

# 2) Session capacity (max 2 batch GPU sessions queued+running; check BEFORE pushing)
poetry run kaggle kernels status rfenwick/sodacan
```

If both quota and sessions allow it, **yes — submit normally** (push below). If the push
returns `Maximum batch GPU session count of 2 reached`, a queued/run­ning session must finish
or be cancelled in the web UI (no CLI cancel for queued versions) — do not spam re-pushes
(each push supersedes a queued version and wastes queue position).

## 1. The kernels

| Kernel | GPU | Use for |
|---|---|---|
| `rfenwick/sodacan` (permanent job engine) | T4×2 paired (default, no `machine_shape`) | training (2 arms), suite probes, evals |
| `rfenwick/sodacan-cpu-eval` (sibling) | CPU (`enable_gpu: false`) | loss-by-position evals, mount/layout probes — starts in ~30s, no GPU queue |

There is **no single-GPU T4 shape** on Kaggle (paired T4×2 or TPU v5e-8 only; our code is
CUDA/MPS/CPU, not TPU). Do not set `machine_shape: NvidiaTeslaT4`.

Notebook (both kernels): cell 1 clones/pulls the repo, cell 2 runs the job engine:
```
!git clone https://github.com/rbf22/soda.git /kaggle/working/soda || (cd /kaggle/working/soda && git pull)
!python3 /kaggle/working/soda/scripts/kaggle_job.py
```

## 2. The job engine (`scripts/kaggle_job.py` ← `scripts/kaggle_job.json`)

Edit `scripts/kaggle_job.json` in the repo → commit → push `main` → push kernel (below).
The kernel always pulls fresh `main`. Three job types:

```jsonc
// (a) scaling_pilot — mem GPU0 + transformer GPU1 via run_scaling_kaggle.py (env-knob driven)
{ "job": "scaling_pilot", "scaling_pilot": {
  "DATA_DIR": "/kaggle/input/datasets/rfenwick/soda-1b-finewebedu",
  "OUT_DIR": "/kaggle/working/results/memv2_pna_rms",
  "MAX_STEPS": "2000", "BATCH_SIZE": "1", "GRAD_ACCUM": "16",
  "DTYPE": "float32", "RESUME": "1", "GATE_FORM": "pna_rms", "MAX_GRAD_NORM_SKIP": "50" } }

// (b) command — arbitrary shell (ablations read values from stdout/train_log at the end)
{ "job": "command", "command": "..." }

// (c) smoke — dataset/torch sanity, tiny 2-step run
{ "job": "smoke", "smoke": { "data_dir": "...", "out_dir": "...", "max_steps": 2 } }
```

Runner env knobs (`scripts/run_scaling_kaggle.py`): `DATA_DIR, OUT_DIR, MAX_STEPS, BATCH_SIZE,
GRAD_ACCUM, CTX (2048), D_MODEL (512), N_LAYERS (16), LR (6e-4), SEED, DTYPE, RESUME,
RESUME_FROM, GATE_FORM, ASSOC_STATE, ASSOC_COUNT*, ASSOC_READOUT_SCALE, ASSOC_SMALL_O_INIT,
LOCAL_ATTN_BLOCK, PREFIX_ATTENTION, MAX_GRAD_NORM_SKIP`. Keys in `scaling_pilot` config are
upper-cased into env vars automatically.

For parallel ablation arms via `command`, tee stdout live (never redirect-only-to-file):
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
  python3 scripts/train.py ... 2>&1 | tee <arm>_stdout.log | sed -u 's/^/[a1] /' &
```

## 3. Push & monitor

```bash
# kernel dir /tmp/sodacan must contain sodacan.ipynb + kernel-metadata.json (see §5)
poetry run kaggle kernels push -p /tmp/sodacan        # -> "Kernel version N successfully pushed"
poetry run kaggle kernels status rfenwick/sodacan     # QUEUED | RUNNING | COMPLETE | ERROR
poetry run kaggle kernels logs rfenwick/sodacan | tail -40   # JSONL stream (flushed at completion via CLI)
poetry run kaggle kernels output rfenwick/sodacan -p /tmp/outN   # SLOW (GBs of checkpoints); prefer logs
```

Notes:
- QUEUED for hours (weekends especially) is **normal capacity wait**, not a broken job.
  Phase D waited ~17h. Long runs (2000 steps ≈ 8.5h) risk session limits — checkpointing is
  every-eval `ckpt.pt` + `best.pt`; resume across versions via `kernel_sources` (below).
- CLI `logs` are only flushed at completion; live progress is in the web UI. Final tails +
  `train_log.jsonl` dumps in the `command` string make results parseable from the log alone.

## 4. Memory sizing (learned at cost of several OOMs)

T4 = 14.6 GB/GPU. fp32 training static ≈ **16 bytes/param** (weights+grads+AdamW m/v) +
activations. Baseline mem (181.6M) at bs2×ga8/ctx2048 already had <0.5GB headroom
(first-backward logits grad = 786 MiB at bs2). Rules:
- New branches (local64 +16.8M params, prefix +8.4M, larger assoc state) → **bs1×ga16** +
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (same effective batch 16).
- Confirm the first backward passes before assuming health; `--max_grad_norm_skip 50` guards
  against spike-poisoned Adam (mem spikes to >100 occur even with `pna_rms`).

## 5. Kernel dir (recreate when `/tmp` is cleaned)

`/tmp/sodacan/{sodacan.ipynb, kernel-metadata.json}` and `/tmp/sodacan-cpu-eval/...`.
Notebook cells **need `id` fields** (nbformat ≥4.5 validation) — copy structure from repo
`notebooke10dc3828d.ipynb`, validate with `nbformat.validate`. Metadata essentials:
```json
{ "id": "rfenwick/sodacan", "title": "sodacan", "code_file": "sodacan.ipynb",
  "language": "python", "kernel_type": "notebook", "is_private": "true",
  "enable_gpu": "true", "enable_internet": "true",
  "dataset_sources": ["rfenwick/soda-1b-finewebedu"],
  "kernel_sources": ["rfenwick/sodacan"], "competition_sources": [], "model_sources": [] }
```
(CPU sibling: `"enable_gpu": "false"`, id `rfenwick/sodacan-cpu-eval`.)

## 6. Mount paths — never hardcode

Dataset → `/kaggle/input/datasets/<owner>/<slug>/`; self kernel-source → `/kaggle/input/<slug>/`;
cross-kernel source → `/kaggle/input/notebooks/<owner>/<slug>/`. Scripts auto-resolve by walking
`/kaggle/input` for a suffix (`resolve_data_dir`, checkpoint resolution in
`eval_loss_by_position.py`, `RESUME_FROM` detection in `run_scaling_kaggle.py`).

**Cross-session resume:** `/kaggle/working` is ephemeral. Attach prior output via
`kernel_sources` in metadata + `RESUME_FROM` (runner copies `ckpt.pt/best.pt/train_log.jsonl/
summary.json`). Caveat: cosine LR is relative to `MAX_STEPS` — resuming with a larger
`MAX_STEPS` jumps LR back up.

## 7. Workflow checklist

1. `status` + quota check (don't burn the 2-session budget).
2. Edit `scripts/kaggle_job.json` (and any code) → targeted tests locally (`PYTHONPATH=src pytest`).
3. Commit + push `main`.
4. Ensure `/tmp/sodacan` exists (recreate per §5 if cleaned; validate notebook).
5. `kaggle kernels push -p /tmp/sodacan`; record returned version number.
6. Monitor `status`; on COMPLETE pull `logs` (fast) before `output` (slow, GBs).
7. Archive numbers into `results/*.json` (+ update `docs/scaling_ablation_review.md` §9),
   commit + push. Never commit secrets.
