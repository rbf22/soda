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
- **Attached dataset:** `rfenwick/soda-1b-finewebedu` (mounted under `/kaggle/input/datasets/rfenwick/soda-1b-finewebedu`; `kaggle_job.py` auto-resolves the mount path — do not hardcode)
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

### Kaggle operational pitfalls (learned the hard way, Dec 2026 — read before pushing)
- **Machine shapes:** Kaggle's GPU option here is the **paired T4×2 only**. There is no single-T4 shape — do **not** set `machine_shape: NvidiaTeslaT4` (unsupported; the session may never schedule). A TPU v5e-8 option exists but `train.py`/evals are CUDA/MPS/CPU-only — don't use TPU without porting the code. Default (no `machine_shape`) = paired T4×2 and is what sodacan uses.
- **Quota countdown = wall-clock seconds.** The account's real pool is **30 h/week** (user-confirmed Dec 27: 24 h 34 m of 30 h left after ~5.4 h used) — `KaggleApi().quota_view()`'s `totalTimeAllowed: 21600s` / `timeUsed` is misleading (a 6 h-style field; do not treat 2,729 s "remaining" as the real limit). Size long runs to fit the 30 h pool (mem ~1,700–2,100 s/100 steps at d512/ctx2048/bs1×ga16) and remember per-run T4 session max ~12 h.
- **Live logs while RUNNING:** CLI `kaggle kernels logs rfenwick/sodacan` is empty mid-run; use `KaggleApi().kernels_logs_stream('rfenwick/sodacan')` (replays from start; filter it). On COMPLETE, CLI `kernels logs` dumps the whole JSONL.
- **Do not change `scripts/kaggle_job.json` on `main` while a kernel is QUEUED/RUNNING** — a queued kernel pulls `main` at start and would run the new job. Safe ordering: push job A, wait until status RUNNING (it has cloned), then commit job B to `main` and push the other kernel.
- **Preserve checkpoints across versions:** sodacan mounts only the latest completed version's output via `kernel_sources`; a short eval/gate job (v29) overwrites the output of a training run (v28). Before pushing a non-training version, have its job copy the mounted `results/<run>/<arm>/{ckpt.pt,best.pt,train_log.jsonl,summary.json}` into `/kaggle/working/results/<run>/...` (see `scripts/kaggle_gates_and_preserve.sh` for the v28→v29 case). **Watch disk space:** each preserved copy of `memv3_br` is ~9.4 GB (2.4 GB × 2 ckpts × 2 arms); re-preserving across successive versions filled `/kaggle/working` and turned v33 ERROR at notebook-save time even though training succeeded (results still downloadable via `kernels_output` with `file_pattern`). Don't re-copy the same large checkpoints every version; preserve only when needed or copy small JSON/logs, and keep the mounted chain shallow. (Also note `train.py` requires `--model`; a missing flag fails instantly with rc=2 without burning much quota.)
- **Max 2 batch GPU sessions** queued/running at once (`Maximum batch GPU session count of 2 reached`). **Check `kaggle kernels status` before every push.** Pushing a new version supersedes a queued previous one; there is no CLI cancel for a queued version — cancel via the Kaggle web UI. Don't spam re-pushes to "unstick" a queue; each one wastes a session slot.
- **QUEUED for hours is normal** for T4×2 (weekends especially) and does not mean the job is broken. Check quota separately (`KaggleApi().quota_view()` — reported 6h/window, 0 used, refreshed 2026-12-12; verify, it may differ from older 30h notes). **CPU kernels start almost immediately**: sibling kernel `rfenwick/sodacan-cpu-eval` (same notebook, `enable_gpu: false`) runs evals/diagnostics without the GPU queue. Use it for loss-by-position evals and mount/layout probes.
- **Mount layouts differ by attachment type — never hardcode `/kaggle/input/...` paths in scripts:**
  - Dataset: `/kaggle/input/datasets/<owner>/<slug>/...`
  - Self kernel-source (sodacan ← sodacan): `/kaggle/input/sodacan/...`
  - Cross-kernel source (other kernel ← sodacan): `/kaggle/input/notebooks/<owner>/<slug>/...`
  Auto-resolve by walking `/kaggle/input` and matching a path suffix (see `resolve_data_dir` in `scripts/kaggle_job.py`, checkpoint resolution in `scripts/eval_loss_by_position.py`, `RESUME_FROM` detection in `scripts/run_scaling_kaggle.py`).
- **Cross-session resume:** `/kaggle/working` is ephemeral — a new kernel version does **not** see the previous version's checkpoints unless attached via `kernel_sources: ["rfenwick/sodacan"]` in `kernel-metadata.json` plus `RESUME_FROM` in the job config (`run_scaling_kaggle.py` copies `ckpt.pt`/`best.pt`/`train_log.jsonl`/`summary.json`). Caveat: `train.py`'s cosine LR schedule is relative to `--max_steps`, so resuming with a larger `MAX_STEPS` jumps the LR back up mid-cosine (observed at step 1000→1100).
- **Recreating `/tmp/sodacan`:** `/tmp` gets cleaned. Recreate `sodacan.ipynb` + `kernel-metadata.json` (metadata must keep `dataset_sources` and `kernel_sources: ["rfenwick/sodacan"]`). Notebook cells need an `id` field each (nbformat minor ≥5 validation) — copy a valid structure from repo notebook `notebooke10dc3828d.ipynb` and validate with `nbformat.validate` before pushing; an invalid notebook fails in seconds with a cryptic `ValidationError`.
- **Output downloads are huge** (~2–3 GB checkpoints/arm plus the cloned repo under `/kaggle/working/soda`): `kernels output` can take many minutes and times out into the background. For progress, prefer `kaggle kernels logs rfenwick/sodacan` (fast, streaming JSONL).
- **Kernel-source mounts use the latest COMPLETED VERSION NUMBER, not the most recently finished run — and pinned versions are not honored.** Pushing v36 (queued) while v35 was RUNNING meant v35 completed later at 19:23, but the CPU sibling kernel mounted v36 (higher version number) instead of v35's `/results/memv3_mh`; `kernel_sources: ["rfenwick/sodacan/35"]` passed CLI validation but still mounted the wrong/partial tree (CPU v7/v8 both failed in 41 s with `FileNotFoundError` / only `soda/` present). Checkpoints from an older version can still be downloaded via `kaggle kernels output rfenwick/sodacan/35 -p DIR --file-pattern '.*memv3_mh/mem/best\.pt$'` (~2.1 GB, ~4 min). Workaround for evals: download `best.pt` locally and run `PYTHONPATH=src python3 scripts/eval_loss_by_position.py ... --device mps --data_dir data/smoke` (system `/usr/bin/python3` has torch 2.8.0+MPS; the Poetry venv python currently fails on import torch). Avoid overlapping versions where the older finishes after a newer one if you need its output mount later; preserve/copy outputs before pushing a higher version if they must be mounted.
- **Keep per-arm stdout visible live.** When launching parallel trainings from a `command` job, do **not** redirect each arm's stdout only to a file (`> log 2>&1 &`) — kernel logs then show nothing until the final `tail`, so RUNNING/QUEUED is all you can see for hours and early failures (e.g. OOM at first backward) are invisible until the end. Tee through the kernel stdout with an arm prefix, e.g. `python3 scripts/train.py ... 2>&1 | tee <log> | sed -u 's/^/[a1] /'` (background pipelines are fine), so `kernels logs` streams step/val lines and tracebacks live.
- **Size microbatch before adding branches.** Baseline mem at bs2×ga8/ctx2048 already sits within ~0.5 GB of the 14.6 GB T4 limit (first-backward logits grad alone is 786 MiB at bs2). Added branches (local64 +16.8M params, prefix-attention +8.4M, larger assoc state) OOM at bs2. Rule: fp32 training static ≈ 16 bytes/param (weights+grads+AdamW m/v) plus branch activations — recompute headroom for every config change, default to **bs1×ga16** (same effective batch) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for ablations with new branches, and confirm the first backward passes before assuming a long run is healthy.

## Scaling pilot status (Dec 2026)
- **mem-v3 ADOPTED @2000 (v27):** `pna` + qkv/value-norm + unit count → LM **5.1183** vs transformer **4.4359** (gap 0.68; down from 1.51 for v1). **block_readout first cut (v28) = rejected:** val 5.2023 (worse than 5.1183); loss-by-position shows 16–256 slope unmoved (16–64 5.235→5.250, 64–256 5.139→5.117, 256–2048 worse) and v29 capability gates FAIL (MQAR8 0.55 vs 0.98, all seeds <0.9; counting seed4 0.874). See `docs/256k_capacity_roadmap.md` §2–3, `results/loss_by_position/memv3_br_summary.json`, `results/block_readout_suite_probe.json`. **v30 resume 2000→2600** (`results/memv3_br_2600/`): mem best 5.0534 (@2300), transformer 4.2161 (@2500); both improved with more tokens but gap widened 0.767→0.837; block_readout still rejected. **v31+v34 multi-head assoc suite COMPLETE** (`results/multihead_suite_probe.json`): state 64, 4×16 heads (`mem_count_unit_h4`) vs 1×64 (`mem_count_unit`), 5000 steps, seeds 0–3. v31 seeds 0/1: MQAR8 **0.9948** (0.9896, 1.0) vs **0.8359** (0.9677, 0.7042); counting N32/N128 1.0 both, N256 0.9521 (seed1 0.9042) vs 1.0. v34 seeds 2/3: MQAR8 **0.9906, 0.7542** (h4) vs **0.2615, 0.2615** (h1), MQAR4 h4 1.0, 0.999 vs h1 0.280, 0.280; cN256 h4 0.975, 0.374 vs h1 0.999, 0.718. 4-seed means: MQAR8 0.9336 vs 0.5487, MQAR4 0.9997 vs 0.6396, N256 0.8133 vs 0.9292 (counting N256 seed-sensitive). Per-head width ~16 governs recall; counting N256 not improved. **K-channel node first cut implemented** (`node_channels=K`: K leaf vectors, per-channel merge/prefix fold, content attention over O(K log N) block channels; token/prefix channel means ×√K init-scale fix; decode-equivalent tests in `tests/test_node_channels.py`; suite arms `mem_count_unit_h4_k{2,4,8}`). **v36 K-channel gates COMPLETE** (`results/kchannel_suite_probe.json`, seeds 0/1, 5000 steps): K=2 cN32/128 1.0, cN256 0.8693, MQAR4 0.9995, MQAR8 0.9781; K=4 cN256 **0.9896**, MQAR4 1.0, MQAR8 0.9516; K=8 collapses (MQAR4 0.6406, MQAR8 0.1323). Baseline K=1 (h4 seeds 0/1): cN256 0.9521, MQAR4 1.0, MQAR8 0.9948. K=2/4 preserve gates (K=4 best counting), do not improve recall; reject K=8. **v37 queued/running**: d512/ctx2048 mem-only K=2 and K=4 pair (1400 steps, `results/memv3_kch/k{2,4}`) via `NODE_CHANNELS_PAIR=2,4` in `run_scaling_kaggle.py`, compare loss-by-position vs v35 K=1. **v33 LM smoke** (`results/multihead_lm_smoke/`): d512 n16 ctx256 300 steps bs8 seed 0: `4×16` best val **6.8519** vs `1×64` **7.0614** (better at every eval 100/200/300; same params 283.89M, wall 585 vs 581 s). Kernel v33 status ERROR afterwards because preserving the 9.4GB memv3_br checkpoints filled `/kaggle/working` (nbconvert failed; training exited 0 and results were downloadable). **v35 d512/ctx2048 multi-head validation COMPLETE** (`results/memv3_mh.json`): state 64 = 4×16, pna+qk/value-norm+unit count, bs1×ga16, max_steps=1400 cosine, 45.9M tokens. mem **5.3596** @1400 (23558 s, 191,563,008 params); transformer control **4.7677** @1400 (20240 s, 189,653,760 params). Early curve modestly ahead of v27 (mem @100 6.8619 vs 7.0826, @300 6.1245 vs 6.1469) but v35 max_steps=1400 vs v27's 2000 schedule and transformer control is also 0.188 worse @1400 (v27 tr 4.58), so relative gap is essentially unchanged (0.592 vs v27 0.607 @1400). No clear LM-level win from 4×16 over state-16 single-head. **v35 loss-by-position COMPLETE** (`results/loss_by_position/memv3_mh_summary.json`, local MPS eval on data/smoke; CPU v7/v8 could not mount v35 output — see pitfall above): mem 5.448 vs transformer 4.840 (gap 0.608) vs v27 5.143 vs 4.476 (gap 0.667). Relative bucket gaps (mem−tr): 16–64 +0.52 (v27 +0.51), 64–256 +0.55 (v27 +0.62), 256–1024 +0.60 (v27 +0.65), 1024–2048 +0.63 (v27 +0.71); 1–4/4–16 regress vs v27. So 4×16 modestly narrows long-context relative gap but leaves the 16–256 plateau gap ~0.52–0.55 and is worse in absolute terms at 1400 steps (schedule confound: transformer control also ~0.36 worse locally than v27). Not a clear LM win; do not promote 4×16 over mem-v3 state-16 on this evidence. **v37 K-channel LM validation COMPLETE** (`results/memv3_kch.json`, logs `results/memv3_kch/k2/`, kernel `rfenwick/sodacan` COMPLETE): K=4 OOM at first backward (tried +394 MiB; 14.41 GiB in use — does not fit T4). K=2 finished 1400 steps: best val **5.3378** @1400 (208,348,416 params; 45.9M tokens; wall 36,456 s; 1258 tok/s) vs v35 K=1 **5.3596** @1400 (191.56M; 23,558 s; ~1947 tok/s) and v35 transformer control **4.7677**. K=2 is marginally better than K=1 after step 400 (−0.01 to −0.024 nats; −0.0218 @1400) but 1.55× wall/step and +8.8% params; not a cost-normalized LM win (gap to transformer 0.570 vs 0.592). Fits v36 gates (K=2 preserves, K=4 best counting); no more Kaggle GPU runs planned. `kaggle_job.json` is currently the CPU v35 loss-by-position eval command; never change it while a kernel is QUEUED (push supersedes QUEUED; queued kernel pulls main at start). User has Lambda credits and wants to start proper training on the correct model + comparators soon, so Kaggle runs are validation only.
- **Config that fits T4×2 (14.6 GB/GPU):** `BATCH_SIZE=1`, `GRAD_ACCUM=16` (added Dec 2026) is the safe default with added branches; bs2×ga8 fit only the v1 baseline. `CTX=2048`, fp32. BS16 and BS4 OOM — BS4 dies allocating the `B·T·V` logits in `F.cross_entropy`. Mem (202.6M) ~1550 tok/s, transformer (189.7M) ~2005 tok/s (~35 vs ~27 min per 100 steps).
- **Results @2000 steps (~65M tok/arm, bs2×ga8):** mem (`gt` d512 n16, assoc state 16 global, `sum_rmsnorm`, leaf/gate hidden 1024) best val **6.63**; transformer (`b1` d768 n16 h12) best val **4.66**. Mem grad norms are volatile (0.3–143, clipped at 1.0 in 13/20 evals) vs transformer steady 0.35–0.66.
- **Working diagnosis (unconfirmed):** mem's context pathway is the bottleneck (state=16 carried unchanged from the d128 suite → rank-16 readout at d512; whole prefix compressed to one vector/layer; no exact local attention), compounded by unnormalized prefix-sum readout instability. Suite counting lesson: `mem_norm` (0.69) and `mem_hybrid` (0.39) counting@N256 vs `mem_count_unit` (1.00) — **do not normalize away the raw sum readout**; proposed mem-v2 = state 64 + unit count register + readout √ds scaling/small-init `o_proj` + prefix attention, validated against counting probes before long runs.
- **Loss-by-position eval:** `scripts/eval_loss_by_position.py` (generalized to scaling configs; auto-resolves checkpoints). Run it via the CPU sibling kernel to avoid the GPU queue (both models @ctx2048 took ~12 min total on CPU). **Verdict (Dec 2026, v8 ckpts @2000 steps; `results/loss_by_position/summary.json`):** gap opens by pos 4–16 (1.26) and saturates ~1.94; mem plateaus after ~16 tokens of context (6.67 @16–64 → 6.60 @1024–2048, +0.17 from longer context) while the transformer keeps improving to ~64 tokens (4.74). Mem's failure is **short/medium-context utilization** (prefix/tree pathway, no exact local attention), not specifically long-context scaling — prioritize local-attention/prefix-attention/state ablations accordingly.
- **Length extrapolation (beyond trained ctx) is NOT established for the LM** — do not assume "Fenwick blocks generalize" for the trained model. What is exact at any length is only the additive-monoid registers (`M`, `z`, `c`); `sum_rmsnorm` merge is explicitly **not** associative (`docs/fenwick_language_model.md` §2.3). Probe evidence: selection extrapolation trained ≤256 → tested 8192 holds for *convex* (~0.76 flat) but degrades for `sum_rmsnorm` (0.99@1024 → 0.30–0.46@8192, `results/normalized_sum_selection.json`); additive counting is length-robust only under *cycled/varied* training lengths; MQAR needs short→long curriculum (`docs/fenwick_language_model.md` §5.2). **Scaling-checkpoint beyond-ctx eval (Dec 2026, v28 best @ctx2048, `results/loss_by_position/memv3_br_beyond_ctx_summary.json`):** no extrapolation gain — mem out-of-range 2048–4096 5.26 / 2048–8192 5.35 vs in-range ~5.17–5.24 (+~0.05→+0.25); transformer 2048–4096 4.79 / 2048–8192 5.12 vs in-range ~4.43–4.58 (+~0.25→+0.75); transformer degrades faster beyond train ctx so the gap narrows (~0.6→~0.1–0.2) but stays ahead at every bucket; neither improves with >2048 ctx. Single-seed, ctx8192 only 6 windows (short buckets noisy).

## Long-context redesign (Dec 27 2026) — active
- **Goal reframed:** scoreboard is cost-normalised long-context quality vs linear-attention/SSM peers (not 2K loss vs a softmax transformer). See `docs/long_context_redesign.md` for the diagnosis, switches, arm matrix, math and Stage 0–3 plan.
- **User-approved architecture:** keep Fenwick/monoid machinery + exact `c` register + decode-equivalence tests; add (1) overlapping sliding-window attention with RoPE for short range, (2) rebuilt associative memory as the long-range pathway (~8 heads x 64 dims = `state = d_model` at d512, per-head fixed recency decay, chunkwise form), (3) `tree_context=False` ablation of the tree, (4) shift compute from per-token MLPs toward context mixing.
- **New config switches** (`src/gtcausal/config.py`, all opt-in, legacy path remains default): `associative_mem_decay`, `associative_mem_decay_half_life_min/max` (default 64/4096), `associative_mem_chunk_size` (0 = legacy prefix sum, >0 = chunkwise; **decay requires chunk_size > 0**), `tree_context` (False zeroes prefix context `P`; tree params/shapes preserved), `sliding_attn_window` (0 = off), `sliding_attn_heads` (8).
- **Implementation:** `associative_memory.py` chunked+decay path (`_chunked_prefix`, `_combine`, `init_state/readout_state/push_state`; no inverse powers of lam; extra ones-column carries z; `c` never decayed); `local_attention.py::SlidingWindowAttention` (chunked-overlap forward, O(T*W) memory; `step` with KV cache trimmed to W-1); `model.py`/`decode.py` wiring; `scripts/train.py` + `eval_loss_by_position.py` flags (`--no-tree_context`, decay/chunk/sliding flags); `decay_rate` excluded from AdamW weight decay.
- **Tests:** `tests/test_context_pathways.py` (49 tests: chunkwise == legacy without decay, decayed chunkwise == naive recurrence, half-life init, dense-reference sliding window + locality, decode==parallel for every switch combo, tree-off shape equality). Full suite = 304 passed (incl. `tests/test_linear_attention.py`).
- **Arm launcher:** `scripts/run_arm.py` maps arm names -> train.py flags; arms: `memv3`, `tree_only`, `mem_only_small`, `mem_only_large`, `tree_mem_large`, `sliding_mem_large`, `sliding_tree_mem_large`, `sliding_mem_small`, `sliding_transformer`, `gla_512`, `transformer_512`, `transformer_768`. `--arm all --smoke` locally verified every arm; full runs planned on Lambda (d512/n16/ctx2048/2 seeds/~1B tokens/arm), not Kaggle.
- **Local env reminder:** system `python3` (`/Applications/Xcode.../python3`, torch 2.8.0+MPS) is the working Python; run tests with `PYTHONPATH=src python3 -m pytest -q`.
- **Stage 0 harness COMPLETE:** streaming chunked prefill with cross-chunk state carry: `AssociativeMemory.forward_chunk`, `SlidingWindowAttention.forward_chunk`, `TreeMixerLayer.forward_chunk` / `GTCausalLM.forward_chunk` (tree-off GT arms), `TransformerLM.forward_chunk` (b1/b2), `LinearAttentionLM.forward_chunk` (GLA b3); dynamic RoPE beyond precompute; exact parity tests including > `max_train_len`. `scripts/eval_long_context.py` (chunked long-doc eval, position buckets, `--docs` GPT-2 text/code or `val.bin`). `scripts/cost_report.py` (params breakdown, analytic FLOPs/token, decode state bytes per arm, all arms). `scripts/build_long_docs.py` builds git-ignored `data/long_docs/` (8 Gutenberg books 11k–849k GPT-2 tokens + 5 repo code docs 25k–63k tokens) for long-doc eval. GLA baseline b3 (`src/baselines/linear_attention.py`, arm `gla_512`, 2.1 MB d512/n16 decode state) wired into train/run_arm/eval/cost. v37 K=2 archived (`results/memv3_kch.json`). Next: Stage 1 arm-matrix runs on Lambda.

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
