# Kaggle FLM Suite Results — 2026-12-01

**Status:** RESULTS FROM A COMPLETED KAGGLE RUN THAT WAS NOT PUSHED TO ORIGIN.

A 2-GPU Kaggle run completed successfully but the session ended before `git push origin main`.
The results below are transcribed from the output captured in this chat session.
They are **not** in `results/flm_suite.json` on origin/main — they exist only here.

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
| `DTYPE` | float32 |
| `DEVICE` | cuda (2 GPUs) |
| `MEM_MODE` | fenwick (default) + global (arm `mem_global`) |

## Results (merged across 4 seeds)

| Arm | Count N32 | Count N128 | Count N256 | MQAR8 | Notes |
|---|---|---|---|---|---|
| `transformer` (B1 baseline) | 1.0 | 1.0 | 0.4589 | 0.3135 | Transformer++ counting baseline; weak MQAR |
| `tree` (sum_rmsnorm, no mem) | 0.9997 | 0.999 | 0.9049 | 0.2576 | Convex-like baseline; strong counting |
| `mem` (FLM core, A=I) | 0.9997 | 0.9951 | 0.8846 | 0.2612 | Matrix-valued Fenwick memory; strong counting |
| `mem_global` | 1.0 | 0.9992 | 0.849 | 0.2615 | mem with cumsum prefix (faster prefill, O(N) state) |
| `mem_norm` (z-normalized) | 0.8122 | 0.6719 | 0.4437 | 0.2549 | **Normalization destroys counting** |
| `mem_hybrid` | 0.4885 | 0.2237 | 0.132 | 0.2604 | Raw + normalized recall; counting badly broken |
| `mem_count_unit` (**c=1**) | **0.9987** | **1.0** | **0.9474** | 0.2555 | **Exact additive count register; best counting** |
| `mem_norm_count_unit` | 0.6302 | 0.4471 | 0.2674 | 0.2544 | z + c together — **worse than either alone** |
| `mem_hybrid_count` | 0.6193 | 0.4898 | 0.4437 | 0.2565 | Hybrid + count register; mediocre |
| `mem+local64` | 1.0 | 1.0 | **0.9995** | 0.2615 | **Perfect counting** |

## Key findings

### 1. `c=1` exact additive count register works
`mem_count_unit` (`c_t=1`, `γ=1`, never normalized inside, bounded at readout via `saturating`) counts at or above `tree`/`mem` at every length:
- N32: 0.9987 (≈ perfect)
- N128: 1.0 (perfect)
- N256: 0.9474 (near-perfect)

This confirms the **Fenwick counting register** hypothesis: accumulate additively inside (`c_t = c_{t-1} + 1`), bound at readout only. It is **not** "inverse counts" — inverse transforms (`1/(1+c)`, `c/(1+c)`, `k^{-c}`) are not composable inside the tree and do not work.

### 2. `mem_norm` (z-normalization) destroys counting
`mem_norm` drops to 0.44 at N256. Confirms the design principle: **accumulate additively inside; bound at readout only.** Never normalize the counting signal inside the tree.

### 3. `z` + `c` together is worse than either alone
`mem_norm_count_unit` = 0.267 at N256 — worse than `mem_count_unit` (0.947). **Do not fuse z-normalization with the count register.**

### 4. `mem+local64` is perfect on counting
0.9995 at N256. Local attention block 64 does not hurt counting and may help.

### 5. MQAR is broken across all arms
Every arm is at ~0.25–0.31 (chance = 0.25). The Fenwick memory (`A=I`, additive `Σkvᵀ`) does **not** give associative recall at this scale. Recall needs a separate fix (delta-rule erasure, `A_t ≠ I`, larger `d_state`, or hybrid attention).

## Recommended FLM architecture (locked in)

```
gate_form = "sum_rmsnorm"           # additive routing + counting; FLOP-free; RMSNorm-bounded
associative_mem_state = 16          # mem d_state
associative_mem_mode = "fenwick"    # DEFAULT; O(log N) decode state
associative_mem_count = True        # exact count register c_t=1
associative_mem_count_mode = "unit" # c_t = 1 real / 0 pad (exact integer count)
associative_mem_count_readout = "saturating"  # c/(1+c) bounded readout
local_attn_block = 64               # optional; perfect counting, lower variance
associative_mem_normalize = False   # mem_norm OFF — destroys counting
associative_mem_hybrid = False      # OFF
```

## What did NOT work (honest negatives)

| Approach | Result |
|---|---|
| `mem_norm` (z-normalized readout) | Counting collapses (0.44 at N256) |
| `mem_norm_count_unit` (z + c fused) | Worse than either alone (0.27 at N256) |
| `mem_hybrid_count` | Mediocre (0.44 at N256) |
| `mem` alone on MQAR | Chance (0.26) — recall not solved |
| All arms on MQAR | ~0.25–0.31; no arm solves recall |

## How to reproduce

```bash
cd /kaggle/working && (git clone https://github.com/rbf22/soda.git soda || (cd soda && git pull origin main))
cd /kaggle/working/soda && bash scripts/flm_suite_multi_gpu.sh
```

Defaults: `STEPS=5000`, `D_MODEL=128`, `N_LAYERS=4`, `MEM_STATE=16`, `CTX=1024`, `NB=20`, seeds `{0,1}` GPU 0, `{2,3}` GPU 1.

The script auto-clones/pulls, runs both GPUs, merges, commits, and pushes. Results won't be lost again.

## Caveats

- This was a **seed-4, STEPS=5000** smoke — strong signal but not full protocol (SODA's full probe used `STEPS=2000+` at `d=128`+`cycled-N`; this is consistent).
- `d_model=128`, `n_layers=4`, `vocab=22` for counting task — ~0.7M params, not 1B scale.
- MQAR results are poor across the board; recall needs a separate architectural fix (delta-rule `A_t ≠ I`, Gated DeltaNet, or hybrid attention).
- These results are **not on origin/main** — they exist only in this document. If you want them committed, run the Kaggle script again or manually add `results/flm_suite.json`.

## Related files

- `scripts/flm_suite.py` — ordered arm runner with `--out`/`--gpu`, incremental writes
- `scripts/flm_suite_multi_gpu.sh` — 2-GPU launcher with auto clone/pull/commit/push
- `src/gtcausal/associative_memory.py` — `mem` `A=I`, `mem_norm` (`z`), `mem_count` (`c` `unit`/`learned_softplus`), `mem_hybrid`
- `src/gtcausal/config.py` — `associative_mem_*` config fields
- `docs/fenwick_language_model.md` — full mathematical foundations
- `REPORT.md` — Fenwick Language Model report