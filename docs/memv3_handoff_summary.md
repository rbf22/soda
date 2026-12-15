# Handoff summary — mem-v3 candidate (pna + memory QKV-norm + unit count register)

**Audience:** any agent/model continuing this work. **Date:** 2026-12-15.
**Repo:** `github.com/rbf22/soda` (`main`). **Canonical docs:** `docs/fenwick_language_model.md`
(theory/evidence), `docs/scaling_ablation_review.md` (Phases A–E + v24), `docs/kaggle_agent_instructions.md`
(Kaggle ops), `docs/qk_norm_escape_frontier.md` (this campaign's design doc).
**Pending at writing:** sodacan **v27** LM confirmation run (see §8) — check `kernels status` first.

---

## 1. TL;DR — the candidate solution

```
gate_form = pna                                   # unbounded convex/sum/max channel thirds
associative_mem_state = 16, mode = global
associative_mem_qk_norm = True                    # RMSNorm(q), RMSNorm(k) inside the memory ONLY
associative_mem_value_norm = True                 # RMSNorm(v) inside the memory ONLY (the key fix)
associative_mem_count = True, count_mode = "unit", count_readout = "saturating"
```

Rationale in one line: **keep the tree merge unbounded (LM + tree-sum counting), bound only the
associative memory's Q/K/V (recall), and carry counting in the exact unit register `c`
(counting)** — three mechanisms, three jobs, instead of one RMSNorm compromising all of them.

**Status:** MQAR + counting gates **pass** at the definitive 4-seed suite protocol (v26);
LM confirmation @2000 steps is **v27, in flight**. If v27 val < 6.235, mem-v3 supersedes
mem-v2 (`pna_rms`) as adopted.

## 2. The original problem (180M scaling pilot, matched params)

| arm | config | best val @1000 | best val @2000 |
|---|---|---:|---:|
| mem v1 | `gt` d512 n16, assoc16 global, `sum_rmsnorm` | 6.834 | 6.629 |
| transformer | `b1` d768 n16 h12 | 5.212 | 4.661 |
| mem-v2 (`pna_rms`, v24) | same mem but `pna_rms` | 6.615 (mean, 2 seeds) | **6.235** |

Diagnosis (loss-by-position + grad norms): mem's context pathway was the bottleneck — single
pooled prefix vector/layer, rank-16 assoc readout inherited from d128, no exact local retrieval,
plus unnormalized `qᵀM` readout instability (grad norms 0.3–143 vs transformer 0.35–0.66).
Effective context ≈16 tokens; failure is short/medium-context utilization, not long-context.

## 3. Phases A–E recap (detail: `docs/scaling_ablation_review.md`)

300-step screens (bs1×ga16, seed0; v1 ref 7.318@300, transformer ref 5.996@300):

- `local64`: 6.910 ✓ alone; redundant on PNA (no stacking, B1 6.658@300).
- prefix attention: 7.384 ✗ wash.
- assoc state 16→64 bundle: 7.554 ✗ hurts (too quiet to wake in 300 steps); raw state64 also hurts.
- **PNA merge** (⅓ convex / ⅓ sum / ⅓ max, unbounded): **6.628@300, 5.653@1000** — gap to
  transformer 1.62→0.44; counting best-ever 0.9997; **but MQAR collapses 0.976→0.419**.
- `pna_rms` (+RMSNorm-after-merge): LM surrenders ~0.96 (6.62@1000), **MQAR restored 0.994**,
  counting 0.986 → adopted as mem-v2; v24 @2000 = **6.235** (−0.39 vs v1).
- `pna_sumnorm` (norm sum-slice only): ≈`pna_rms` LM — selective bounding fails.
- `pna_sum` (⅙/⅔/⅙ unbounded): LM retained (6.600@300) but MQAR 0.559, seed-unstable — rejected.

**Frontier before this campaign:** plain `pna` = best LM + counting, no recall ·
`pna_rms` = mid LM, counting+recall ✓ · `sum_rmsnorm` = worst LM, counting+recall ✓.

## 4. Mechanism (why the frontier existed)

Plain PNA's sum/max channels are unbounded; the magnitude flows into the residual stream and
then into the associative memory's `k/q/v` projections. `M = Σ kᵢvᵢᵀ` becomes dominated by the
most-recent (largest-‖v‖) terms, and `qᵀM` grows ~O(N). `pna_rms` fixes recall by bounding
*every merge* — but that also deletes the raw sum magnitude the token-output MLP/LM head/counting
want. The coupling is representational, not fundamental: the memory needs *content*; the tree
pathway wants *magnitude*. Decouple them.

**Empirical correction 1:** Q/K-norm alone does nothing for MQAR (0.427 vs baseline 0.417).
The corruption is the **value** magnitude. Bounding values (directly, or indirectly via
input-norm 0.968) is what restores recall.

**Empirical correction 2:** bounding values degrades the memory's linear-attention counting
pathway `Σ(qᵀkᵢ)vᵢ` (count 0.926 local / 0.806 Kaggle vs 0.999 unbounded). Counting needs the
exact register `c` (never normalized inside) as the third component.

**Empirical correction 3:** *learned*-softplus `c` is seed-unstable for MQAR on CUDA
(seed=1 plateau, train loss 1.52 vs ~1.37 successes; 4-seed MQAR 0.783). The **unit** register
(no learned `c_proj`, saturating readout) is stable: seed=1 converges to 1.373.

## 5. Evidence tables

### 5.1 MQAR (suite protocol: d128/n4/state16, train L=10 → eval L=18, 8 pairs)

| variant | MQAR8 | source |
|---|---:|---|
| `pna` baseline | 0.417 @1500 · 0.419 @5000 | local screen · suite |
| `pna` + qk_norm only | 0.427 | local @1500 |
| `pna` + input_norm only | 0.414 | local @1500 |
| `pna` + qkv_norm | 0.998 @1500 · 0.990 @2000 | local |
| `pna` + qkv_norm + learned `c` | 0.9927 @2000 (local) · **0.7833 @5000 (v25)** | local · Kaggle |
| **`pna` + qkv_norm + unit `c`** | **0.9823 @5000, seeds {0,1,4,5}** | **Kaggle v26** |
| `pna_rms` (control) | 0.987 @1500 · 0.9943 @5000 | local · suite v20 |

### 5.2 Counting (suite protocol: cycled-N train → eval N256)

| variant | count N256 | source |
|---|---:|---|
| `pna` baseline | 0.999 @5000 (local, reproduces suite 0.9997) | local |
| `pna` + qkv_norm | 0.926 @5000 local · 0.8057 @5000 Kaggle v25 | both |
| `pna` + qkv_norm + learned `c` | 0.9995 @5000 local · 0.9919 Kaggle v25 | both |
| **`pna` + qkv_norm + unit `c`** | **0.9995 @5000, seeds {0,1,4,5}** | **Kaggle v26** |
| `pna_rms` | 0.9859 @5000 | suite v20 |

Note: a 2000-step counting run (baseline 0.884) is **undertrained — do not cite it**; 5000 steps
is the gate protocol. Local 2-seed MPS screens also missed CUDA seed failures (v25) — **trust
the Kaggle 4-seed numbers over local screens** for adoption decisions.

### 5.3 Kaggle v25 failure anatomy (why "convergence lottery")

- `mem_count` seed=1 MQAR: genuine plateau (loss 1.52 from step ~1000; successes ~1.37).
- `mem` counting GPU0 (seeds 0,1) 0.613 vs GPU1 (2,3) 0.998: train losses identical (~2.78)
  for all — answer token is 1/~130 of loss mass, so counting failure is an *extrapolation-basin*
  lottery invisible in train loss.
- Suite harness uses constant LR, **no grad clipping** (unlike `train.py`: cosine + clip 1.0 +
  `--max_grad_norm_skip 50`). Unbounded tree pathway + constant LR = rougher landscape than
  bounded merges (which were 4/4-seed stable).

### 5.4 LM smokes (300-step cosine, `data/smoke`, fp32 MPS)

| config | plain `pna` | `pna`+qkv_norm | Δ |
|---|---:|---:|---:|
| d128/n4/ctx256 | 6.986 | 7.313 | +0.33 (small-scale artifact; memory is ⅛ width) |
| d512/n16/ctx256 | 7.268 | **6.946** | **−0.32** (scaling width; memory 1/32 width, unbounded readout ≈ noise) |

Unit `c` adds one readout column (~0 params; `o_proj` width +1) — not expected to move LM.

### 5.5 Claim bar (from handoff)

Beat `pna_rms` (6.235@2000, MQAR 0.994, count 0.986) with **MQAR ≥0.9, count ≥0.98, LM < 6.235**.
→ MQAR ✓ (0.9823), count ✓ (0.9995), LM ⏳ v27.

## 6. Code changes (all default-off / backward-compatible)

| file | change |
|---|---|
| `src/gtcausal/config.py` | `associative_mem_{qk,value,input}_norm` flags |
| `src/gtcausal/associative_memory.py` | `_project()` helper; RMSNorm modules for q/k/v/input |
| `src/gtcausal/model.py` | pass flags into `AssociativeMemory` |
| `src/gtcausal/decode.py` | mirror normalization in decode path (parallel≡decode preserved, err ~1e-7) |
| `scripts/train.py` | `--associative_mem_{qk,value,input}_norm` |
| `scripts/run_scaling_kaggle.py` | env `ASSOC_{QK,VALUE,INPUT}_NORM` (+ existing `ASSOC_COUNT*`) |
| `scripts/flm_suite.py` | env norm flags in `make()`; new `mem_count` arm (learned `c`) |
| `scripts/run_flm_kaggle.py` | forwards `assoc_{qk,value,input}_norm` into suite env + run_params |
| `scripts/flm_kaggle_config.json` | currently: suite-probe config (see git history for v25/v26 variants) |
| `scripts/kaggle_job.json` | currently: **v27 scaling_pilot job** (see §8) |
| `scripts/probe_qk_norm.py` | local suite-protocol MQAR/counting screen (incremental JSON writes) |
| `tests/test_associative_memory.py` | qk_norm decode-parity (4 params) + bound-norm test |

Key commits: `246190d` (candidate+plumbing), `ab379ea` (mem_count arm), `99dbf13` (local gates),
`3ff9cfc` (v25 archive), `82668dd` (v26 config), `6722d6b` (v26 archive).

## 7. Kaggle operations — hard-won lessons (read before submitting)

1. **Auth: `KGAT_` API tokens need Kaggle CLI ≥1.8.** The old CLI (1.7.4.5, Python 3.9 user
   site) returns 401 on valid tokens — PyPI caps py39 at 1.7.4.5. **Working CLI:**
   `/tmp/kaggle-venv/bin/kaggle` (1.8.4, Python 3.12 venv; recreate with
   `/opt/homebrew/bin/python3.12 -m venv /tmp/kaggle-venv && pip install "kaggle>=1.8,<2" six`
   — 1.8.4 has a missing-`six` bug). The old binary `~/Library/Python/3.9/bin/kaggle` was
   **removed** (deliberately, 2026-12-15). `poetry run kaggle` is broken (dyld `python@3.14`).
2. **Pre-flight:** `kernels status rfenwick/sodacan` must be COMPLETE/free (max 2 batch GPU
   sessions; pushing supersedes queued versions — don't spam). Quota API figure is advisory
   (reported 53,904s used vs 21,600s allowed, refresh 2026-12-19, yet pushes ran fine) — **a
   successful push is the real test**.
3. **No `kernels logs` in CLI 1.8.4** (docs assumed it). Use `kernels status` polling while
   running; on COMPLETE use `kernels output -p <dir>` (suite probes ≈6 MB; scaling pilot
   checkpoints are GBs — prefer logs/README numbers from stdout files where possible).
   v25/v26 outputs live in `/tmp/out25`, `/tmp/out26` (ephemeral — re-download if needed;
   sodacan keeps only the latest version's output).
4. **Kernel dir** `/tmp/sodacan/{sodacan.ipynb, kernel-metadata.json}` (paired T4×2 default,
   NO `machine_shape`; `dataset_sources=[rfenwick/soda-1b-finewebedu]`,
   `kernel_sources=[rfenwick/sodacan]`). Notebook cells need `id` fields (nbformat 4.5).
   Full detail: `docs/kaggle_agent_instructions.md` + `AGENTS.md`.
5. **Job engine:** edit `scripts/kaggle_job.json` → commit → push `main` → `kernels push`.
   Suite probes used `job=command` → `python3 scripts/run_flm_kaggle.py` (~65 min);
   LM runs use `job=scaling_pilot` (mem GPU0 + transformer GPU1, ~8.5h @2000 steps).
6. **Memory:** fp32 static ≈16 B/param; new branches → bs1×ga16 + expandable segments.
   Suite probes (d128) are tiny — no OOM risk. LM run keeps `--max_grad_norm_skip 50`.
7. **QUEUED for hours is normal** (v25 queued ~0.5h, ran 65 min; Phase D once waited ~17h).
   Long LM runs: `ckpt.pt` overwritten every eval (100 steps) — resume across versions via
   `kernel_sources` + `RESUME_FROM` (caveat: cosine LR is relative to `MAX_STEPS`).
8. **Shell lesson:** never pipe long jobs through `tail` (buffers until EOF; a timeout SIGTERM
   lost a 4h local counting run with zero output). Prefer direct streaming + incremental writes.

## 8. Pending: v27 LM confirmation (submitted 2026-12-15)

`scripts/kaggle_job.json`:
```json
{ "job": "scaling_pilot", "scaling_pilot": {
    "DATA_DIR": "/kaggle/input/datasets/rfenwick/soda-1b-finewebedu",
    "OUT_DIR": "/kaggle/working/results/memv3_pna_qkv_unit",
    "MAX_STEPS": "2000", "BATCH_SIZE": "1", "GRAD_ACCUM": "16", "DTYPE": "float32",
    "RESUME": "0", "GATE_FORM": "pna", "ASSOC_STATE": "16",
    "ASSOC_QK_NORM": "1", "ASSOC_VALUE_NORM": "1", "ASSOC_COUNT": "1",
    "ASSOC_COUNT_MODE": "unit", "ASSOC_COUNT_READOUT": "saturating",
    "MAX_GRAD_NORM_SKIP": "50" } }
```
Expected: mem val ≈ plain `pna` trajectory (5.65@1000 reference) → **success = best val < 6.235**.
Transformer GPU1 arm is the control (v24: 4.4394@2000).

**On COMPLETE:** pull output (or `train_log.jsonl`/`summary.json` from the mem arm), archive to
`results/memv3_2000.json`, update `docs/scaling_ablation_review.md` §9 + §5.5 frontier table and
this doc's §5.5, then decide adoption (mem-v3 vs mem-v2). Also worth running afterwards:
loss-by-position on the memv3 ckpt (`scripts/eval_loss_by_position.py`, CPU sibling kernel
`rfenwick/sodacan-cpu-eval` with `enable_gpu:false` — no GPU queue).

## 9. Open questions after v27

1. **16–256-token retrieval gap** (~1.0 val remains vs transformer even for plain `pna`;
   loss-by-position slope unchanged by PNA/qkv_norm — plateau after ~16 tokens persists).
   Levers: varied-length (cycled-ctx) training, better prefix readout. `local64`/prefix-attn/
   state-64 already ruled out as quick fixes.
2. **Beyond-train-ctx extrapolation** (@4096/8192) still untested for scaling ckpts; probe
   evidence: additive merges degrade (selection 0.99@1024 → 0.30@8192 for `sum_rmsnorm`).
   Test before any long-context claim — only `M/z/c` registers are exact at any length.
3. **Suite protocol blindness:** suite averages seeds per GPU-pair and logs no per-seed acc —
   bimodal failures hide inside means. Patch `flm_suite.py` to log per-seed rows if rerunning.
4. **Count-register choice for LM:** unit/saturating was chosen for suite stability; learned
   `log1p` `c` was better locally at 2000 steps but unstable on CUDA. If v27 LM disappoints,
   this knob (not the merge) is the first thing to revisit.
5. **Scale:** all gates are d128/n4 synthetic; LM claim is 180M/65M-token. Confirm at 1B-token
   scale (`article/scaling_proposal.md`) before locking `gate_form` for the 1B design.

## 10. Result-file index

| file | contents |
|---|---|
| `results/pna_qkv_norm_mqar_screen.json` | local MQAR screen @1500 (value-norm discovery) |
| `results/probe_qk_norm_counting_5000.json` | local counting @5000 (learned-c 0.9995) |
| `results/probe_qk_norm_mqar_count.json` | local MQAR @2000 learned-c (0.9927) |
| `results/pna_qkv_norm_suite_probe.json` | **Kaggle v25** (learned-c seed-unstable) |
| `results/pna_qkv_norm_unit_suite_probe.json` | **Kaggle v26 PASS** (unit-c gates) |
| `results/memv2_2000.json` | v24 `pna_rms` LM confirmation (6.235) |
| `results/phase{B,C,D}.json`, `screenE.json` | Phases B–E LM screens |
| `results/flm_suite_final.json` | original 9-arm suite (`sum_rmsnorm` refs) |
| `results/loss_by_position/` | position curves (v1, transformer, plain-pna C1) |
| `docs/qk_norm_escape_frontier.md` | full design doc for this campaign |
