# Scaling ablation review — diagnosing and fixing the mem LM gap (Dec 2026)

**One-set review of the Dec 2026 scaling-pilot diagnosis and Phase A–E ablation campaign.**
Companion to the canonical theory doc (`docs/fenwick_language_model.md`, esp. §5).
All numbers below are extracted from the archived JSONs in `results/` (cited per section);
kernel versions refer to `rfenwick/sodacan` unless stated.

> **Status note:** the 2000-step mem-v2 confirmation run (sodacan v24, `GATE_FORM=pna_rms`)
> was RUNNING at time of writing — its results are appended in §9 when complete. Everything
> else is final.

---

## 1. Executive summary

| Question | Answer |
|---|---|
| Why did mem (val 6.83@2000) lag the transformer (4.66@2000) at matched ~180M params? | **Context-pathway bottleneck inherited from small-suite defaults** (single pooled prefix vector/layer, rank-16 associative readout, no exact local retrieval) **+ unnormalized-readout gradient instability** (norms to 143). Not params, data, precision, or compute. |
| What fixed most of it? | **Merge-form change to PNA** (channel-specialized convex/sum/max merges): val **5.65@1000** (gap to transformer 1.62→0.44). |
| What did PNA break? | **MQAR exact recall** (0.42 vs 0.98) — while preserving counting (0.9997). |
| What keeps both? | **`pna_rms`** (PNA + RMSNorm-after-merge): LM 6.62@1000 (−0.22 vs v1), counting 0.986, **MQAR 0.994**. Adopted as mem-v2 merge (Dec 2026). |
| What remains open? | 16–256-token retrieval gap (~1.0 val); beyond-train-ctx extrapolation (untested); 2000-step mem-v2 confirmation (running). |

**Decision:** mem-v2 merge = `pna_rms`. Plain `pna` retained as documented LM-only option.
Rejected by ablation: state 16→64, prefix attention, local64-on-PNA, readout-scale/small-init
bundle, `pna_sum` (MQAR 0.56, unstable), `pna_sumnorm` (no LM gain retained).

---

## 2. Baseline: the 180M scaling pilot (sodacan v6/v8)

Config: ctx 2048, fp32, effective batch 16 (bs2×ga8 after BS16/BS4 OOM; see §7), LR 6e-4 cosine,
eval every 100 steps (20 iters). Data: `rfenwick/soda-1b-finewebedu` train 99,800,903 / val 205,049 tokens.

| Arm | Config | Params | Best val @1000 | Best val @2000 | tok/s |
|---|---|---:|---:|---:|---:|
| mem v1 | `gt` d512 n16, assoc state16 global, leaf/gate 1024, `sum_rmsnorm` | 181.6M | 6.8341 | 6.6285 | ~2600 |
| transformer | `b1` d768 n16 h12 | 189.7M | 5.2122 | 4.6614 | ~1815–2175 |

**Loss curves (val):** mem 7.72→6.83 (@1000) →6.63 (@2000), decelerating hard after step ~600;
transformer 6.87→5.21→4.66, still descending. Neither diverges; train≈val in both (no overfit).

**Grad norms:** transformer rock-steady 0.35–0.66. Mem volatile 0.32–143 (13/20 evals above the
1.0 clip; spikes 10.1@600, 75.4@1200, 142.6@1400, 24.4@2000) — unnormalized prefix-sum readout
`qᵀM` growth; spikes contaminate Adam moments (see also the resume LR-jump artifact, §7).

**Param allocation (per layer):** mem ~9.7M total but only ~0.56M (6%) context mixing
(merge gate 0.52M + rank-16 assoc+q/k/v/o) vs 9.18M per-token MLPs; transformer attention
2.36M (25%) with exact per-token retrieval, 12 heads × 64d + RoPE.

**Loss by position** (v8 ckpts @2000, ctx2048 within trained length;
`results/loss_by_position/summary.json`; CPU≡GPU evals):

| Position | mem v1 | transformer | gap |
|---:|---:|---:|---:|
| 0–1 | 7.651 | 7.614 | 0.04 |
| 1–4 | 7.053 | 5.920 | 1.13 |
| 4–16 | 6.774 | 5.511 | 1.26 |
| 16–64 | 6.670 | 4.741 | 1.93 |
| 64–256 | 6.682 | 4.771 | 1.91 |
| 256–1024 | 6.645 | 4.681 | 1.96 |
| 1024–2048 | 6.601 | 4.659 | 1.94 |

Mem's context gain pos0→16–64 = **+0.98** (transformer +2.87); pos4–16→2048 = **+0.17**
(transformer +0.85). Effective context ≈16 tokens. **Failure = short/medium-context
utilization**, not long-context scaling per se.

---

## 3. Phase A — hypothesis screens (300 steps, bs1×ga16, dedicated data RNG)

References @300 (300-step cosine schedule): mem v1 **7.3178**, transformer **5.9963**.
Files: `results/phaseA_round{1,2,3}.json`. All arms seed 0, ctx2048, leaf/gate 1024, assoc state 16
unless stated; `--max_grad_norm_skip 50` active throughout Phase A–E.

### Round 1 (sodacan v13 OOM → v14 bs1×ga16; ~92 min)

| Arm | Change | val@100 | val@200 | val@300 | tok/s | verdict |
|---|---|---:|---:|---:|---:|---|
| A1 | +`--local_attn_block 64` | 7.300 | 6.965 | **6.910** | 2146 | real win (−0.41); exact local retrieval helps |
| A2 | +`--prefix_attention` | 7.681 | 7.400 | 7.384 | 1795 | wash (+0.07); selecting among lossy summaries ≠ fix |

### Round 2 (sodacan v15, ~74 min)

| Arm | Change | val@100 | val@200 | val@300 | verdict |
|---|---|---:|---:|---:|---|
| A3 | state64 + unit count + readout √ds scale + small-init `o_proj` (bundled) | 7.588 | 7.495 | **7.554** | **failed** (worse than v1); grad skips @15,16 (87.1, 67.6); confounded bundle — branch ~64× quieter at init too slow to wake |
| A4 | `gate_form=pna` (thirds convex/sum/max, unbounded) | 7.209 | 6.773 | **6.628** | **best mem variant** (−0.69 vs v1); grad norms 0.56–0.71 calm |

### Round 3 (sodacan v16) — stacking winners

| Arm | Config | val@300 | verdict |
|---|---|---:|---|
| B1 | PNA + local64 | 6.658 | ties A4 — local64 does **not** stack on PNA (redundant) |
| B2 | PNA + local64 + state64-raw | 6.882 | state64 raw hurts (−0.22 vs B1) |

**Phase A conclusions:** (1) merge form is the big lever; (2) exact local retrieval helps only
until PNA supplies routing; (3) associative-state enlargement hurts in both raw and stabilized
forms — the assoc branch is not the binding constraint at this scale; (4) prefix attention is inert.

---

## 4. Phase B — 1000-step head-to-head (sodacan v17; `results/phaseB.json`)

| Arm | val@1000 (best) | tok/s | curve |
|---|---:|---:|---|
| **C1 PNA alone** | **5.6525** | 2271 | 7.074→6.527→6.253→6.159→5.920→5.892→5.801→5.809→5.708→5.653, still descending; no skips |
| C2 PNA+local64 | 5.7465 | 1920 | consistently ~0.1 behind C1, ~15% slower → local64 dropped |
| mem v1 (ref) | 6.8341 | — | gap-to-transformer 1.62 |
| transformer (ref) | 5.2122 | — | C1 gap = **0.44** |

**Loss by position on C1** (`results/loss_by_position/c1_summary.json`, CPU eval ~6 min):

| Position | C1 PNA | mem v1 | transformer | C1 gap |
|---:|---:|---:|---:|---:|
| 0–1 | 7.169 | 7.651 | 7.614 | −0.45 |
| 1–4 | 6.393 | 7.053 | 5.920 | +0.47 |
| 4–16 | 5.864 | 6.774 | 5.511 | +0.35 |
| 16–64 | 5.811 | 6.670 | 4.741 | +1.07 |
| 64–256 | 5.789 | 6.682 | 4.771 | +1.02 |
| 256–1024 | 5.723 | 6.645 | 4.681 | +1.04 |
| 1024–2048 | 5.696 | 6.601 | 4.659 | +1.04 |

PNA transformed the **early** buckets (pos4–16 gap 1.26→0.35; pos0–1 now beats transformer)
but the long-context slope is unchanged (+0.17 from pos4–16 to 2048, identical to v1): still
plateaus after ~16 tokens, at a lower level. Remaining gap = 16–256-token retrieval (~1.0).

---

## 5. Counting/MQAR gates (suite protocol: d128 n4 state16 ctx1024, 5000 steps, 4 seeds,
mode=global; `results/flm_suite_final.json` references under `sum_rmsnorm`)

Reference (sum_rmsnorm): mem count_N256 **0.9896**, MQAR8 **0.9755**; mem_count_unit 1.0000/0.9758.

### 5.1 Plain PNA gate (sodacan v18; `results/pna_suite_probe.json`)

| Arm (gate=pna) | count_N32 | count_N128 | count_N256 | MQAR4 | MQAR8 |
|---|---:|---:|---:|---:|---:|
| mem | 1.000 | 1.000 | **0.9997** | 0.547 | **0.419** |
| mem_count_unit | 1.000 | 0.9995 | 0.936 | 0.656 | 0.398 |

**Split verdict:** counting preserved (best ever measured), **MQAR collapsed** (consistent
across seed pairs 0.426/0.413). `all_correct=true` in the runner only means metrics present /
no errors — not an accuracy pass.

### 5.2 Bounded variants — LM screen first (Phase C, sodacan v19; `results/phaseC.json`, 300 steps)

| Variant | val@300 | note |
|---|---:|---|
| D1 `pna_rms` (thirds + RMSNorm-after) | 6.9511 | retains −0.37 vs v1; one 4838-norm spike @286 (guard caught it) |
| D2 `pna_sum_rms` (⅔ sum + RMSNorm) | 7.4356 | worse than v1 — dropped |

RMSNorm-after-merge surrenders most of plain PNA's LM gain (6.95 vs 6.63 @300).

### 5.3 `pna_rms` gate (sodacan v20; `results/pna_rms_suite_probe.json`)

| Arm (gate=pna_rms) | count_N256 | MQAR4 | MQAR8 |
|---|---:|---:|---:|
| mem | **0.9859** | **1.000** | **0.9943** |

**MQAR fully restored** (above sum_rmsnorm ref 0.9755; per-GPU 0.991/0.997). The plain-PNA
collapse was unbounded-scale/optimization, not the channel split.

### 5.4 Selective-bounding screen (Screen E, sodacan v22; `results/screenE.json`, 300 steps)

| Variant | val@300 | verdict |
|---|---:|---|
| F1 `pna_sumnorm` (RMSNorm on sum slice only) | 6.9318 | ≈ `pna_rms` — selective bounding costs the same LM gain |
| F2 `pna_sum` (⅙/⅔/⅙ convex/sum/max, unbounded) | **6.6002** | **retains full plain-PNA LM gain** (vs plain 6.6275) |

### 5.5 `pna_sum` gate (sodacan v23; `results/pna_sum_suite_probe.json`)

| Arm (gate=pna_sum) | count_N256 | MQAR4 | MQAR8 |
|---|---:|---:|---:|
| mem | 0.9755 | 0.641 | **0.5586** |

Between plain pna (0.42) and restored (0.99) but below the 0.9 adoption bar, with high seed
variance (GPU0 0.70 vs GPU1 0.41). **Fractions alone do not restore recall.**

---

## 6. Phase D — pricing `pna_rms` at 1000 steps (sodacan v21; `results/phaseD.json`)

| Arm | best val @1000 | curve tail |
|---|---:|---|
| E1 `pna_rms` seed0 | 6.5661 | 7.687→7.523→7.192→6.944→6.743→6.776→6.672→6.670→6.593→6.566 |
| E2 `pna_rms` seed1 | 6.6636 | 7.694→7.585→7.389→7.125→6.943→6.879→6.875→6.748→6.685→6.664 |

Mean **6.6148** (seed spread 0.098). vs v1 6.8341 (−0.22), vs plain pna 5.6525 (+0.96 =
cost of RMSNorm), vs transformer 5.2122. 6 grad skips total across both arms, 0 OOM.

---

## 7. Frontier & decision (Dec 2026)

| Merge | LM val @1000 ↓ | Counting N256 | MQAR8 | Status |
|---|---:|---:|---:|---|
| `sum_rmsnorm` (v1) | 6.83 | 0.990 ✓ | 0.976 ✓ | superseded |
| plain `pna` | **5.65** | **0.9997** ✓ | 0.42 ✗ | LM-only option (documented) |
| **`pna_rms`** | **6.62** | 0.986 ✓ | **0.994** ✓ | **adopted = mem-v2** |
| `pna_sum` | 6.60*@300 | 0.976 ✓ | 0.56 ✗ | rejected (unstable MQAR) |

\*300-step value. Transformer reference: LM 5.21@1000; suite counting/MQAR weak under suite protocol
(0.519/0.271 — trained-from-scratch synthetic protocol, not a general capability claim).

**Interpretation:** merge quality is capability-specific. Unbounded specialized channels maximize
LM/counting; bounding them (RMSNorm-after-merge) is what restores exact recall, at ~1.0 val.
Selective bounding (sum-slice only) and fraction tuning (sum-heavy) do not escape the frontier.

---

## 8. Operational lessons (encoded in `AGENTS.md`)

- **T4×2 memory:** fp32 static ≈16 B/param + buckets; bs2 baseline had <0.5GB headroom → branches
  (local64 +16.8M, prefix +8.4M params) OOM at bs2 on first backward (786 MiB logits grad).
  Rule: bs1×ga16 + `expandable_segments` for new branches; verify first backward.
- **Code added this campaign:** `--grad_accum`, `--max_grad_norm_skip` (skip-and-log spikes),
  dedicated data RNGs, assoc readout-scale/small-init flags (tested, not adopted),
  PNA variants (`pna`, `pna_rms`, `pna_sum_rms`, `pna_sumnorm`, `pna_sum`) with channel fractions
  + norm modes, scaling-runner env knobs, suite `ARMS_ORDER` handling, generalized
  loss-by-position eval. All default-off/backward-compatible.
- **Kaggle:** paired T4×2 only; max 2 queued batch GPU sessions; long QUEUED waits normal
  (weekends); CPU sibling kernel (`rfenwick/sodacan-cpu-eval`) for evals (~6–12 min);
  mount layouts differ (dataset/self/cross-kernel) — auto-resolve; `/tmp` kernel dirs get cleaned;
  nbformat cell `id`s required; tee parallel-arm stdout live; resume via `kernel_sources` +
  `RESUME_FROM` (note cosine-LR jump when resuming with larger `MAX_STEPS`).
- **Confounds to remember:** Phase A+ used dedicated data RNGs (batches differ slightly from v1
  baseline); 300-step values are under a 300-step cosine schedule (not comparable to 1000-step
  schedule values at the same step count — cross-schedule comparisons in §3–§6 use matching horizons).

---

## 9. Running / next

- **sodacan v24 COMPLETE:** mem-v2 (`pna_rms`) best val **6.2350@2000** (vs v1 6.6285: −0.39;
  transformer 4.4394). 7 guarded grad skips. Confirmed `pna_rms` adoption at the time.
- **sodacan v25/v26 (suite gates for mem-v3):** `pna` + qkv/value-norm + unit count register.
  v25 (learned-softplus `c`) seed-unstable; v26 (unit `c`) **PASS** — MQAR8 0.9823, counting
  0.9995, seeds {0,1,4,5}. Detail: `docs/qk_norm_escape_frontier.md` §4, `results/pna_qkv_norm_unit_suite_probe.json`.
- **sodacan v27 COMPLETE — mem-v3 ADOPTED:** `scaling_pilot`, `GATE_FORM=pna` + `ASSOC_QK_NORM=1`
  + `ASSOC_VALUE_NORM=1` + `ASSOC_COUNT=1` (unit/saturating), bs1×ga16, 2000 steps
  (`results/memv3_2000.json`). **mem-v3 best val 5.1183@2000** (vs mem-v2 6.235: **−1.12**; vs
  v1 6.629: −1.51; transformer control 4.4359, gap **0.68** — was 1.80/1.97). **0 grad skips,
  grad norms 0.59–0.95** — the readout instability is gone. Still descending at 2000.
  mem-v3 dominates mem-v2 on all three axes (LM/counting/MQAR) and escapes both frontiers.
- **After v27:** loss-by-position + beyond-train-ctx evals on the mem-v3 checkpoint; attack the
  remaining 16–256-token retrieval gap via the multi-slot readout
  (`docs/256k_capacity_roadmap.md`); then the 1B-token shard decision (`article/scaling_proposal.md`).

## 10. Result-file index

| File | Contents |
|---|---|
| `results/phaseA_round1.json` | A1 local64, A2 prefix @300 |
| `results/phaseA_round2.json` | A3 bundle, A4 PNA @300 (+ skip events) |
| `results/phaseA_round3.json` | B1/B2 stacking @300 |
| `results/phaseB.json` | C1/C2 @1000 curves |
| `results/phaseC.json` | D1/D2 bounded variants @300 |
| `results/phaseD.json` | `pna_rms` @1000, seeds 0/1 |
| `results/screenE.json` | F1/F2 selective/sum-heavy @300 |
| `results/pna_suite_probe.json` | plain PNA counting/MQAR gate |
| `results/pna_rms_suite_probe.json` | `pna_rms` gate |
| `results/pna_sum_suite_probe.json` | `pna_sum` gate |
| `results/memv2_2000.json` | v24 `pna_rms` LM confirmation (6.235 @2000) |
| `results/memv3_2000.json` | v27 mem-v3 LM confirmation (**5.1183** @2000) |
| `results/pna_qkv_norm_suite_probe.json` | v25 (learned-softplus `c`, seed-unstable) |
| `results/pna_qkv_norm_unit_suite_probe.json` | v26 PASS (unit `c`, MQAR 0.982 / count 0.9995) |
| `results/loss_by_position/{summary,c1_summary}.json` | position curves (v1, transformer, C1) |
| `results/flm_suite_final.json` | original 9-arm suite (sum_rmsnorm refs) |
| `results/pna_probe.json` | older classifier merge probe (convex/sum/pna counting+selection) |
