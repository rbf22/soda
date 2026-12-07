# Scaling SODA: a ~180M intermediate run (proposal)

**Status: proposal — nothing here has been run yet.** Written 2026-12-02.
Every *measured* number cites the log file it came from; every *proposed* number is
marked as a proposal; every *computed* number shows the arithmetic so you can redo it.
Companion document: [`flm_article.md`](flm_article.md) (what is already proven),
[`../docs/fenwick_language_model.md`](../docs/fenwick_language_model.md) (the eventual 1B plan).

![The scaling ladder](figures/fig12-scaling-roadmap.svg)
*Figure 12. The ladder. The bottom two rungs are logged results; the top two are
plans. This document is about rung 3.*

---

## 1. Why an intermediate step

The 1B plan in `docs/fenwick_language_model.md` needs ~20B tokens and roughly 9 days on an A100
(compute estimate from `docs/fenwick_language_model.md`, at 50% MFU — see §5 for what MFU means).
That is a large bet to place on a model architecture that has so far only been
trained at 5.9M–10.4M parameters.

The obvious fix: take one step in the middle. Train a model ~17× larger than our
biggest logged run, on ~1B tokens instead of 20B, and spend a few days instead of a
few weeks. If that run behaves, it de-risks the 1B run. If it does not, we find out
cheaply.

Concretely, this proposal recommends **one main arm plus a matched transformer
control**, so the question we are really asking is:

> At ~180M parameters and 1B tokens of the same data, does the tree model match a
> transformer of the same size — and do the memory probes (MQAR, counting) stay
> solved at a scale where the small runs showed a clear gap?

## 2. What we already know (all logged)

| fact | number | source |
|---|---|---|
| smoke run: `fenwick` vs `global` wall time | 422.1 s vs 354.9 s (global 1.19× faster) | `results/smoke_gt_assoc_fenwick/summary.json`, `results/smoke_gt_assoc_global/summary.json` |
| smoke run: best val loss, both modes | 6.76366 vs 6.76366 (tie) | same two files |
| smoke run size | 5,933,088 params, d=96, n=2, ctx 256, 600 steps | same two files |
| 4-seed suite, MQAR-8 (mem arm vs transformer) | 0.976 vs 0.271 | `results/flm_suite_final.json` (finalized merged; also `results/flm_suite.json`) |
| 4-seed suite, counting N=256 (mem arm vs transformer) | 0.990 vs 0.519 | `results/flm_suite_final.json` |
| 4-seed suite config | d=128, n=4, ctx 1024, 5000 steps, `mode=global`, 2×T4 | `results/flm_suite_final.json` → `run_params` |
| gate form: `sum_rmsnorm` vs plain-sum baseline | 6.7738±0.0475 vs 6.8177±0.0102 (4 seeds) | `results/seed_sweep_summary.json` |
| throughput anchor (MPS, d=128 n=4, T=2048) | 6,516 tok/s fwd+bwd | `results/efficiency.json` |
| time scales ~linearly in sequence length (tree) | slope 1.021±0.039 for T≥1024 | `results/efficiency_largeT_slopes.json` |
| token preparation rate (measured) | 7,800,254 tokens in 251.1 s ≈ 31,064 tok/s | `data/smoke_prep.log` |

The gap in the two probe rows is the reason to keep going: at ~10M parameters the
matrix-memory tree arm essentially solves MQAR-8 and counting-256 while a
same-size transformer does not (`results/flm_suite.json`). We want to know whether
that survives at 17× the parameters.

## 3. The recipe (proposed)

One command, one config, two arms (tree + transformer control):

| knob | tree arm (main) | transformer control | where the choice comes from |
|---|---|---|---|
| `--model` | `gt` | `b1` (baseline transformer) | `scripts/train.py` |
| `--d_model` | 512 | 768 | matched parameter counts, §7 |
| `--n_layers` | 16 | 16 | matched parameter counts, §7 |
| `--ctx` | 2048 | 2048 | matches the linear-in-T regime (`results/efficiency_largeT_slopes.json`) |
| `--gate_form` | `sum_rmsnorm` (as run in the Dec 2026 pilot) | — | **Inherited FLM suite/smoke default — NOT selected for scaling.** The scaling decision was the `mem` arm (below), not the merge form; the merge choice at LM scale is **undecided** (`docs/fenwick_language_model.md` shortlist: convex/sum/`sum_rmsnorm`/tanh/hybrid). The small-scale seed sweep (6.7738±0.0475 vs plain sum 6.8177±0.0102, `results/seed_sweep_summary.json`) does not select a merge at scale. |
| `--associative_mem_state` | 16 | — | same as the 4-seed suite (`results/flm_suite.json` → `run_params`) |
| `--associative_mem_mode` | `global` | — | measured faster, mathematically equivalent (`flm_article.md` §6–§7) |
| `--leaf_mlp_hidden`, `--gate_mlp_hidden` | 1024 (=2·d) | — | depth reinvestment: shrink the 4d readouts to 2d (`docs/fenwick_language_model.md`) |

**Why `mem` (not `mem_count_unit`):** in the finalized 4-seed suite (`results/flm_suite_final.json`), `mem_count_unit` was statistically indistinguishable from `mem` (count_N256 1.0000 vs 0.9896, MQAR8 0.9758 vs 0.9755 — noise-level at n=4 seeds), while adding mechanism. We scale the simpler `mem` arm. `mem+local64` remains a documented follow-up (best MQAR8 0.996 but N256 0.816 and ~15% more wall time in the same suite).
| `--batch_size` | 16 (32,768 tok/step) | 16 | proposal; default in `scripts/train.py` is 16 |
| `--max_steps` | 30,517 (≈1.0B tokens) | same | computed: 1e9 / 32,768 = 30,517 |
| `--lr` | 6e-4 | 6e-4 | default in `scripts/train.py`, unchanged at this size |
| `--dtype` | `float32` (fp16 on T4 risks NaN — see `scripts/train.py:144`) | same | existing convention |
| data | 1B-token shard (val 200k) | same | `scripts/prepare_data.py --max_tokens 1e9` |

**Second stage (same recipe, more data):** extend the shard to ~3.6B tokens
(≈20 tokens/parameter, the ratio `docs/fenwick_language_model.md` uses for the 1B run) and
continue to 219,727 steps. Stage 1 alone is enough for the go/no-go decision in §6;
stage 2 is the "does the probe gap persist with more data" check.

Two action items before launch (both are launch-script issues, not code changes):

1. `scripts/run_1b.sh:23` passes `--gate_form sum`. Do **not** "fix" this to
   `sum_rmsnorm` on the basis of the small-scale seed sweep: no merge form was
   selected for scale (the scaling pilot inherited the suite's `sum_rmsnorm`
   default; the decision taken was the `mem` arm). The merge form is an open
   comparison (convex/sum/`sum_rmsnorm`/tanh/hybrid, `docs/fenwick_language_model.md`) to be
   decided by pilot-scale ablations before any 1B run.
2. `scripts/train_flm.sh:26` still defaults `MEM_MODE=fenwick`. The corrected mode
   story (`flm_article.md` §6–§7) says new runs should use `global`.

## 4. Data plan

- Corpus: FineWeb-Edu or SlimPajama slice via `scripts/prepare_data.py`, same
  pipeline as `data/smoke` (7,800,254 train + 205,049 val tokens,
  `data/smoke_prep.log`).
- Preparation is cheap but not free: measured rate ≈31,064 tok/s
  (7,800,254 / 251.1 s, `data/smoke_prep.log`). Computed from that log:
  1B tokens ≈ 8.9 hours, 3.6B tokens ≈ 32 hours on the same machine. The rate will
  vary with the corpus — treat these as order-of-magnitude.
- The smoke shard (7.8M tokens) is **not** enough for this run; it is 0.8% of stage 1.

## 5. Compute plan (estimates, not measurements)

**FLOPs** — the standard transformer estimate is 6·N·D (6 multiply-adds per
parameter per token; `docs/fenwick_language_model.md` "Compute estimate"). For the main arm,
N = 181.6M (computed, §7):

- stage 1: 6 × 181.6M × 1.0B ≈ **1.09e18 FLOPs**
- stage 2: 6 × 181.6M × 3.6B ≈ **3.92e18 FLOPs**

**Wall time** (computed from the two lines above; these are peak-derived guesses,
not measurements):

| hardware | effective rate (assumption) | stage 1 | stage 2 |
|---|---|---|---|
| T4, fp32 | ~3.2 TFLOPS (≈40% of 8.1 TFLOPS peak) | ~3.9 days | ~14 days |
| T4, fp16 tensor cores | ~26 TFLOPS (≈40% of 65 TFLOPS peak) | ~11.6 h | ~42 h |
| A100, bf16 | ~156 TFLOPS (≈50% of 312 TFLOPS peak, the `docs/fenwick_language_model.md` assumption) | ~1.9 h | ~7.0 h |

**Then double it.** The tree's attention path costs ~78d² per token vs the
transformer's 32d² at ctx 2048, so `docs/fenwick_language_model.md` and `scripts/run_1b.sh:9-11`
budget ~2× the transformer time. Realistic stage-2 wall time: **~1–2 days on A100,
~3.5 days on T4 (fp16), ~4 weeks on T4 (fp32)**.

**What MFU means** (first-year version): peak FLOPS is the number printed on the
box; MFU (model FLOPs utilization) is the fraction of it your model actually
achieves. 50% MFU is a healthy, optimistic-but-normal assumption for a large
transformer on an A100; 40% on a T4 is similar in spirit.

**Memory** (computed): weights + gradients + AdamW moments = 4 copies × 181.6M ×
4 bytes ≈ **2.9 GB** in fp32, plus activations at batch 16 × ctx 2048. That fits a
16 GB T4 with room to spare — but activation memory for the tree path at this batch
size has never been measured, which is exactly what the pilot in §6 is for.

**The honest caveat:** every throughput number we have logged is for d=96–128,
n=2–4 models (`results/efficiency.json`, `results/smoke_gt_assoc_*/train_log.jsonl`).
Nobody knows the tok/s of a d=512, n=16 tree model on any machine we own. The
table above is arithmetic, not experience.

## 6. What we run, and the decision rule

**Step 0 — pilot (a few hours, throwaway):** 500–1000 steps of the exact main-arm
config. Goals: (a) measure real tok/s and peak VRAM; (b) confirm the loss curve is
smooth in fp32; (c) replace the guesses in §5 with measurements; (d) record
**speed metrics as first-class outputs**: train tok/s, step time, eval latency,
peak VRAM, and (if feasible) a small decode-throughput/latency micro-benchmark
so "speed of inference" is measured, not inferred. **Logging/checkpoints:** write
`train_log.jsonl` continuously (flushed), save an overwriting `ckpt.pt` on every
eval interval for crash recovery, and keep `best.pt` on val-loss improvement;
tee stdout to a persistent log file in the output dir. Go/no-go: if the measured
stage-2 wall time is unacceptable (say >2 weeks on available hardware) or VRAM
does not fit, shrink to the 142.6M arm (§7) and re-pilot.

**Step 1 — 1B tokens, both arms (tree + transformer control), same seed, same
data.** Decision rule:

- **GO** if the tree arm's val loss is within ~0.02 nats of the transformer control
  (the gap we live with in the seed sweep is ±0.048, `results/seed_sweep_summary.json`)
  *and* the probe battery (MQAR-4/8, counting N=32/128/256 — the same probes as
  `results/flm_suite_final.json`) still shows the tree arm ahead on MQAR-8.
- **NO-GO** (stop and diagnose before touching the 1B plan) if the tree arm is
  clearly worse on val loss, diverges, or the probe advantage disappears.
- **Required artifacts:** val-loss curve, probe results, and speed report
  (tok/s, step time, peak VRAM, decode micro-benchmark) for both arms.

**Step 2 — extend to 3.6B tokens** (only after GO): re-run the probes, confirm the
gap does not close with more data, then this recipe becomes the template for the 1B
run in `docs/fenwick_language_model.md` (with `d_model 1024, n_layers 24`, ~983M params).

## 7. Parameter counts (computed, not logged)

Counts below come from instantiating the model classes and summing `numel()` —
no training run. Reproduce with:

```python
PYTHONPATH=src python3 -c "
from gtcausal import GTCausalConfig, GTCausalLM
from baselines import TransformerLM
cfg = GTCausalConfig(vocab_size=50304, d_model=512, n_layers=16,
                     gate_form='sum_rmsnorm', associative_mem_state=16,
                     associative_mem_mode='global',
                     leaf_mlp_hidden=1024, gate_mlp_hidden=1024)
print(sum(p.numel() for p in GTCausalLM(cfg).parameters())/1e6, 'M')"
```

| arm | d | n | readout | params (computed) |
|---|---|---|---|---|
| **main tree arm** | 512 | 16 | 2d | **181.6M** |
| smaller tree | 512 | 12 | 2d | 142.6M |
| wider tree | 640 | 12 | 2d | 214.7M |
| deeper tree | 512 | 24 | 2d | 259.5M |
| larger tree | 768 | 12 | 2d | 301.2M |
| main arm with the 4d readout default | 512 | 16 | 4d | 273.9M |
| main arm, memory off (tree only) | 512 | 16 | 2d | 181.1M |
| main arm + local64 hybrid | 512 | 16 | 2d | 198.4M |
| **transformer control** | 768 | 16 | — | **189.7M** (5% above main) |
| transformer control, closer match | 640 | 16 | — | 137.1M |

Why 2d readouts: at 4d (the `scripts/train.py` default) the readout MLPs alone push
the same shape to 273.9M — a 50% parameter tax on the part of the model that is
least interesting to scale first. `docs/fenwick_language_model.md` makes the same trade for the
1B run (shrink readouts 4d→2d, reinvest in depth).

## 8. Risks and open questions

1. **Throughput is unmeasured at this size** (§5). The pilot exists for this.
2. **fp16 NaNs** are a known Kaggle issue — hence the `float32` default
   (`scripts/train.py:144`), which is also why the T4 fp32 row in §5 is pessimistic.
3. **Batch/lr at 182M:** lr 6e-4, batch 16×2048 are defaults we have not validated
   above 10M params. The pilot's loss curve is the check.
4. **Launch scripts disagree with the corrected story** — `run_1b.sh` gate form and
   `train_flm.sh` mode default (§3 action items).
5. **Data prep is ~9–32 h** for stage 1–2 (§4); start it before, not during.
6. **2× tree overhead** is a design-doc estimate, never measured at d=512; the
   pilot measures it.

## 9. What this unlocks

If the decision rule in §6 says GO, we have (a) a measured throughput/VRAM profile
at 182M, (b) evidence the probe advantage survives 17× more parameters, and (c) a
launch script that is already correct. That is the 1B run in
`docs/fenwick_language_model.md` — ~983M parameters, ~20B tokens, ~9 days on A100 at 50% MFU
(`docs/fenwick_language_model.md`) — with most of the surprises already spent.

---

*Proposal written 2026-12-02. Measured claims cite files under `results/` and
`data/`; computed claims show their arithmetic; everything else is explicitly a
proposal. See [`flm_article.md`](flm_article.md) for what has actually been run.*
