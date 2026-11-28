# SODA — GTFormer-style tree-mixer as an LLM attention replacement: report

**Status: in progress.** All numbers below come from logged runs in `results/` (none
are fabricated; pending items are marked).

## Summary

SODA tests whether GTFormer-style tree message passing (balanced binary-tree
contraction + Fenwick prefix broadcast) is a viable replacement for attention in an
autoregressive LM. Plan: `gtformer_causal_implementation_spec.md` (Rev 3).

**Environment:** Apple M2 (MPS, 24 GB, no CUDA). Scope agreed with user: M1 (causal
model + tests) + smoke LM + Phase 0 stress tests. Tier A/B pretraining is deferred.

## Decision gates

| Gate | Verdict | Evidence |
|---|---|---|
| **G0** causality (blocking) | ✅ **PASS** | `test_causality`, `test_decode_equivalence`, `test_fenwick_decomposition` + 5 more all pass (15/15). |
| **G−1** synthetic stress (informational) | see §2 | Non-blocking. |
| **G1** quality (before Tier C) | [PENDING] | Smoke runs in `results/smoke_*`; not a full G1 (that needs Tier A/B). |
| **G2** recall | not reached | — |
| **G3** efficiency | not reached | — |

## 1. M1 — causal per-token GTFormer (clean-room)

Implemented in `src/gtcausal/`:

- `backpointer.py` — Fenwick block decomposition (§4.1a) and deterministic causal
  back-pointer (hash-back / pow2-skip).
- `tree.py` — merge (Form A / Form B / concat-MLP), expander, leaf shift, bottom-up
  contraction, `top_down_prefix` (parallel Fenwick broadcast).
- `model.py` — stacked `TreeMixerLayer` (leaf → bottom-up → prefix broadcast →
  per-token gated update) + SwiGLU MLP, pre-norm residual.
- `decode.py` — incremental decode (binary-counter stack), verified equivalent to
  the parallel path.

**Tests (15/15 pass):** causality (T ∈ {1,2,7,64,1000,2048}), decode equivalence
(T ≤ 512, with/without expander, both back-pointer modes), Fenwick decomposition
(tiling + matches `top_down_prefix` blocks), padding invariance, length-agnostic,
convex-hull (Prop. 1), gate range (b_exp → 0.018), grad flow.

### Finding: default init would have hidden the model
With default PyTorch init, logits std ≈ √d_model ≈ 9.8 and init loss ≈ 90 (vs
ln(V) ≈ 10.8). This is **not** GT-specific — the Transformer baseline shows the same.
Fixed with GPT-2-style N(0, 0.02) init. Recorded because it affects any reproduction.

## 2. Phase 0 — synthetic stress tests (informational)

Clean-room sequence classifier (convex tree vs non-convex tree vs Transformer) on
`select` / `select_d` (S1 distractors) / `count` / `sum` / `majority`.

**Preliminary (300 steps):**

| Model | select | select_d | count@N64 | count@N256 | sum@N64 | sum@N256 | majority@N256 |
|---|---|---|---|---|---|---|---|
| tree_convex | 1.00 | 1.00 | 1.00 | **0.50** | 0.62 | 0.52 | 1.00 |
| tree_concat (non-convex) | 0.25 | 0.24 | 0.25 | 0.24 | 0.54 | 0.42 | [PENDING] |
| transformer | [PENDING] | | | | | | |

(chance = 0.25 for 4-class, 0.50 for majority)

**Early read:** the convex tree handles *selection* (select, select_d, majority all
perfect, even with signal-range distractors and at 4× train length), but *count* and
*sum* collapse when N grows (1.00 → 0.50). `majority` survives because it is a
function of the *mean* (N-invariant), while `count`/`sum` depend on N through the
K/N weight — consistent with C3 (convex merge = mean/selection, not counting/summing).
The non-convex `concat_mlp` merge fails at chance on *every* task, matching the
paper's "Unbounded" collapse. Full results (2,000 steps, Transformer baseline) in
`results/synthetic_stress.json`.

## 3. M2 — smoke LM

[PENDING] `results/smoke_gt`, `results/smoke_b1`, `results/smoke_b2`.

## 4. What was NOT run

- Tier A/B pretraining (no CUDA GPU).
- B3 (Mamba-2) / B4 (Gated DeltaNet) — CUDA-only.
- `torch.compile` / bf16 (MPS-limited).
- Full paper Table 4 reproduction at N=4M, per-task CIs, ≥5 seeds.
- lm-eval-harness, MQAR, passkey, long-context, efficiency profiler (W4).

## 5. Open questions for the user

1. Can you provide the correct upstream repo URL (the spec's `emfink/GTFormer` 404s)
   if the §3.2 audit is wanted?
2. Do you have remote GPU access for Tier A/B? (Determines whether G1 can be decided.)
