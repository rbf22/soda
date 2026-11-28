# SODA — GTFormer-style tree-mixer as an LLM attention replacement: report

**Status: draft (all local MPS/CPU scope complete).** Every number below comes from
a logged run in `results/`; nothing is fabricated.

## Summary

SODA tests whether GTFormer-style tree message passing (balanced binary-tree
contraction + Fenwick prefix broadcast) is a viable replacement for attention in an
autoregressive LM. Plan: `gtformer_causal_implementation_spec.md` (Rev 3).

**Environment:** Apple M2 (MPS, 24 GB, no CUDA). Scope agreed with user: M1 (causal
model + tests) + smoke LM + Phase 0 stress tests + efficiency profiling. Tier A/B
pretraining is deferred.

**Bottom line (so far):** the causal tree-mixer *works* (correct, causal, decodes
equivalently, trains to the same small-scale LM loss as a Transformer++), and it
scales better with context length than dense attention (crossover ~T=1k–2k). But
Phase 0 shows the convex merge is fundamentally a *distribution/selection* primitive
— it cannot compute counts or sums — which is the architecture's most likely weakness
for in-context reasoning. Efficiency and recall at larger scale remain to be tested on
a GPU.

## Decision gates

| Gate | Verdict | Evidence |
|---|---|---|
| **G0** causality (blocking) | ✅ **PASS** | `test_causality`, `test_decode_equivalence`, `test_fenwick_decomposition` + 5 more all pass (15/15). |
| **G−1** synthetic stress (informational) | ✅ recorded | See §2. The tree handles selection length-robustly but cannot compute counts/sums (C3 confirmed). |
| **G1** quality (before Tier C) | ⏸ deferred | Smoke: GT ties B1/B2 at 5–6M params (6.46 val loss). Real G1 needs Tier A/B on a GPU. |
| **G2** recall | ⏸ not run | MQAR/passkey not yet run (small-scale version is the next planned experiment). |
| **G3** efficiency | ✅ preliminary | Tree overtakes dense attention at T≈1k–2k (2.9× at T=2048, ~45× at T=4096); fwd-only scaling slope 1.49 vs 2.32; only model not OOM at T=8192. See §4. |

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

## 2. Phase 0 — synthetic stress tests (informational, G−1)

Clean-room sequence classifier (convex tree vs non-convex tree vs Transformer) on
`select` / `select_d` (S1 distractors) / `count` / `sum` / `majority`. Full numbers
in `results/synthetic_stress.json` and `results/resolve.json`.

### 2.1 Core comparison (2,000 steps, N_train=64 → eval 64/1024)

| Model | select@64 | select@1024 | count@64 | count@1024 | majority@1024 |
|---|---|---|---|---|---|
| tree_convex (Form A) | 1.00 | **1.00** | 1.00 | **0.25** | 1.00 |
| tree_concat (non-convex) | 0.25 | 0.25 | 0.25 | 0.25 | — |
| transformer (mean-pool) | 1.00 | 0.50 | 1.00 | 0.25 | — |

(chance = 0.25 for 4-class, 0.50 for majority)

### 2.2 Resolution of the five follow-up questions

**Q1 — is the count collapse tree-specific? No.** All four Transformer readouts
(mean / sum / CLS / attention) trained at fixed N=64 fail count@N256 at chance
(0.25), and their *selection* degrades at N=1024 (0.42–0.73). The count collapse is a
shared length-generalization failure, not specific to the tree. The tree's selection
is actually *more* length-robust (1.00 at N=1024 vs 0.42–0.73 for the Transformers).

**Q2 — does cycled-N training (paper-style) fix count? Partially, not fully.**
Training the convex tree with N cycled {32,64,128,256}: count reaches 0.69–0.73
in-range and ~0.50 out-of-range; `sum` is ~0.70 everywhere. The tree can partially
encode the aggregate but never learns to count/sum reliably, even in-range.

**Q3 — is the non-convex failure fundamental? Not clearly.** `concat_mlp` solves
`select` perfectly (1.00) at lr = 3e-3, but stays at chance at 3e-4 and below. The
failure is (at least partly) an optimization/learning-rate issue, not a hard
representational limit — an important caveat to the paper's "Unbounded collapses".

**Q4 — does the count collapse depend on the signal encoding? Yes, decisively.**
When the K signals use *distinct* IDs, the convex tree counts at **0.99 @ N=256**
(nearly perfect), while a sum-pool Transformer fails (0.25). The convex merge can
represent *which token types are present* (the empirical distribution) but not the
*multiplicity of a repeated type*, because the convex constraint normalizes a count
into a proportion (K/N).

**Q5 — mechanism (confusion matrix).** At N=256 the tree's count predictions collapse
K=1,2,3 → all "1": it can tell *presence* (K=0 vs K>0) but not *amount*, because the
K/N weight is too compressed. At N=64 the same model counts perfectly.

### 2.3 Phase 0 conclusion (C3, refined)

The convex merge is a **length-normalized distribution encoder**: it routes and
selects token types robustly across lengths, but encodes *counts and sums only as
proportions* (K/N), so it cannot compute multiplicities. This is consistent with the
paper's Prop. 1 (root ∈ convex hull) and sharpens concern C3. The practical upshot
for an LM: the tree can do "which facts are present" but struggles with "how many /
how much" — a real limitation for in-context reasoning, though its length-robust
selection is a genuine strength.

## 3. M2 — smoke LM

Trained on a FineWeb-Edu slice (7.8M train / 205k val tokens, GPT-2 BPE padded to
50,304), ctx 256, AdamW lr 6e-4, ~4.9M tokens seen, fp32 on MPS. Seed 0.

| Model | Params | Val loss | tok/s | wall |
|---|---|---|---|---|
| **GT** (tree-mixer, Form A, no expander) | 5.92M | **6.463** | 6.8k | 720s |
| B1 (Transformer++, RoPE/SwiGLU/SDPA) | 5.12M | 6.470 | 6.6k | 745s |
| B2 (sliding-window 128) | 5.12M | 6.464 | 6.3k | 774s |

Uniform-baseline loss = ln(50304) ≈ 10.83.

**Result:** the tree-mixer reaches the *same* val loss as Transformer++ and
sliding-window at 5–6M params, with no NaNs and smooth loss decrease. Samples are
word-structured but incoherent (expected at this scale). Caveats: GT has ~15% more
params (the GPT-2 vocab table dominates), so the tie is slightly flattering; a
param-matched, larger-scale comparison is deferred to Tier A/B (needs a GPU).

This clears the M2 smoke criteria but is **not** a G1 decision (G1 needs Tier B).

## 4. Efficiency (W4, preliminary)

Training throughput (fwd+bwd tok/s) vs T, d_model=128, n_layers=4, batch=2, fp32,
MPS. Full data in `results/efficiency.json`.

| T | GT tree-mixer | B1 Transformer++ | B2 sliding-window 128 |
|---|---|---|---|
| 128 | 2.9k | **6.9k** | **7.9k** |
| 256 | 4.6k | **8.8k** | **9.0k** |
| 512 | 5.8k | **8.3k** | 7.9k |
| 1024 | 6.1k | 6.1k | 4.1k |
| 2048 | **6.5k** | 2.3k | 3.3k |
| 4096 | **3.3k** | 0.07k | 0.6k |
| 8192 | **0.46k** | OOM | OOM |

**Fitted fwd-only scaling (log ms/sequence vs log T):**
| Model | slope | interpretation |
|---|---|---|
| GT tree-mixer | **1.49** | sub-quadratic, ≈ O(T·log T) |
| B1 Transformer++ | 2.32 | ≈ O(T²) |
| B2 sliding-window | 2.05 | ≈ O(T²) — *artifact*, see below |

**Findings:**

1. **Crossover at T ≈ 1024–2048.** The Transformer wins at short context (attention
   is hardware-optimized), but the tree overtakes it at T≈1024 and is ~2.9× faster at
   T=2048, ~45× at T=4096.
2. **The tree is the only model that survives T=8192.** B1 and B2 OOM at T=8192 (the
   O(T²) attention scores + masks), while the tree still runs (0.46k tok/s, memory-bound
   on 24 GB shared MPS memory — a hardware artifact, not an algorithmic limit).
3. **B2's quadratic slope is an implementation artifact.** My sliding-window uses a
   full `[T,T]` additive mask, so SDPA still computes all T² scores (masking doesn't
   reduce compute). A proper block-sparse window (FlashAttention-style) would be
   ~O(T·W) and should beat the tree at all T — so do **not** read B2 as a fair
   "local attention is quadratic" result.

Caveats: single batch size, fp32, MPS (not A100), no `torch.compile`; the crossover T
will shift right on CUDA with FlashAttention. A rigorous G3 needs the §7.4 harness at
d_model=768 and T up to 128k on CUDA.

## 5. What was NOT run

- Tier A/B pretraining (no CUDA GPU).
- B3 (Mamba-2) / B4 (Gated DeltaNet) — CUDA-only.
- `torch.compile` / bf16 (MPS-limited).
- Full paper Table 4 reproduction at N=4M, per-task CIs, ≥5 seeds.
- lm-eval-harness, MQAR, passkey, long-context evals.
- Recall / in-context tests (next planned experiment).
- Decode latency benchmark (KV cache vs Fenwick stack).

## 6. Open questions for the user

1. Can you provide the correct upstream repo URL (the spec's `emfink/GTFormer` 404s)
   if the §3.2 audit is wanted?
2. Do you have remote GPU access for Tier A/B? (Determines whether G1 can be decided.)
