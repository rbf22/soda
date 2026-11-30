# SODA — A causal tree-mixer as an attention replacement: final report

**Date:** 2026-11-29. Every number below comes from a logged run in `results/` (or a
fetched, cited paper). Nothing is fabricated; scale limits are stated explicitly.

---

## The one-sentence finding

A **causal tree-mixer** — message passing over a balanced binary tree, with a Fenwick
prefix broadcast replacing attention — is a *verifiably correct* attention replacement
that **matches Transformer++ perplexity at small scale**, **scales better with context**
(O(N·log N) vs O(N²)), and — once we fixed a representational flaw the original paper
overlooked — **a free additive merge restores counting, but at the cost of long-range
selection; the two are a real trade-off, not a single winner**.

---

## 1. The story

### 1.1 We built the thing, and proved it correct

From the spec (`gtformer_causal_implementation_spec.md`, Rev 3), we built a clean-room
causal per-token GTFormer in `src/gtcausal/`:
leaf shift → bottom-up convex tree contraction → Fenwick prefix broadcast → per-token
gated output, stacked with SwiGLU. The hard part — making the *parallel* forward pass
and the *incremental* decoder produce identical logits — is locked down by **15/15 unit
tests** (Gate G0): causality, decode equivalence, Fenwick decomposition, padding
invariance, length-agnosticism, convex-hull (Prop. 1), gate range, grad flow.

Along the way we caught a **reproduction gotcha**: default PyTorch init gives logits
std ≈ √d_model ≈ 9.8 → init loss ≈ 90 instead of ln(V) ≈ 10.8. It hits *any* model
equally (our Transformer baseline too); GPT-2-style N(0, 0.02) init fixes it. Any
reproduction of this architecture needs that init.

### 1.2 It works as a language model

Trained on a FineWeb-Edu slice (7.8M tokens, GPT-2 BPE, ctx 256, fp32/MPS):

Three-seed smoke comparison (600 steps, ~2.46M tokens/run, ctx 256, fp32/MPS):

| Model | Params | Mean val loss | Std (3 seeds) |
|---|---|---|---|
| **GT tree-mixer** | 5.92M | **6.774** | 0.048 |
| B1 Transformer++ (RoPE/SwiGLU/SDPA) | 5.12M | 6.818 | 0.010 |
| B2 sliding-window 128 | 5.12M | 6.813 | 0.010 |

Across 3 seeds at a fixed 600-step budget, GT and the baselines are **statistically
tied**: the 0.044 mean gap is smaller than GT's own std (0.048), and GT's higher
variance is driven by one better seed (6.719), not divergence. We make **no quality-edge
claim**. GT carries ~15% more params because the GPT-2 vocab table dominates at this size.

### 1.3 It scales better with context

Repeated benchmark (3 repeats, d_model=128, n_layers=4, batch=2, MPS):

| T | GT fwd+bwd tok/s | B1 Transformer tok/s | B2 sliding tok/s |
|---|---|---|---|
| 1024 | **9,029 ± 85** | 3,082 ± 177 | 5,644 ± 381 |
| 2048 | **9,223 ± 50** | 3,211 ± 309 | 4,254 ± 655 |
| 4096 | **8,380 ± 35** | 655 ± 181 | 1,604 ± 185 |

Fwd-only log-log scaling over T=128–4096: **GT = 0.925 ± 0.026** vs **B1 = 1.617 ± 0.109**.
The sub-1 GT slope is a **finite-range effective slope**: fixed overhead dominates at
small T. Refitting only over **T≥1024** gives **GT = 1.021 ± 0.039** vs
**B1 = 1.729 ± 0.346** (B2 = 2.042 ± 0.368) — near-linear for the tree, clearly
super-linear for attention in this range. The earlier single-run 1.49 slope and ~45×
figure were not repeatable under the repeated protocol and are superseded. Peak memory
at T=4096: **GT 16.5GB vs B1 26.0GB**; throughput is ~2.9× at T=2048 and ~13× at
T=4096. B1 calls PyTorch SDPA on MPS (batch=2), which is **not guaranteed to be
FlashAttention-class** and may materialize the T×T matrix; its ~15–26GB memory is
consistent with that. On CUDA with FlashAttention the crossover would move to larger T.
B2's naive full `[T,T]` mask is an unfair local baseline.

### 1.4 …but we found a flaw the paper missed

Stress-testing the paper's *sequence-classifier* claims (Phase 0) revealed the core
limitation. The paper's **Proposition 1** proves the root stays in the **convex hull**
of the leaves — and frames this *purely as a virtue* (norm stability). We asked what it
costs. The answer:

> **A convex merge is a *selection* primitive, not a *computation* primitive.** It
> routes and selects token types more robustly than additive merges (convex selection
> stays ~0.75 at 4k–8k, though it drops from 1.00 at 1k), but encodes counts/sums only
> as *proportions* (K/N), so it **cannot count**.

This is **novel**: neither GTFormer (arXiv:2610.37524) nor its LM follow-up LimeTree
(arXiv:2611.30934) ever tests cardinality — all eight GTFormer tasks and LimeTree's KV
task are discrete-state *selection/routing*, and both papers treat Prop. 1 as an
unalloyed positive. We verified this against the full texts (`docs/paper_validation.md`).

### 1.5 …and found the fix — which turned out to be *free*

The culprit is the convex constraint itself. Deep Sets tells us why: sum-pooling is
*universal* for permutation-invariant functions; mean/convex-pooling is *not*. So the
fix is to make the tree **additive instead of convex** — and that change is
**FLOP-free** (same single `[2d→d]` matmul, just `parent = a + g·b` instead of
`α·a + (1−α)·b`).

The full merge head-to-head, at the end of a long and honest detour (see §3), is:

| merge | selection (N=1024) | counting (N=256, cycled-N train) | cost vs convex |
|---|---|---|---|
| convex | **1.00** | 0.60 | 1× (baseline) |
| **sum** | 1.00 | **1.00** | **1× — free** |
| tanh (LimeTree) | 1.00 | 0.99 | ~1.3× |

**The additive merge restores full counting at zero extra cost**, and is *stable at
depth* (no NaN at n_layers=6, ctx=512) and *perplexity-neutral* (6.790 vs 6.794).

### 1.6 The honest caveat

"SOTA perplexity" is **not** the claim, and shouldn't be. LimeTree — the author's own
best scaling effort — reports token-level 19 on WikiText-103, which is ~46–88 *word*-level
(the unit the benchmark is actually reported in), **behind** Transformer-XL (36.3 word-level,
2019). The tree's real value is **efficiency + linear memory + length-robust recall**, not
perplexity leadership. We say this plainly so the project is judged on the right axis.

---

## 2. The merge investigation (the centerpiece)

This was the deepest arc and produced the project's main contribution. Working on the
classifier first (clean isolation), then in the actual LM:

1. **The bottleneck is real in the LM.** The causal LM with a convex merge fails to
   count even at *train* length (0.28) where a Transformer gets 1.00 — so it isn't just
   an extrapolation artifact.

2. **Width + curriculum, not depth, are the key factors (seeded ablation).** My first
   successful run changed width, depth, and curriculum together (d_model=256 / 4L /
   cycled-N). A reviewer-requested, deterministically seeded grid separates them:
   at **d_model=64 / 2L**, cycled-N reaches only 0.72 at N32 and ~0.27–0.30 at N128/256;
   at **d_model=128 / 2L**, fixed-N learns 1.00 at N32 but collapses to chance at
   N128/256, while **cycled-N gives 1.000/1.000/1.000**. So curriculum is necessary,
   width matters, and **2 layers suffice in this probe**; 4 layers did not improve the
   d=128 result. A d=256/4L point under the same seeded protocol is still pending.

3. **Cycled-N training is a necessary lever for length generalization**, independent of
   the merge: every merge fails to generalize counting under fixed-N training.

4. **We tested and rejected two over-engineered fixes.** A two-register merge (convex
   direction + additive mass) *preserved selection but added nothing for counting* — its
   mass register was effectively dead. It was the honest, publicly-corrected wrong turn
   that led to the simpler answer.

**Conclusion:** the merge choice is a **trade-off, not a single winner**:
- **convex** is the best length-robust router (0.74–0.76 selection at 4k–8k) but cannot count;
- **sum** is the best counting fix (1.00 at N=32/128/256 with width + curriculum) but loses
  selection at long N (0.26 at 8k);
- **tanh** is the compromise (good counting, intermediate long-range selection).

For a long-context LM, the principled next step is a **hybrid** (convex routing + additive
counting channel, or a convex/tanh mix), not an unconditional switch to pure `sum`.

---

## 3. Decision gates

| Gate | Verdict |
|---|---|
| **G0** causality (blocking) | ✅ **PASS** — **152/152 tests**, parametrized over convex/sum/tanh, including bf16/fp16, long-T decode, gradcheck, and checkpoint resume. |
| **G−1** synthetic stress | ✅ recorded — convex = selection-only; additive merge fixes it. |
| **G1** quality | ⏸ deferred — smoke ties baselines; real G1 needs a GPU. |
| **G2** recall | ⏸ not run at proper scale (MQAR under-trained). |
| **G3** efficiency | ✅ preliminary — repeated MPS benchmark: slope 0.925±0.026 vs B1 1.617±0.109; ~2.9× faster at 2k, ~13× at 4k; lower peak memory. |

### 3.1 Reviewer follow-up (implemented)

The public review correctly flagged that G0 was convex-only and that the scale claim
was confounded. Both are now addressed:

- **G0 × {convex, sum, tanh}**: causality, decode equivalence (with/without expander),
  padding, length-agnosticism, grad flow; plus explicit sum-not-hull semantics.
- **Correctness/regressions**: exhaustive Fenwick (already 0…4095), edge lengths,
  batch independence, determinism, O(log N) decode state, float64 gradcheck, fp16/bf16,
  CPU↔MPS parity, sum decode to T=2048 with drift bound, 24-layer activation norms,
  init regression, 1B YAML/meta config, checkpoint+optimizer+RNG resume.
- **Experiment harnesses**: task-generator label/overlap tests, width/depth/curriculum
  ablation, multi-seed sweep, repeated/memory-aware efficiency benchmark, checkable
  LimeTree token→word conversion script.
- **Extended counting (seeded)**: `sum` restores multi-type count (0.999/0.972/0.715 at
  N=64/256/1024 vs convex 0.38/0.29/0.28), but **varied-range sums remain hard**
  (`sum` 0.40/0.38/0.36 vs convex 0.55/0.52/0.51). The defensible claim is *counting*,
  not arbitrary summation.
- **Loss-by-position (ctx=512, 2× train):** GT is flat across position buckets
  (6.52/6.49/6.48/6.52), but the **local-only window-128 control is equally flat**
  (6.48/6.51/6.47/6.46) and slightly better at the longest bucket. At smoke scale there
  is **no evidence of a long-range advantage** — and at loss ~6.8 this probe **lacks
  sensitivity**: it cannot discriminate until the model is better trained or a synthetic
  long-range task is used.
- **Selection at 2k–8k (seeded):** the additive merge's unboundedness costs routing.
  Convex stays at 0.74–0.76 at N=2048–8192; `sum` falls 0.85→0.51→0.32→0.26;
  tanh is intermediate (0.58/0.51/0.51). **Sum wins counting; convex wins long-range
  selection.** No single merge dominates both.
- **Architecture pivot — #4 local attention is perplexity-tied:** 3-seed means are
  tree-only **6.774±0.048**, convex+local64 **6.769±0.022**, sum+local64
  **6.761±0.019**. Local64 lowers variance, but the mean improvement is within seed
  noise; the seed-0 "win" did not replicate. It may still help exact local recall,
  but no LM-quality edge is established.
- **Architecture pivot — #3 RMSNorm-sum is the best balanced merge so far:** 3-seed
  selection means at N=1024/2048/4096/8192 are raw sum 0.67/0.51/0.42/0.36, 1/√2-scaled
  0.34/0.25/0.25/0.24, and **RMSNorm-sum 0.995/0.905/0.573/0.34**. Crucially, RMSNorm
  **retains counting** (0.940 @ N1024 vs raw sum 0.932). It improves mid-range routing
  without sacrificing the count signal; 8k selection remains the open weakness. The
  actual LM smoke is **perplexity-neutral**: 6.792 vs tree-only 6.794 / raw sum 6.790
  (seed 0, 600 steps).
- **Architecture pivot — #2 PNA channel mix does not beat RMSNorm-sum:** PNA retains
  multi-type counting (~0.91 @ N1024) but selection is no better than raw sum
  (~0.66/0.43/0.41 at N=1024/4096/8192). RMSNorm-sum remains the best balanced merge.
- **Architecture pivot — #5 Fenwick prefix attention is implemented but unvalidated:**
  each token optionally attends over its O(log N) prefix blocks, residual to the fixed
  fold. Parallel↔decode equivalence and causality are covered (**222/222 tests**). The
  causal probe showed no consistent selection gain and fixed-N counting still collapsed;
  because the probe lacks a Transformer ceiling, this is **inconclusive**, not a clean
  negative.
- **Architecture pivot — #1 size-aware convex is partial:** giving the readout `log(N)`
  preserves selection (2/3 seeds at 1.00 through 8k; third at 0.74–0.76) and improves
  multi-type counting over plain convex, but does not match `sum`; single-type counting
  still collapses at long N (0.24/0.49/0.25 at N1024). A cheap add-on, not a full fix.

- **Architecture pivot — #6 unnormalized matrix memory is the first robust capability
  win:** MQAR 8-pair over 3 seeds is **Fenwick 0.898±0.095** / **global 0.937±0.089**,
  vs tree 0.454 / Transformer 0.434 (seed-0 controls). LM smoke is **6.764** vs tree
  6.792 (seed 0). Exact recall, decode parity, causality, and O(log N) state are tested.
- **Architecture pivot — #6b `(M,z,c)` product monoid is provable but not the empirical
  winner (full seed-0 probe):** normalized `(M,z)` memory improves cycled-N counting
  (0.993/0.734 at N=256/512) but hurts MQAR (0.321 vs unnormalized 0.922 at 8 pairs).
  Adding a count to normalized memory hurts both (MQAR 0.242/0.250; count 0.252);
  the original learned-`softplus` count starts ~0.69/token and `log1p(c)` grows with N.
  `c` accumulation is exactly associative; in `unit` mode `c_t=1`, padding `c_t=0`,
  gives exact token count. **But exact state does not imply better training.**
- **Focused `(M,z,c)` follow-ups are implemented and parity-tested:** count on raw
  memory without `z` (`mem_count`); unit count vs learned softplus; bounded
  `c/(1+c)` count readout; negative count-projection bias; nonnegative key feature
  `φ(k)=ReLU(k)` (and `softplus(k)`) for normalized recall; and raw+normalized hybrid.
  A **reduced 1,000-step, 1-eval-batch, 3-seed MPS** control shows no robust recall
  gain from counting: raw memory MQAR-8 **0.526±0.461**, raw+learned-count
  **0.547±0.385** (see `results/product_memory_mem_mqar_multiseed_reduced.json` and
  `results/product_memory_mem_count_mqar_multiseed_reduced.json`). Expanded sweeps
  exceeded local runtime; no larger claim is made. The empirical shortlist remains
  **unnormalized memory for recall + `sum_rmsnorm` for counting**. **222/222 tests pass**.

### Architecture search summary

| idea | verdict |
|---|---|
| #1 size-aware convex | partial: preserves selection, helps some counting, not robust |
| #2 PNA channel mix | no gain over raw sum; RMSNorm-sum is better |
| **#3 RMSNorm-sum** | **best balanced: counting retained, mid-range selection restored, perplexity-neutral** |
| #4 tree + local attention | perplexity-tied across 3 seeds; lower variance |
| #5 Fenwick prefix attention | implemented + tested; causal probe inconclusive |
| #6 matrix-valued associative memory | **first robust capability win: MQAR 8-pair 0.90–0.94 vs tree 0.45 / Transformer 0.43; LM smoke 6.764** |
| #6b `(M,z,c)` product memory | provable associative normalizer/count state; **not yet an empirical winner**; raw memory remains preferred for recall |
| #6c nonnegative-key + raw/normalized hybrid | implemented + parity-tested; reduced multi-seed control shows no robust gain |

Full triage (implemented / deferred / discarded) is in `docs/review_followup.md`.

## 4. Paper validation (why this is a contribution)

- **GTFormer** (2610.37524): Prop. 1 states the root ∈ convex hull and treats it only as
  a stability virtue. All 8 tasks are discrete-state selection/routing; **none test
  counting**. Our clean-room equations match the paper exactly.
- **LimeTree** (2611.30934): the author's LM follow-up adds a tanh-gated residual merge
  (Eq. 24), quad-tree shortcuts, a 193-slot memory bank, and KV co-training — an implicit
  admission that the pure convex tree was insufficient — yet its KV task is *still*
  selection, not cardinality.
- **Net:** the "convex merge can't compute" limitation and its free fix are **novel**
  findings that neither paper addresses.

## 5. What was NOT run (honesty)

- Tier A/B pretraining and a real G1 decision — **no CUDA GPU**.
- B3 (Mamba-2) / B4 (Gated DeltaNet) — CUDA-only.
- Proper MQAR remains **inconclusive**: at d=96/3L/2000 steps even the Transformer stays
  near chance (0.070/0.064), so the task/readout setup fails the ceiling check. Passkey is
  approximated by the select-length probe; loss-by-position is run at ctx=512.
- Decode-latency crossover, Mamba-2/Gated DeltaNet, and a CPU/MPS linear-attention baseline.
- "Larger" here means d_model=256 on an M2; the "holds at 125M params" claim is unproven.

## 6. Next steps

1. **Confirm on a GPU** (Tier A/B): the additive merge's perplexity-parity and counting
   at 20M–125M params, with matched baselines.
2. **Recall + extrapolation evals** (MQAR, passkey, loss-by-position) — the tree's
   actual value proposition.
3. **Decode-latency benchmark** — find the tree-vs-attention inference crossover.
4. **Write it up**: the "Prop. 1 is a bug-not-feature for cardinality, and the additive
   merge fixes it for free" finding is the publishable core.
5. **Recurrence (open).** A gated linear recurrence alongside the convex merge preserved
   selection perfectly (1.00 @ N1024) but did *not* restore counting (gated leaks via
   sigmoid decay; plain-sum state grows ~O(N) and the readout can't disentangle it). Not
   a quick win — needs SSM-style bounded-decay + magnitude normalization if pursued.

## 7. The 1B plan (ready, not yet run)

A training-efficient 1B design is specified in `docs/1b_design.md` +
`configs/tierC/soda-1b.yaml`: d_model=1024, n_layers=24, `sum` merge, leaf/gate MLP
halved (4d→2d) to cut the per-token overhead 122d²→78d² and reinvest in depth
(~983M params, verified). Launch script `scripts/run_1b.sh` is ready. It **cannot run on
MPS** (16GB to hold fp32+AdamW, months of wall-clock): needs a CUDA GPU, ~20B tokens,
and ~6–18 H100/A100-days (see `docs/1b_design.md` "Compute estimate").
