# Fenwick Language Model (FLM) — single source of truth

> Consolidated Dec 2026 from the former `docs/{finding,1b_design,paper_validation,review_followup,reviewer_response,upstream_audit,run_notes,kaggle_flm_suite_results,flm_benchmark_results}.md`,
> which are deleted. `article/` (narrative article, scaling proposal, figures) and
> `docs/lambda_grant_application.md` remain separate artifacts and are not sources of truth.
> The Dec 2026 scaling-ablation campaign (Phases A–E) is reviewed as one set in
> `docs/scaling_ablation_review.md`.

**Reframe of SODA.** Not "convex tree + attention replacement" but a **causal, sub-quadratic LLM whose memory *is* Fenwick.** One algebraic skeleton, one (or two) memory modes, exact recall **and** counting, ordered and bounded, `O(N log N)`/`O(N)` prefill, **`O(log N)` decode state in *both* modes (shared stack; `O(1)` amortized append)** — no `O(N²)`, no graph/edge-list GNN, tensor-core-friendly.

```
Fenwick Language Model (FLM)
  = causal Fenwick tree                       (routing + counting; order-fixed; tested)
  + matrix-valued Fenwick associative memory mem    (A=I additive; exact recall; O(log N))
       mode = "fenwick"   (DEFAULT; hierarchical O(N log N) prefill — forward THEORETICAL, never tested)
       mode = "global"    (one cumsum, O(N) prefill — mathematically equivalent, MEASURED faster)
       decode is shared by both modes: O(log N) live blocks, O(1) amortized append per token
  + optional exact-count product register c=1       (mem_norm_count_unit; (M,z,c); provable; NOT yet proven empirically)
  + optional local64 hybrid                          (block-causal local attention; perplexity-tied; cheap)
```

**Defaults (as run in smokes/suite/pilot).** The merge run in every logged run so far was
`gate_form="sum_rmsnorm"` — an **inherited FLM run default, NOT selected as the scaling/1B merge**
(merge form remains an open comparison, §7.1). The scaling decision actually taken was the
**`mem` arm** (raw associative memory, no count register) over `mem_count_unit` (§5.4).
`associative_mem_state>0`, `associative_mem_mode="fenwick"` (shipped default), `A=I`,
`mem_norm`/`mem_count` **off**, `local_attn_block=0→64 optional`, fp32 on MPS, no `torch.compile`,
no CUDA-only kernels. **`associative_mem_mode="global"` is the measured-faster equivalent (§2.5):
same sums, same decode, faster training forward — recommended for new/larger runs** (mode is
config-only, not saved in checkpoints).

---

## 0. Status & decisions snapshot (Dec 2026)

- **Scaling pilot @180M ran** (Kaggle sodacan, bs2×ga8, ctx2048, fp32, 2000 steps ≈65M tok/arm):
  mem (`gt` d512 n16, assoc state 16 global, leaf/gate hidden 1024) best val **6.63**;
  transformer (`b1` d768 n16 h12) best val **4.66**. Details in §5.5 and `AGENTS.md`.
- **Loss-by-position verdict:** mem plateaus after ~16 tokens of context (6.67 @16–64 →
  6.60 @1024–2048); transformer keeps improving to ~64 tokens (4.74). Gap opens by pos 4–16
  (1.26) and saturates ~1.94. Mem's failure is **short/medium-context utilization**, not
  specifically long-context scaling (§5.5, `results/loss_by_position/summary.json`).
- **Length extrapolation beyond trained ctx is NOT established for the LM.** Only the exact
  additive registers (`M`, `z`, `c`) are exact at any length; the `sum_rmsnorm` merge is
  explicitly not associative (§2.2). See §5.2 before claiming "Fenwick blocks generalize".
- **Merge form for scale-up is undecided.** Small probes measured a trade-off (§5.1);
  `sum_rmsnorm` was best-balanced *among small probes* but was never selected at scale (§7.1).
- **Mem-v2 (adopted Dec 2026): `gate_form=pna_rms`** (PNA thirds + RMSNorm-after-merge;
  LM 6.62@1000 vs v1 6.83, counting 0.986, MQAR 0.994 — §5.5 frontier table). Ruled out by
  ablation: state 16→64 (hurts), prefix attention (wash), local64 on PNA (redundant),
  readout `√ds`+small-init bundle (too quiet to learn in 300 steps), plain `pna` (MQAR ✗),
  `pna_sum` (MQAR 0.56, unstable). Remaining open lever: the 16–256-token retrieval gap
  (§5.5) and beyond-train-ctx extrapolation (§5.2) — test before long-context claims.

---

## 1. The one idea: a causal scan over a monoid, on Fenwick's skeleton

Everything is one object: **associative prefix accumulation over a causal `[0,t)` prefix, laid out as a Fenwick tree.** What changes per feature is only *which monoid/semiring sits at the node.* This is not a new data structure; it is **Peter Fenwick's 1994 binary indexed tree** — invented to keep *cumulative frequency tables* cheap for arithmetic coding — **with the scalar addition replaced by a richer associative operator**, plus a strictly-causal prefix.

---

## 2. Mathematical foundations

### 2.1 Fenwick tree (original; scalar addition)

1-indexed `A[1..n]`, `lowbit(i) = i & (−i)`, `n`-bit `popcount`. Node covers a canonical dyadic interval; total `O(n)`:

```
T[i] = ⊕_{j=i-lowbit(i)+1}^{i} A[j]
prefix query P(i)=A[1]⊕...⊕A[i]:   i ← i − lowbit(i), accumulate T[i]        O(log n), popcount(i) blocks
update A[i] ⊕= δ:                  i ← i + lowbit(i), T[i] ⊕= δ               O(log n)
```

Any prefix `[1,i]` = `≤ log2 i + 1` **disjoint aligned dyadic blocks** (binary digits of `i`). **Append = binary-counter increment; equal-size blocks combine ("carry"); `O(1)` amortized; `O(log N)` live blocks.** SODA's causal version uses **strictly-before `[0,t)`** + `T→2^L` **identity padding**, `next_power_of_two`, `fenwick_blocks`, `_fenwick_prefix`, `push`, `_prefix_sum`, `mode="fenwick"|"global"`.

**Original scalar Fenwick is itself counting** (cumulative frequencies). `counting` here is restored not by Fenwick failing, but by the **node algebra**.

### 2.2 Algebraic requirement: monoid / semiring

A **monoid** `(S, ⊕, e)`: **associativity + identity**. For order-free + `cumsum`-style global mode add **commutativity**; for the original update a **group** (inverse). **Semiring `(S, ⊕, ⊗, 0, 1)`** adds weighted `⊗`. **Product monoid** `(a₁,b₁)⊕(a₂,b₂)=(a₁⊕a₂,b₁⊕b₂)`. Fenwick works for **any** such `S`; it does **not** require commutativity if fold order is fixed, **but correctness here rests on fixed order + tested parallel↔decode**, not on proving `sum_rmsnorm` associative.

**Fenwick gives structure; it cannot fix a non-associative / normalizing node.** (SODA's `sum_rmsnorm`/convex are *not* proven monoids; `mem`/`mem`-registers are.)

### 2.3 The tree merge (routing + counting; order-fixed)

The merge actually run (`sum_rmsnorm`):

```
g      = σ(W_g[a‖b]) ∈ (0,1)^d
parent = RMSNorm_d( a + g·b ),   RMSNorm(x)=x·rsqrt(mean(x²)+eps)·w
```

Additive (counting; **Deep Sets** sum-pooling universal) + unit-RMS bounded + **FLOP-free**; **not associative**. The original convex `αa+(1−α)b` (`MergeA/B`) is convex-hull bounded (**GTFormer Prop. 1**) + selection but **cannot count** and is **not associative**; that's SODA's central finding (§5.1). Plain additive `sum`: `parent = a + g·b` (no norm). `tanh` (LimeTree Eq. 24): `RMSNorm(h + tanh(β)·MLP(h))`, β init 0.15.

### 2.4 `mem`: matrix-valued Fenwick memory, `A=I` (recall)

`k_t=W_k x_t`, `v_t=W_v x_t`, `q_t=W_q x_t`, `m_t=k_t⊗v_t ∈ ℝ^{s×s}`. Strictly-before `M_t=Σ_{i<t}m_i`. readout `recall=q_tᵀM_t`, `W_o`.
**Provable + tested:** `(M,+,0)` commutative monoid; **exact associative recall**; causal; padding-identity; `O(log N)`; parallel≡decode; `A=I` no `A⁻¹`/decay/`tril`/`M⁻¹`/`λ`. **Not magnitude-bounded; `‖M‖~O(N)`.** `mem` `A=I` is the `A_t=I` slice of `(A,b)` affine scan.

### 2.5 `mode="fenwick"` (DEFAULT) vs `mode="global"` — mathematically equivalent; `global` measured faster

Same `M_t=Σ_{i<t}` of identical leaves; only the *training* forward's layout differs (`_prefix_sum(leaves, mode)`):

```
fenwick : _fenwick_prefix (levels + dyadic gather + mask; carry)   O(N log N s²) prefill; hierarchical
global  : leaves.cumsum(dim=1) − leaves                            O(N s²) prefill; simplest
decode (BOTH modes) : shared Fenwick stack — O(log N s²) live blocks; O(1) amortized append per token
```

- **Equivalence is mathematical, not measured.** Both layouts compute the exclusive prefix sum of the same leaves, so they agree as matrices up to floating-point rounding. **The `fenwick` forward is theoretical and has never been tested.**
- **Measured (logged):** head-to-head training run — same data, seed 0, 600 steps, architecture, only `associative_mem_mode` differing — **identical val loss (6.76366 both), wall 422.1 s `fenwick` vs 354.9 s `global` (~1.19× faster)**: `results/smoke_gt_assoc_fenwick/summary.json` vs `results/smoke_gt_assoc_global/summary.json`. MQAR probe: `global` 0.82 vs `fenwick` 0.79 @8 pairs (seed 0); 3-seed `0.937±0.089` vs `0.898±0.095` (`results/associative_memory_probe.json` + `results/assoc_memory_mqar_seeds.json`).
- **Unlogged scratch, excluded from claims:** no-train forward micro-bench `global` ~3.3× CPU / ~11× MPS at N=4096 came from a scratch benchmark, **not** a `results/` file — directional only.
- **Recommendation for new/larger runs: `mode="global"`** — same sums, faster prefill, identical decode. `fenwick` stays the shipped default for compatibility.

### 2.6 `mem_norm` (`z`-normalized readout; optional)

`z_t=Σ_{i<t}key_i`, `key=φ(k)`. `recall_t = q_tᵀM_t / clamp( q_t·z_t , min=eps )`, `eps=1e-6`. Additive `z`; `O(s)`; readout width `+s`. **`mem_norm` counting edge; hurts signed-key recall; `mem` recall best** (§5.4: counting@N256 0.69, MQAR8 0.30).

### 2.7 `key_feature φ(k)` (`raw|relu|softplus`)

`key=φ(k)` for `M`,`z`, applied **before padding→0**; `q` not φ'd. **nonneg key** stabilizes denominator; **`raw` best recall.**

### 2.8 `mem_hybrid` (optional)

concat `[ raw=qᵀM , qᵀM/clamp(q·z,min=eps) ]`; width `2s(+1)`. recall+counting hedge; not proven — suite measured it *worse* than raw on both (§5.4).

### 2.9 `c` exact count register (`mem_count`, `mem_norm_count`, `c=1`, …) — **`(M,z,c)` product Fenwick monoid**

Separate scalar, **`γ=1`,`A=I`, id `0`, `c_t=0` padding, never normalized inside**, `O(1)`, readout `φ`:
```
c_t = Σ_{i<t} c_i
c_i = 1 (real)/0 (pad)                        if count_mode="unit"             → c_t = t  (EXACT integer K)
    = softplus(W_c x_i + count_init_bias)     if count_mode="learned_softplus"   (W_c no-bias; bias −4 mem_count_init_neg; default 0)
φ(c) ∈ { identity , log1p(c) , c/(1+c) [saturating, bounded[0,1)] }             extra readout column (width +1)
```
**Provable + tested** (`mem_count_unit`, `mem_norm_count_unit`, `mem_count_sat`, `mem_hybrid_count`, …). **`c=1` unit = exact `K`; NOT "inverse counts."** **Empirical: NOT robustly shown to improve trained recall/counting** in scratch runs; `mem_norm`-counting comes from `z`, not `c`; `mem_norm_count` not shown better. In the Kaggle suite, `mem_count_unit` (raw readout + unit `c`) was the strongest counting arm (§5.4). **`c` is provable, off-by-default in the scaling pilot, re-test multi-seed.** *(Original inverse-counts intuition: `φ(c)`/`saturating` readout-time bounded; `1/(1+c)`,`c/(1+c)`,`k^{-c}`,`log1p` readout-only, not inside; `k^{-c}` `×`-register; inversion `Ω(N)`; `K mod k`; `min(c,C)`.)*

### 2.10 `A_t ≠ I`: `(A,b)` affine Fenwick scan (**phase 2; not in current `mem`**)

`S_t = A_t S_{t-1} + b_t`, `b_t=β_t v_t k_tᵀ`. **Gated DeltaNet** `A_t=a_t(I−β_t k_t k_tᵀ)`, **RWKV-7** `(diag(w)−(a⊙κ)κᵀ)`, **Mamba-2** `a_t I`. **Order-correct** combine (verified numerically):
```
right-affine S←SA+b: (A_L,b_L)⊕(A_R,b_R)=(A_L A_R, b_L A_R + b_R)
left-affine  S←AS+b: (A_L,b_L)⊕(A_R,b_R)=(A_R A_L, A_R b_L + b_R)
```
bounded recall + `γ=1` counting + `z,c` in a `(A,B,z,c,r)` product; **practical `O(N log N s³)` naive → chunked `O(N s²)+O(N s³/C)`, `A⁻¹`,`tril`,`M⁻¹`, scan-across-chunks; CUDA kernels; NOT MPS.** `mem` `A=I` simpler + faster + proven. **Out-of-box `Log-Linear Attention`.**

### 2.11 `local64` (optional)

block-causal SDPA in 64-blocks + RoPE; no cross-block; `O(N·block)`; tree/`mem` global; perplexity-tied in small smokes (§5.3); optional candidate for exact local recall.

### 2.12 Boundedness discipline

`mem` `A=I` commutative + exact; `sum_rmsnorm` order-fixed + RMSNorm-bounded; `mem_norm` `z`-norm; `c` `σ=1`; **accumulate additively inside; bound at readout** (`RMSNorm`,`tanh`,`clamp(min=eps)`,`φ`,`saturating`,`mod k`,`min(C,·)`); `mem` `‖M‖~O(N)`.

---

## 3. Complexity summary

`d`,`s`,`N`,`block`. `mem s²`. Tree-mixer per-token-per-layer cost is dominated by per-token MLPs, not the tree (full-width design 122d²; merges only 8d² ≈ 6% — see §7.1). Reduced readout/leaf design: ~78d². `mem` `+O(s²)/tok`, `+W_o`. `mem` prefill `mode=global O(N s²)` vs `mode=fenwick O(N log N s²)`; **decode `O(log N s²)` both modes (shared stack, `O(1)` amortized append)**. `mem_norm +z O(s)`, `key +O(s)`, `c +O(1)/tok`, `hybrid +width`, `A_t` `+scan`. `local64 +block`. **Sub-quadratic; no `O(N²)`.**

Measured efficiency (MPS, batch=2, 3 repeats): slope over T≥1024 **GT 1.021±0.039 vs B1 1.729±0.346** (B2 2.042±0.368); ~2.9× faster at T=2048, ~13× at T=4096; peak memory at 4096 **16.5GB vs 26.0GB**. Earlier full-range slope 0.925 and 1.49/~45× figures were fixed-overhead artifacts and are **superseded**. B1 is MPS SDPA, not FlashAttention; B2's naive full mask is an unfair local baseline. Crossover vs Transformer++ (32d² + 4T·d): §7.1.

---

## 4. Clean minimal implementation (recommended configuration as run)

```
<merge> + mem(A=I) + local64?   ; mem mode="global" RECOMMENDED for new runs (equivalent + measured faster); mode="fenwick" shipped default (forward theoretical)
strictly-causal [0,t); identity pad after projection; Fenwick lowbit/carry; shared levels; RMSNorm; SwiGLU; pre-norm residual
weight-tied head; N(0,0.02) init; fp32 (MPS); no torch.compile; no bf16; no CUDA-only
(off by default: mem_norm, key_feature, mem_hybrid, mem_count/unit/sat, mem_norm_count*, mem_hybrid_count, A_t≠I)
```

Environment notes (from early MPS work): first runs were on an Apple M2 (24GB, no CUDA),
`torch 2.8.0`, fp32 (MPS bf16/`torch.compile` limited); B3 (Mamba-2) / B4 (Gated DeltaNet)
are CUDA-only and were not run on MPS. Smoke tokenizer = GPT-2 BPE (50,257 → padded 50,304).
**Init fix:** default PyTorch init gave logits std ≈ √d_model ≈ 9.8 (init loss ≈90 vs ln(V)≈10.8);
switched to GPT-2-style `N(0,0.02)` for Linear/Embedding — applied to all models equally.

---

## 5. Evidence

### 5.1 Central finding: convex merge cannot count; additive merge trades selection

GTFormer's Proposition 1 proves a convex merge keeps the root in the channel-wise convex hull
of the leaves (`h_root = Σᵢ wᵢ·uᵢ`, `wᵢ>0`, `Σwᵢ=1`). The papers frame this only as a virtue
(norm stability). The other side: the root can only represent a **normalized aggregate** — a
count `K` is encoded only as proportion `K/N`; at a fixed training length `N` the model learns
`K/N → K`, and at any other length the same proportion maps to a different count.

Neither GTFormer (8 discrete-state selection/routing tasks, none counting) nor LimeTree
(3 keys × 4 values KV — still selection) ever tests cardinality. Clean-room results
(`src/synthetic_stress/`, classifier probes, seeded):

**Counting** (d128/2L; width + varied-length training both required — at d64 cycled-N is
insufficient, 0.72@N32 and ~0.28@N128/256; 4 layers did not improve on 2):

| training | N32 | N128 | N256 |
|---|---:|---:|---:|
| convex, fixed-N | 1.00 | 0.25 | 0.26 |
| **sum, cycled-N** | **1.00** | **1.00** | **1.00** |

**Multi-type counting:** convex 0.38/0.29/0.28 vs **sum 0.999/0.972/0.715** at N=64/256/1024.
**Varied-range sums** (values 0–7): convex 0.55/0.52/0.51 beats sum 0.40/0.38/0.36 — the
defensible claim is *counting*, not arbitrary summation.

**Selection length extrapolation** (classifier trained at N≤256, tested at 2k–8k):

| merge | N1024 | N2048 | N4096 | N8192 |
|---|---|---|---|---|
| convex | 1.00 | 0.76 | 0.74 | **0.76** |
| sum | 0.85 | 0.51 | 0.32 | **0.26** |
| tanh (LimeTree) | 0.999 | 0.58 | 0.51 | 0.51 |
| sum_rmsnorm (3 seeds, @8192) | 0.99–1.00 | 0.79–0.97 | 0.39–0.71 | **0.26–0.46** |

**Sum wins counting; convex wins long-range selection; tanh/normalized variants sit between.**
The additive merge (`parent = left + g·right`, same `[2d→d]` projection) restores counting at
identical FLOPs/params to convex, and is depth-stable in tests (24-layer activation norms,
fp16/bf16, finite grads) — but the unbounded aggregate is exactly what hurts routing at long N.
This trade-off, not a single winner, motivates the merge comparison/hybrid in §7.1.
LimeTree's tanh-residual merge does **not** restore exact counting (count@N256 ≈ chance) and
degrades selection. Size-aware convex (#1: readout `log(1+N)`) preserves selection (2/3 seeds
1.00 through 8k) and improves multi-type counting but still collapses single-type at N1024
(0.24/0.49/0.25) — cheap add-on, not a full fix.

### 5.2 Length generalization: conditions, not a free property

- **Vary training length.** Counting works under cycled-N training (N ∈ {16,32,64,128,256,512});
  fixed-N training learns the `K/N` shortcut in every merge variant.
- **Curriculum for recall.** MQAR fails when trained directly at longer lengths: training at
  L=10 (4 pairs) gives 0.999@L10 and 0.801–0.942@L18, but training at L=16 (7 pairs) gives
  ~0.26 (chance) at both. Short→long curriculum (and possibly larger `d_state`) is required;
  the `c=1` count register is unaffected.
- **Selection extrapolation holds for convex, degrades for additive** (§5.1 table): trained
  ≤256, convex routing is flat to 8192; `sum_rmsnorm` falls to 0.30–0.46@8192.
- **Not demonstrated for the LM beyond trained ctx.** The early smoke loss-by-position
  (train ctx256 → eval 512) was flat for GT (≈6.52→6.48→6.52 across buckets incl. beyond-train
  positions) but the local-only window-128 control was equally flat and slightly better at long
  positions; at loss ~6.8 the probe lacks sensitivity and **cannot discriminate** — do not cite
  it as long-context evidence. No beyond-train-ctx eval exists yet for scaling checkpoints
  (the Dec 2026 eval is within ctx2048, §5.5).

### 5.3 Small LM smokes & efficiency (reviewer-corrected claims)

- **Perplexity is a tie at small scale:** 3-seed 600-step smokes GT **6.774±0.048** vs
  B1 (Transformer++) **6.818±0.010** vs B2 (sliding window) **6.813±0.010**. The 0.044 mean gap
  is smaller than GT's own std — **no evidence of a quality difference** (older single-seed
  1200-step numbers are superseded). GT's variance comes from one better seed (6.719), not divergence.
- **local64 is perplexity-tied** (3 seeds): tree-only 6.774±0.048, convex+local64 6.769±0.022,
  sum+local64 6.761±0.019 — lower variance, no quality edge; candidate for exact local recall.
- **`mem` smoke:** 6.764 both modes vs 6.792 tree-only (seed 0) — small, single-seed.
- **MQAR (early probe, d96/3L/2000):** convex 0.089/0.071, sum 0.180/0.094, tanh 0.244/0.130,
  Transformer 0.070/0.064 (8/32 pairs; chance 0.0625) — **inconclusive**: the Transformer fails
  the ceiling check, so that task/readout setup is not valid evidence either way. (The later
  suite protocol in §5.4 is the valid MQAR measurement.)
- Efficiency: see §3 (corrected slopes supersede earlier figures).

### 5.4 Kaggle FLM suite (9 arms, 4 seeds — the valid counting/recall evidence)

Run `rfenwick/notebooke10dc3828d` v3, COMPLETE, `n_arms=9, all_correct=true`
(`results/flm_suite_final.json`): STEPS=5000, seeds {0,1} GPU0 + {2,3} GPU1, NB=20,
`D_MODEL=128, N_LAYERS=4, MEM_STATE=16, CTX=1024, mode="global"`, all arms `gate_form=sum_rmsnorm`
(the inherited run default — the suite compares memory variants, not merge forms).

| Arm | count_N32 | count_N128 | count_N256 | mqar4 | mqar8 |
|---|---:|---:|---:|---:|---:|
| tree | 0.9977 | 1.0000 | 0.9409 | 0.9823 | 0.5659 |
| mem | 1.0000 | 1.0000 | 0.9896 | 0.9969 | **0.9755** |
| mem_norm | 0.7336 | 0.7167 | 0.6901 | 0.3565 | 0.2992 |
| mem_hybrid | 0.7878 | 0.5604 | 0.3878 | 0.2516 | 0.2469 |
| mem_count_unit | 1.0000 | 1.0000 | **1.0000** | 1.0000 | 0.9758 |
| mem_norm_count_unit | 0.5753 | 0.3326 | 0.2818 | 0.2638 | 0.2542 |
| mem_hybrid_count | 0.4565 | 0.4143 | 0.3542 | 0.2958 | 0.2706 |
| mem+local64 | 0.9995 | 0.9990 | 0.8156 | 0.9979 | **0.9961** |
| transformer | 1.0000 | 1.0000 | 0.5193 | 0.3128 | 0.2708 |

Takeaways: `mem_count_unit` strongest overall but statistically tied with plain `mem`
(count_N256 1.0000 vs 0.9896, MQAR8 0.9758 vs 0.9755 — noise at n=4) → **the scaling decision
was `mem`** (simpler, less mechanism), with local64 a documented follow-up (best MQAR8, counting
drops at N256, ~15% more wall). Normalization/hybrid variants (`mem_norm`, `mem_hybrid`,
`*_count` on normalized readouts) underperform on **both** counting and MQAR — do not normalize
away the raw sum readout (§0). Transformer collapses at count_N256 (0.519) and MQAR
(0.313/0.271). Caveat: single configuration (d128/4L/state16); directional, confirm with reruns.

### 5.5 Scaling pilot @180M (Dec 2026) — mem lags transformer; loss-by-position diagnosis

Config that fits T4×2 (14.6GB/GPU): `BATCH_SIZE=2, GRAD_ACCUM=8` (effective batch 16),
`CTX=2048`, fp32. BS16 and BS4 OOM (BS4 dies on the `B·T·V` logits in `F.cross_entropy`).
2000 optimizer steps ≈ 65.5M tokens/arm (resumed 1000→2000 via mounted kernel output):

| Arm | Config | Params | Best val | tok/s |
|---|---|---:|---:|---:|
| mem | `gt` d512 n16, assoc state 16 global, leaf/gate 1024, `sum_rmsnorm` (inherited) | 181.6M | **6.6285** | ~2600 |
| transformer | `b1` d768 n16 h12 | 189.7M | **4.6614** | ~1815–2175 |

Mem grad norms are volatile (0.3–143 vs clip 1.0; transformer steady 0.35–0.66) — the
unnormalized prefix-sum readout `qᵀM` grows with position (Σ over ≤2048 outer products).
Params are matched (per-layer ~9.7M vs ~9.4M) but allocation differs: mem spends ~94% of
per-layer params on per-token MLPs and ~6% on context mixing (merge gate 0.52M + rank-16
assoc readout), vs transformer attention 2.36M/layer (25%) with exact per-token retrieval.
State=16 was carried unchanged from the d128 suite (⅛ of width) to d512 (1/32 of width).

**Loss by position** (v8 checkpoints @2000 steps, ctx2048 within trained length,
`results/loss_by_position/summary.json`; CPU and GPU evals identical):

| Position | Mem | Transformer | Gap |
|---:|---:|---:|---:|
| 0–1 | 7.651 | 7.614 | 0.04 |
| 1–4 | 7.053 | 5.920 | 1.13 |
| 4–16 | 6.774 | 5.511 | 1.26 |
| 16–64 | 6.670 | 4.741 | 1.93 |
| 64–256 | 6.682 | 4.771 | 1.91 |
| 256–1024 | 6.645 | 4.681 | 1.96 |
| 1024–2048 | 6.601 | 4.659 | 1.94 |

Mem gains only +0.98 loss from context by pos16–64 (transformer +2.87) and only +0.17 more
from pos4–16 to pos2048 (transformer +0.85): its effective context is ~16 tokens.

**Phase A ablations (300 steps, bs1×ga16, dedicated data RNG; `results/phaseA_round{1,2,3}.json`):**

| variant | val@300 | note |
|---|---:|---|
| mem v1 baseline (bs2 ref) | 7.318 | inherited `sum_rmsnorm`, state16 |
| A1 +local64 | 6.910 | exact local retrieval helps (−0.41) |
| A2 +prefix attention | 7.384 | wash; selecting among lossy summaries doesn't help |
| A3 state64+count+√ds scale+small-init (bundled) | 7.554 | failed; branch ~64× quieter at init too slow to wake; confounded bundle |
| **A4 PNA merge** | **6.628** | channel-specialized convex/sum/max merges; **best mem variant**; calm grads |
| B1 PNA+local64 | 6.658 | ties A4 — local64 does NOT stack on PNA |
| B2 PNA+local64+state64(raw) | 6.882 | state64 raw hurts (−0.22 vs B1) |
| transformer ref | 5.996 | |

**Phase B (1000 steps, `results/phaseB.json`):** C1 PNA alone val **5.6525** (=0.44 from
transformer 5.2122; v1 was 6.8341, gap 1.62) with no grad skips in 1000 steps; C2 PNA+local64
5.7465 — local64 redundant/slower on PNA, dropped. Loss-by-position on C1
(`results/loss_by_position/c1_summary.json`): early buckets transformed (pos4–16 gap to
transformer 1.26→0.35; pos0–1 now *better* than transformer) but long-context slope unchanged
(+0.17 from pos4–16 to pos2048, same as v1) — still plateaus after ~16 tokens, at a lower
level; remaining gap is 16–256-token retrieval (~1.0). **Counting gate (Dec 2026,
`results/pna_suite_probe.json`): split verdict.** PNA preserves counting (mem count_N256
**0.9997** vs sum_rmsnorm 0.9896) but **MQAR collapses** (mem MQAR8 **0.419** vs 0.976; both
seed pairs consistent; mem_count_unit-PNA 0.398). PNA as-is trades exact-recall capability
for LM perplexity — do not adopt plain `pna` where MQAR recall is required. Bounded variants
`pna_rms` (RMSNorm-after-merge) and `pna_sum_rms` (⅙ convex / ⅔ sum / ⅙ max + RMSNorm) were
added to test whether the LM gain and recall can coexist. LM screen (300 steps,
`results/phaseC.json`): RMSNorm-after-merge removes most of the PNA LM gain — `pna_rms`
6.9511@300 (vs plain PNA 6.6275, v1 7.3178; also a 4838-norm grad spike at step 286,
caught by the skip guard) and `pna_sum_rms` 7.4356 (worse than baseline, dropped).
`pna_rms` retains −0.37 vs v1. **Suite probe for `pna_rms` (mem arm, Dec 2026,
`results/pna_rms_suite_probe.json`): MQAR fully restored — MQAR8 0.9943 (vs sum_rmsnorm
0.9755, plain pna 0.4193), MQAR4 1.0, count_N256 0.9859 (preserved).** The plain-pna MQAR
collapse was unbounded-scale/optimization, not the channel split. `pna_rms` dominates v1
on LM + counting + MQAR and is the mem-v2 merge candidate. **1000-step LM confirmation
(Phase D, `results/phaseD.json`): `pna_rms` seeds 0/1 best val 6.5661/6.6636 (mean 6.615)
vs v1 6.8341 (−0.22; seed spread 0.10) and plain pna 5.6525 — i.e. RMSNorm-after-merge
surrenders ~0.96 of plain PNA's LM gain to restore MQAR, retaining a modest −0.22 over v1.**
Screen E (300 steps, `results/screenE.json`): selective bounding does **not** work —
`pna_sumnorm` (norm on sum slice only) 6.9318@300 ≈ `pna_rms` 6.9511. But sum-heavy
unbounded `pna_sum` (⅙ convex / ⅔ sum / ⅙ max) **retains the full LM gain: 6.6002@300**
(vs plain pna 6.6275). **Suite probe (`results/pna_sum_suite_probe.json`): MQAR8 0.5586**
(between plain pna 0.4193 and restored 0.99; high seed variance 0.70 vs 0.41), counting
0.9755 preserved. Fractions alone do not restore recall → **DECISION (Dec 2026): adopt
`pna_rms` as the mem-v2 merge** (dominates v1 on LM/counting/MQAR); plain `pna` retained
as a documented LM-only option (best LM, counting ✓, MQAR ✗).
Trade-off frontier: plain `pna` = best LM (5.65@1000), counting ✓, no MQAR (0.42);
`pna_rms` = intermediate LM (6.62@1000), counting ✓ (0.986), MQAR ✓ (0.994);
`sum_rmsnorm` = worst LM (6.83@1000), counting ✓, MQAR ✓ (0.976). Transformer ref 5.21.

### 5.6 Honest status

**Provable + tests.** Fenwick correctness (assoc+id(+comm)); `mem` `A=I` commutative monoid;
exact associative recall; `mem_norm` structure; `c` exact additive `unit`=`K`; `saturating`
bounded; `O(log N)` decode state + `O(1)` amortized append (**both modes share the stack**);
padding; causality; **parallel↔decode** (tol 1e-4); `sum_rmsnorm` RMSNorm (not associative).
**Cross-mode `Σ` equivalence is mathematical — the `fenwick` forward is never tested (§2.5).**

**Not run / not claimed.** GPU 1B; multi-seed full `mem_norm_count_unit` at scale; `A_t≠I`;
Log-Linear implementation; full-scale (1B) `global`-vs-`fenwick` accuracy (600-step head-to-head
exists: same val, `global` 1.19× faster); any test of the `fenwick` forward (theoretical by
design); perplexity edge over Transformer++ (small-scale tie, §5.3; scaling pilot §5.5 is worse);
beyond-train-ctx LM extrapolation (§5.2); `fenwick` forward speed claim (the 3.3×/11× micro-bench
is unlogged scratch); arbitrary summation beyond counting (§5.1).

---

## 6. Upstream validation & clean-room audit

Clean-room implementation only (`github.com/emfink/GTFormer` was not vendored/read; URL 404 at the
time, and the spec requires implementing from the spec document, not AGPL-3.0 code). Phase 0 is a
clean-room *re-implementation of the papers' described architecture*, not a reproduction.

**GTFormer (arXiv:2610.37524v1, Fink) — validated against full text:** Prop. 1 confirmed (root in
channel-wise convex hull with expander closed); the paper frames this only as a virtue and never
mentions the cardinality limitation — the counting finding (§5.1) is novel. Eight tasks confirmed,
all discrete-state selection/routing (`override_qa`, `unaligned_kv`, `pointer_hop`, `intrusion_fsm`,
`code_scope_shadow`, `multi_needle_rag`, `xml_bracket_check`, `adversarial_decoys`); label
`y = 16·s0 + 4·s1 + s2` over `(s0,s1,s2) ∈ {0,1,2,3}³` (64-class); none count or sum. Equations match
our clean-room implementation (leaf shift Eq. 3 — note papers use RIGHT neighbor, ours LEFT/causal;
expander Eq. 4 with `b_exp=-4`; convex Forms A/B with `b_override=+0.2`; top-down readout Eqs. 12–13
as our causal `TokenOutput`; joint loss Eq. 14). Hyperparameters: `d_model=128`, vocab 320,
T=2200 steps, `N_train ∈ {16,32,64,128,256,512}` cycled, AdamW wd 1e-4, cosine to 5%.

**LimeTree (arXiv:2611.30934v2, Fink) — validated with corrections:** bounded non-convex residual FFN
in every merge confirmed (PG-19 Eq. 24 has RMSNorm + `tanh(β)`, β=0.15; WikiText Eq. 14 uses
`γ_merge` with **no** RMSNorm; `b_override=+0.15`). 2-hop quad-tree shortcuts (mean‖max) confirmed.
Multi-scale memory bank: 193 slots = 1 global root + ≤128 mid-level + ≤64 Fenwick tail, then
all-to-all refinement. Synthetic-KV co-training confirmed (3 keys × 4 values, 200 filler tokens) —
still discrete selection, not counting. Eq. 24 again frames convexity as a virtue; the added
tanh-residual FFN+RMSNorm is an implicit admission pure convex is insufficient for LM.

**Meta-finding:** neither paper tests cardinality/counting/summing; both treat Prop. 1 as an
unalloyed positive. LimeTree's tanh-residual merge does not restore exact counting and degrades
selection (§5.1).

**Paper inconsistencies (treat as claims, not facts):** two different contraction gates (Eqs. 5–6 vs
7–8); intro 98.1%±0.2% vs Results 98.1±3% vs per-task stds to ±40%; Table 2 top-down ✓ for
NoExpander vs Discussion "strictly bottom-up"; "4 GB capped" vs 22.1 GB reported; NoExpander
0.88 ms/seq (text) vs 1.12 ms (table); non-monotonic memory table at N=65,536/131,072; large-N
accuracies are multiples of 1.25% (≈80 eval examples/point, inferred); wrong arXiv digest ID
`2610.37624` (correct: `2610.37524`).

**OPEN audit items (need upstream source):** which contraction gate shipped code uses; whether the
expander gate stays closed after training; whether NoExpander uses top-down readout; how `π_d` is
generated for unseen N; where auxiliary labels come from; test-example counts and per-seq vs
per-batch latency/memory; whether the 4 GB cap is applied; non-power-of-two padding; whether
Transformer baselines are trained to convergence; GTFormer §5 Discussion claims (not yet read).

---

## 7. Scale-up plans

### 7.1 1B design (`soda-1b` — plan only, NOT run)

**Principle:** per-token-per-layer cost is dominated by the three per-token MLPs inherited from the
papers' *classifier* readout applied at every layer — merges (the actual tree) are only ~6%:

| component | current FLOPs/token | params/layer (d=1024) |
|---|---|---|
| leaf shift (2d→4d→d) | 24d² | 12.6M |
| token-output gate+update (2×[3d→4d→d]) | 66d² | 34.6M |
| SwiGLU | 24d² | 12.6M |
| merges (bottom-up + top-down) | 8d² | 2.1M |
| **total** | **122d²** | **61.9M** |

Shrink readout/leaf (4d→2d) and reinvest in depth (24 layers): FLOPs drop 122d²→78d²/layer.
Parameter breakdown at d=1024: embedding 51.5M + 24 × (leaf 6.3M + merge 2.1M + tok_out 17.8M +
swiglu 12.6M = 38.8M) = 931M → **≈983M total**. Crossover vs Transformer++ (32d² + 4T·d):
T≈1.5k @d128, ≈11.8k @d1024, ≈23.6k @d2048 — at d1024 the reduced design is *competitive* at
4k–16k context, not 3–4× slower.

**Planned config:** vocab 50304; `d_model=1024`; `n_layers=24`; **gate_form undecided**
(suite/smokes/pilot ran `sum_rmsnorm` by inheritance — see §0); `leaf_mlp_hidden=2048 (2d)`;
`gate_mlp_hidden=2048 (2d)`; `mlp_ratio=4.0`; `share_across_levels=True`; `use_expander=False`;
`use_shift=True`; `max_train_len=2048`. Shortlist to compare before locking: RMSNorm-sum,
RMSNorm-sum+local64, RMSNorm-sum+matrix memory (`mode="global"`) — and more broadly
convex vs sum vs `sum_rmsnorm` vs tanh vs hybrid (convex routing + additive counting channel).

**Ablations to run** (fixed ~1B params + token budget): readout width {4d, 2d, d, bare linear};
leaf width {4d, 2d, single linear}; merge {convex, sum, tanh-residual, hybrid} measuring
counting/routing *and* perplexity; depth vs width (`n_layers` ∈ {16,24,32} at fixed params).
Success criterion: perplexity within a few % of the full-width design while training ~2× faster
(measured tok/s, not FLOPs).

**Compute estimate:** ~1B params × ~20B tokens ≈ 1.2e20 FLOPs (6·N·D); at 50% MFU ≈156 TF
(A100) / 495 TF (H100) → ~9 days / ~3 days Transformer-equivalent; tree overhead ~2× → ~6–18 days
full run, ~2–5 days for a 5B-token check. Launch: `scripts/run_1b.sh` (needs the ~20B-token shard,
not the 7.8M smoke slice). **Do not edit `run_1b.sh`'s `--gate_form sum` to `sum_rmsnorm` without
the merge ablation** — no merge was selected for scale (§0).

### 7.2 Staged scaling path

`article/scaling_proposal.md` (kept separate) proposes the staged first step (~180M matched-param
pilot → 1B tokens → extend to 3.6B). The pilot's first leg has run (§5.5): the Dec 2026 results
show mem trailing badly at 65M tokens, with the diagnosis pointing at short/medium-context
utilization and readout instability rather than data or raw capacity. Next: the §0 mem-v2
ablations + counting probes, then a beyond-train-ctx eval (§5.2), before any 1B-token commitment.

---

## 8. Review status & deferred work (condensed triage)

**Completed:** test suite grew 15 (G0) → 152 → **222 tests** (causality, decode equivalence ±expander,
padding/edge lengths incl. Fenwick exhaustive t∈[0,4096) and to 2^16 slow suite, length-agnosticism,
float64 gradcheck, fp16/bf16 + CPU/MPS parity, sum decode to T=2048 with drift bound, 24-layer
activation norms, batch independence, determinism, `O(log N)` decode-state assertion, init regression,
1B YAML/meta config ~983M, checkpoint+optimizer+RNG resume in `train.py --resume`);
`bench_efficiency.py` repeats/peak-memory/slope-SE; token→word PPL conversion script; GitHub Actions
CI green (caught a missing `numpy` dep); seeded ablations (§5.1, §5.3); normalized-sum variants and
size-aware convex probes (§5.1).

**Corrected by review:** perplexity "edge" → tie (§5.3); efficiency slopes refit over T≥1024 (§3);
counting claim narrowed to *counting* under width+curriculum conditions; unconditional "use sum"
recommendation removed → merge comparison/hybrid (§5.1, §7.1).

**Deferred (with reasons):** proper MQAR ceiling (needs simpler task/bilinear readout — §5.3);
decode latency (needs optimized decoder + KV-cache transformer); Mamba-2/Gated DeltaNet and CUDA
parity (CUDA-only/MPS-unavailable at the time); CPU/MPS linear-attention baseline (separate
architecture, not a correctness blocker); longer/full training runs (GPU-bound — §5.5 is the first
such data); GTFormer §5 Discussion verification (§6). Kaggle operational pitfalls (paired T4×2,
2-session limit, mount layouts, resume mechanics) live in `AGENTS.md`, not here.

---

## 9. Reproducibility

- Repo: https://github.com/rbf22/soda — tests: `PYTHONPATH=src python3 -m pytest -q` (222 tests).
- Key scripts: `scripts/train.py` (LM training; `--grad_accum`, `--resume`, overwrites `ckpt.pt`
  every eval, `best.pt` on improvement, `train_log.jsonl`), `scripts/flm_suite.py` +
  `scripts/run_flm_kaggle.py` (9-arm suite), `scripts/run_scaling_kaggle.py` +
  `scripts/kaggle_job.py`/`kaggle_job.json` (sodacan engine; see `AGENTS.md`),
  `scripts/eval_loss_by_position.py`, `scripts/probe_*.py` (selection/counting/recall probes),
  `scripts/bench_efficiency.py`, `src/synthetic_stress/` (classifier stress harness).
- Key results: `results/flm_suite_final.json` (suite, §5.4), `results/loss_by_position/summary.json`
  (§5.5), `results/counting_ablation.json`, `results/selection_length.json`,
  `results/normalized_sum_selection.json`, `results/seed_sweep_summary.json`,
  `results/smoke_gt_assoc_{fenwick,global}/` (§2.5), `results/plots/`.
- Data: FineWeb-Edu uint16 shards (`rfenwick/soda-1b-finewebedu` on Kaggle: `train.bin`
  99,800,903 tok, `val.bin` 205,049 tok; prepare with `scripts/prepare_data.py`).
- Early environment decisions (2026-11-28): clean-room only; autoregressive LM track;
  FineWeb-Edu/GPT-2 BPE; synthetic stress non-blocking; `torch.compile`/bf16 not used on MPS;
  B3/B4 CUDA-only deferred.

---

## 10. References

**Fenwick / scans / semirings.** Fenwick (1994) *A New Data Structure for Cumulative Frequency Tables*, Software Practice & Experience (Peter M. Fenwick; **repo notes citation details "from memory; verify"**); Ryabko (1992); Blelloch (1990) *Prefix Sums and Their Applications*; associative-scan / `associative_scan`; **"first-order recurrence" + matrix add/mul scan** (`arXiv:2406.06484`); product/semiring monoids; `lowbit=i&−i`. (Not "Peter Fenwick + Elisabeth Fink" mashup; Fenwick≠LimeTree author.)

**Deep Sets / aggregation.** Zaheer et al. (2017) **Deep Sets** (sum-pooling universal; mean not); **PNA** (`mem_pna`); convex hull; **`sum_rmsnorm`.**

**Linear attention / SSM / recurrence.** Katharopoulos et al. (2020) **Linear attention / "Transformers are RNNs"** (`Σkvᵀ`,`Σk`,`qᵀΣkv/(qᵀΣk)`; unnormalized linear attention counts exactly; bounded needs nonneg key); **FlashAttention** (Dao et al. 2022) + **online softmax** (Milakov & Gimelshein 2018) `(m,l,acc)` monoid; **`mem` matrix-state = prototype `#6`.** **DeltaNet** (Schlag et al. 2021; `arXiv:2406.06484`); **Gated DeltaNet** (Yang et al. 2025); **RWKV** + **RWKV-7 "Goose"** (Peng et al. 2023/2025); **Mamba** `arXiv:2312.00752`; **Mamba-2 / SSD** `arXiv:2405.21060`; **S4**; **LSTM** (Hochreiter & Schmidhuber 1997; **unbounded counting / k-counter**; Weiss et al. `arXiv:1805.04908`; Siegelmann 1994; Fischer et al. 1968); **xLSTM**. **Log-Linear Attention `arXiv:2506.04761`** (Guo, Yang, Goel, Xing, Tri Dao, Kim; **Fenwick-tree partitioning**; `O(NlogN)`/`O(logN)`; hierarchical `λ`; chunked; `Mamba-2`/`Gated DeltaNet`; `github.com/HanGuo97/log-linear-attention`; "not necessarily best"; **matches prototype `#6` + this FLM reframe**). **Hybrid attention+SSM**: Jamba, Qwen3-Next, Zamba2, Kimi Linear, MiniMax-01, Griffin, Nemotron-H. **`mamba-ssm`, `flash-linear-attention`.**

**GTFormer / LimeTree / this repo.** **GTFormer `arXiv:2610.37524`** (Fink; **Prop. 1 convex hull; 8 selection tasks; no counting**; causal variant spec `gtformer_causal_implementation_spec.md`); **LimeTree `arXiv:2611.30934`** (Fink; **LM follow-up; bounded `tanh`-residual `RMSNorm`; `mean‖max` quad-tree; multi-scale memory; synthetic-KV co-training; KV selection**; title "Linear-Memory **Graph Neural Networks over Tree-Graphs**"; repo clean-room, upstream not vendored); §6 above; **SODA** `REPORT.md`, `results/`. **SODA novel: convex can't count + free additive merge + `(M,z,c)` Fenwick.**

**Counting.** `arXiv:2407.15160` **When Can Transformers Count to n?** (histogram `d≥m`; **CountAttend inverse counts `1/c` + Inversion MLP `Ω(n)`**; Welch; LSTM/IRNN vs GRU); `arXiv:2407.11542` (histogram; relation/inventory; `+softmax`/`BOS`); `arXiv:2610.16653` **Counting with Attention and LayerNorm** (unnormalized linear counts exactly; softmax `B_min~L^{3/4}`/`L`/`L^{3/2}`; **learned post-norm; classification readout bounded; bare pre-norm cap `e^{√d}`**); **ICLR 2025 *LANGUAGE MODELS NEED INDUCTIVE BIASES TO COUNT INDUCTIVELY*** (Chang & Bisk; traditional RNN trivial; **modular counting; stack mod-10**; **modern RNNs underperform**; PE); **mod `K mod 4`** (SODA S5); **inverse-counts** (above; saturating richness/fractional moments streaming). **`arXiv:1805.04908`.**

**Norms / readout / scaling / hardware.** **RMSNorm**, **LayerNorm**, pre-norm residual, `ε`, `clamp(min=eps)`, **`φ(k)`,`φ(c)`**, learned gain; `tanh`; saturating `c/(1+c)`; `log1p`; `min(C,·)`; `mod k`; **GPT-2 `N(0,0.02)` init** (SODA `logits-std≈√d→loss≈90` bug; §4); **SwiGLU**, **GELU**, **RoPE**, `BOS`, weight tying; `O(N log N)/O(N²)`; `O(log N)`; padding; **fp32/bf16**; **MPS (Apple Silicon; no `torch.compile`/bf16; no FlashAttention; CUDA-only excluded; §4/§9)**; **MQAR Arora et al 2023/2024; RULER/NIAH Hsieh 2024**; §7. **Not citing unverified Google ResearchGate/YouTube links or invented arXiv IDs.**
