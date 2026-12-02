# Fenwick Language Model (FLM)

**Reframe of SODA.** Not "convex tree + attention replacement" but a **causal, sub-quadratic LLM whose memory *is* Fenwick.** One algebraic skeleton, one (or two) memory modes, exact recall **and** counting, ordered and bounded, `O(N log N)`/`O(N)` prefill, **`O(log N)` decode state in *both* modes (shared stack; `O(1)` amortized append)** — no `O(N²)`, no graph/edge-list GNN, tensor-core-friendly.

```
Fenwick Language Model (FLM)
  = sum_rmsnorm causal Fenwick tree                 (routing + counting; order-fixed; tested)
  + matrix-valued Fenwick associative memory mem    (A=I additive; exact recall; O(log N))
       mode = "fenwick"   (DEFAULT; hierarchical O(N log N) prefill — forward THEORETICAL, never head-to-head tested)
       mode = "global"    (one cumsum, O(N) prefill — mathematically equivalent, MEASURED faster)
       decode is shared by both modes: O(log N) live blocks, O(1) amortized append per token
  + optional exact-count product register c=1       (mem_norm_count_unit; (M,z,c); provable; NOT yet proven empirically)
  + optional local64 hybrid                          (block-causal local attention; perplexity-tied; cheap)
```

**Defaults.** `gate_form="sum_rmsnorm"`, `associative_mem_state>0`, `associative_mem_mode="fenwick"`, `A=I`, `mem_norm`/`mem_count` **off**, `local_attn_block=0→64 optional`, fp32 on MPS, no `torch.compile`, no CUDA-only kernels. **`associative_mem_mode="global"` is the measured-faster equivalent (§2.5): same sums, same decode, faster training forward — recommended for new/larger runs; `fenwick` remains the shipped default (mode is config-only, not saved in checkpoints).**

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

### 2.3 The tree merge `sum_rmsnorm` (routing + counting; order-fixed)

```
g      = σ(W_g[a‖b]) ∈ (0,1)^d
parent = RMSNorm_d( a + g·b ),   RMSNorm(x)=x·rsqrt(mean(x²)+eps)·w
```
Additive (counting; **Deep Sets** sum-pooling universal) + unit-RMS bounded + **FLOP-free**; **not associative**. (Plain **`mem` needs no tree-`mem_norm`... `mem` `A=I`.) **The original convex `αa+(1−α)b` `MergeA/B` is convex-hull bounded (**GTFormer Prop. 1**) + selection but **cannot count** and **not associative**; that's SODA's central finding.**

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

- **Equivalence is mathematical, not measured.** Both layouts compute the exclusive prefix sum of the same leaves, so they agree as matrices up to floating-point rounding. **No head-to-head test compares the two forward paths — the `fenwick` forward is theoretical, never tested directly.** What *is* tested is each mode's own parallel↔decode agreement (tol 1e-4, `tests/test_associative_memory.py`).
- **Measured (logged):** head-to-head training run — same data, seed 0, 600 steps, architecture, only `associative_mem_mode` differing — **identical val loss (6.76366 both), wall 422.1 s `fenwick` vs 354.9 s `global` (~1.19× faster)**: `results/smoke_gt_assoc_fenwick/summary.json` vs `results/smoke_gt_assoc_global/summary.json`. MQAR probe: `global` 0.82 vs `fenwick` 0.79 @8 pairs (seed 0); 3-seed `0.937±0.089` vs `0.898±0.095` (`results/associative_memory_probe.json` + `results/assoc_memory_mqar_seeds.json`).
- **Unlogged scratch, excluded from claims:** no-train forward micro-bench `global` ~3.3× CPU / ~11× MPS at N=4096 came from a scratch benchmark, **not** a `results/` file — directional only.
- **Recommendation for new/larger runs: `mode="global"`** — same sums, faster prefill, identical decode. `fenwick` stays the shipped default for compatibility.

### 2.6 `mem_norm` (`z`-normalized readout; optional)

`z_t=Σ_{i<t}key_i`, `key=φ(k)`. `recall_t = q_tᵀM_t / clamp( q_t·z_t , min=eps )`, `eps=1e-6`. Additive `z`; `O(s)`; readout width `+s`. **`mem_norm` counting edge; hurts signed-key recall; `mem` recall best.**

### 2.7 `key_feature φ(k)` (`raw|relu|softplus`)

`key=φ(k)` for `M`,`z`, applied **before padding→0**; `q` not φ'd. **nonneg key** stabilizes denominator; **`raw` best recall.**

### 2.8 `mem_hybrid` (optional)

concat `[ raw=qᵀM , qᵀM/clamp(q·z,min=eps) ]`; width `2s(+1)`. recall+counting hedge; not proven.

### 2.9 `c` exact count register (`mem_count`, `mem_norm_count`, `c=1`, …) — **`(M,z,c)` product Fenwick monoid**

Separate scalar, **`γ=1`,`A=I`, id `0`, `c_t=0` padding, never normalized inside**, `O(1)`, readout `φ`:
```
c_t = Σ_{i<t} c_i
c_i = 1 (real)/0 (pad)                        if count_mode="unit"             → c_t = t  (EXACT integer K)
    = softplus(W_c x_i + count_init_bias)     if count_mode="learned_softplus"   (W_c no-bias; bias −4 mem_count_init_neg; default 0)
φ(c) ∈ { identity , log1p(c) , c/(1+c) [saturating, bounded[0,1)] }             extra readout column (width +1)
```
**Provable + `222`-tested** (`mem_count_unit`, `mem_norm_count_unit`, `mem_count_sat`, `mem_hybrid_count`, …). **`c=1` unit = exact `K`; NOT "inverse counts."** **Empirical: NOT robustly shown to improve trained recall/counting** in my scratch; `mem_norm`-counting comes from `z`, not `c`; `mem_norm_count` not shown better. **`c` is provable, off-by-default, re-test multi-seed.** *(Your original inverse-counts intuition: `φ(c)`/`saturating` readout-time bounded; `1/(1+c)`,`c/(1+c)`,`k^{-c}`,`log1p` readout-only, not inside; `k^{-c}` `×`-register; inversion `Ω(N)`; `K mod k`; `min(c,C)`.)*

### 2.10 `A_t ≠ I`: `(A,b)` affine Fenwick scan (**phase 2; not in current `mem`**)

`S_t = A_t S_{t-1} + b_t`, `b_t=β_t v_t k_tᵀ`. **Gated DeltaNet** `A_t=a_t(I−β_t k_t k_tᵀ)`, **RWKV-7** `(diag(w)−(a⊙κ)κᵀ)`, **Mamba-2** `a_t I`. **Order-correct** combine (verified numerically):
```
right-affine S←SA+b: (A_L,b_L)⊕(A_R,b_R)=(A_L A_R, b_L A_R + b_R)
left-affine  S←AS+b: (A_L,b_L)⊕(A_R,b_R)=(A_R A_L, A_R b_L + b_R)
```
bounded recall + `γ=1` counting + `z,c` in a `(A,B,z,c,r)` product; **practical `O(N log N s³)` naive → chunked `O(N s²)+O(N s³/C)`, `A⁻¹`,`tril`,`M⁻¹`, scan-across-chunks; CUDA kernels; NOT MPS.** `mem` `A=I` simpler + faster + proven. **Out-of-box `Log-Linear Attention`.**

### 2.11 `local64` (optional)

block-causal SDPA in 64-blocks + RoPE; no cross-block; `O(N·block)`; tree/`mem` global; `#4` tied; optional.

### 2.12 `mem` `A=I` FLM semiring vs `mem`... and boundedness

`mem` `A=I` commutative + exact; `sum_rmsnorm` order-fixed + RMSNorm-bounded; `mem_norm` `z`-norm; `c` `σ=1`; **accumulate additively inside; bound at readout** (`RMSNorm`,`tanh`,`clamp(min=eps)`,`φ`,`saturating`,`mod k`,`min(C,·)`); `mem` `‖M‖~O(N)`. **`mem_count...`...`mem_norm_count`...** honest above.

---

## 3. Complexity summary

`d`,`s`,`N`,`block`. `mem s²`. `sum_rmsnorm ~122d²→78d²`, `n_layers`, `4d→2d`, shared levels, no expander, weight-tying (`docs/1b_design`). `mem` `+O(s²)/tok`, `+W_o`. `mem` prefill `mode=global O(N s²)` vs `mode=fenwick O(N log N s²)`; **decode `O(log N s²)` both modes (shared stack, `O(1)` amortized append)**. `mem_norm +z O(s)`, `key +O(s)`, `c +O(1/N s...)`, `hybrid +width`, `A_t` `+scan`. `local64 +block`. Full table in `REPORT.md` / prior notes. **Sub-quadratic; no `O(N²)`.**

---

## 4. Clean minimal implementation (recommended)

```
sum_rmsnorm + mem(A=I) + local64?   ; mem mode="global" RECOMMENDED for new runs (equivalent + measured faster) ; mode="fenwick" shipped default (forward theoretical)
strictly-causal [0,t); identity pad after projection; Fenwick lowbit/carry; shared levels; RMSNorm; SwiGLU; pre-norm residual
weight-tied head; N(0,0.02) init; fp32 (MPS); no torch.compile; no bf16; no CUDA-only
(off: mem_norm, key_feature, mem_hybrid, mem_count/unit/sat, mem_norm_count*, mem_hybrid_count, A_t≠I)
```
**Provable core + tested + measured; honest `mem`-recall vs `mem_norm`-counting; `c=1` provable-but-unproven; phase-2 `A_t`.**

---

## 5. References

**Fenwick / scans / semirings.** Fenwick (1994) *A New Data Structure for Cumulative Frequency Tables*, Software Practice & Experience (Peter M. Fenwick; **repo notes citation details "from memory; verify"**); Ryabko (1992); Blelloch (1990) *Prefix Sums and Their Applications*; associative-scan / `associative_scan`; **"first-order recurrence" + matrix add/mul scan** (`arXiv:2406.06484`); product/semiring monoids; `lowbit=i&−i`. (Not "Peter Fenwick + Elisabeth Fink" mashup; Fenwick≠LimeTree author.)

**Deep Sets / aggregation.** Zaheer et al. (2017) **Deep Sets** (sum-pooling universal; mean not); **PNA** (`mem_pna`); convex hull; **`sum_rmsnorm`.**

**Linear attention / SSM / recurrence.** Katharopoulos et al. (2020) **Linear attention / "Transformers are RNNs"** (`Σkvᵀ`,`Σk`,`qᵀΣkv/(qᵀΣk)`; unnormalized linear attention counts exactly; bounded needs nonneg key); **FlashAttention** (Dao et al. 2022) + **online softmax** (Milakov & Gimelshein 2018) `(m,l,acc)` monoid; **`mem` matrix-state = prototype `#6`.** **DeltaNet** (Schlag et al. 2021; `arXiv:2406.06484`); **Gated DeltaNet** (Yang et al. 2025); **RWKV** + **RWKV-7 "Goose"** (Peng et al. 2023/2025); **Mamba** `arXiv:2312.00752`; **Mamba-2 / SSD** `arXiv:2405.21060`; **S4**; **LSTM** (Hochreiter & Schmidhuber 1997; **unbounded counting / k-counter**; Weiss et al. `arXiv:1805.04908`; Siegelmann 1994; Fischer et al. 1968); **xLSTM**. **Log-Linear Attention `arXiv:2506.04761`** (Guo, Yang, Goel, Xing, Tri Dao, Kim; **Fenwick-tree partitioning**; `O(NlogN)`/`O(logN)`; hierarchical `λ`; chunked; `Mamba-2`/`Gated DeltaNet`; `github.com/HanGuo97/log-linear-attention`; "not necessarily best"; **matches prototype `#6` + this FLM reframe**). **Hybrid attention+SSM**: Jamba, Qwen3-Next, Zamba2, Kimi Linear, MiniMax-01, Griffin, Nemotron-H. **`mamba-ssm`, `flash-linear-attention`.**

**GTFormer / LimeTree / this repo.** **GTFormer `arXiv:2610.37524`** (Fink; **Prop. 1 convex hull; 8 selection tasks; no counting**; causal variant spec `gtformer_causal_implementation_spec.md`); **LimeTree `arXiv:2611.30934`** (Fink; **LM follow-up; bounded `tanh`-residual `RMSNorm`; `mean‖max` quad-tree; multi-scale memory; synthetic-KV co-training; KV selection**; title "Linear-Memory **Graph Neural Networks over Tree-Graphs**"; repo clean-room, upstream not vendored); `docs/paper_validation.md`; **SODA** `docs/finding.md`, `REPORT.md`, `results/`. **SODA novel: convex can't count + free additive `sum_rmsnorm` + `(M,z,c)` Fenwick.**

**Counting.** `arXiv:2407.15160` **When Can Transformers Count to n?** (histogram `d≥m`; **CountAttend inverse counts `1/c` + Inversion MLP `Ω(n)`**; Welch; LSTM/IRNN vs GRU); `arXiv:2407.11542` (histogram; relation/inventory; `+softmax`/`BOS`); `arXiv:2610.16653` **Counting with Attention and LayerNorm** (unnormalized linear counts exactly; softmax `B_min~L^{3/4}`/`L`/`L^{3/2}`; **learned post-norm; classification readout bounded; bare pre-norm cap `e^{√d}`**); **ICLR 2025 *LANGUAGE MODELS NEED INDUCTIVE BIASES TO COUNT INDUCTIVELY*** (Chang & Bisk; traditional RNN trivial; **modular counting; stack mod-10**; **modern RNNs underperform**; PE); **mod `K mod 4`** (SODA S5); **inverse-counts** (above; saturating richness/fractional moments streaming). **`arXiv:1805.04908`.**

**Norms / readout / scaling / hardware.** **RMSNorm**, **LayerNorm**, pre-norm residual, `ε`, `clamp(min=eps)`, **`φ(k)`,`φ(c)`**, learned gain; `tanh`; saturating `c/(1+c)`; `log1p`; `min(C,·)`; `mod k`; **GPT-2 `N(0,0.02)` init** (SODA `logits-std≈√d→loss≈90` bug; `docs/…`); **SwiGLU**, **GELU**, **RoPE**, `BOS`, weight tying; `O(N log N)/O(N²)`; `O(log N)`; padding; **fp32/bf16**; **MPS (Apple Silicon; no `torch.compile`/bf16; no FlashAttention; CUDA-only excluded; `docs/run_notes`)**; **MQAR `arXiv:…` Arora et al 2023/2024; RULER/NIAH Hsieh 2024**; `docs/1b_design`. **Not citing unverified Google ResearchGate/YouTube links or invented arXiv IDs.**

---

## 6. Honest status

**Provable + `222` tests.** Fenwick correctness (assoc+id(+comm)); `mem` `A=I` commutative monoid; exact recall; `mem_norm` structure; `c` exact additive `unit`=`K`; `saturating` bounded; `O(log N)` decode state + `O(1)` amortized append (**both modes share the stack**); padding; causality; **per-mode parallel↔decode** (tol 1e-4); `sum_rmsnorm` RMSNorm (not associative). **Cross-mode `Σ` equivalence is mathematical, not tested — no head-to-head test of the two forward paths (§2.5).** **`mem mode=fenwick` shipped default; `mem mode=global` equivalent + measured faster — recommended for new runs.**

**Empirical (repo, seeded).** `sum_rmsnorm` best balanced; LM **tie** + efficiency `O(NlogN)` + `mem` `6.764`; `mem` recall `0.90/0.94` 3-seed + `mem` `fenwick|global`; **Kaggle 2×T4 4-seed suite (5000 steps, ctx 1024, `mode=global`): `mem` MQAR8 `.976`, `mem+local64` `.996`, `mem_count_unit` `.976` vs tree `.566` / transformer `.271` (`results/flm_suite.json`)**; `mem_norm` counting; **`mem_norm_count`/`mem_count`/`c=1` NOT robustly shown**; `mem_hybrid` optional; `mem_norm_pos`; `mem_count_*`; `local64` tied; counting needs `d`+**cycled-N**+width, `K mod4`, **not arbitrary summation**; **`mem` `‖M‖~O(N)`.** 

**My scratch.** Underpowered `STEPS=200/250/500/800`, `seeds={0,1}`, `d`,`n`, tiny, `n_batches`; **conflicts; provisional; not authoritative.** `mem_count c=1` one hit didn't replicate. 

**Not run / not claimed.** GPU 1B; multi-seed full `STEPS=2000` `mem_norm_count_unit`; `A_t≠I`; `Log-Linear`; **full-scale (1B) `global`-vs-`fenwick` accuracy** (a 600-step logged head-to-head exists: same val loss, `global` 1.19× faster wall — §2.5) and **any head-to-head test of the `fenwick` forward (theoretical by design)**; perplexity edge; proper MQAR ceiling in all; **`fenwick` forward speed claim** (`global` faster prefill is the measured direction; the 3.3×/11× micro-bench is unlogged scratch).

---

## 7. Original inspiration

**GTFormer + LimeTree** (`arXiv:2610.37524`, `arXiv:2611.30934`, Fink; `gtformer_causal_implementation_spec.md` Rev 3); **SODA** clean-room; **Fenwick 1994**; **`mem` #6**; **`(M,z,c)`.** FLM = honest reframe. **No new results added here; docs only.**
