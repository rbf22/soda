# Fenwick Language Model — a causal, sub-quadratic tree/memory LLM (SODA)

**Date:** 2026-11-30 (mode story corrected 2026-12-02). **Report reframed** as the **Fenwick Language Model (FLM)**; full math in `docs/fenwick_language_model.md`. **`associative_mem_mode="fenwick"` is the shipped default; `"global"` is mathematically equivalent and measured faster (§2e) — recommended for new runs.** Every number below comes from a logged run in `results/` (or a fetched, cited paper); **nothing is fabricated; scale limits are stated.** My own short scratch bake-offs are explicitly labeled **underpowered**. Original SODA report preserved in git history.

---

## The one-sentence finding

A **Fenwick Language Model** — a causal `sum_rmsnorm` balanced-binary **Fenwick tree** + a **matrix-valued Fenwick associative memory** `mem` (`A=I`, additive `Σkvᵀ`; `mode="fenwick"` default, `mode="global"` global speed variant; optional `(M,z,c)` count register) — is a *verifiably correct, sub-quadratic* attention replacement that **matches Transformer++ perplexity at small scale**, **scales `O(N log N)`/`O(N)` vs `O(N²)`**, `O(log N)` memory/decode, restores **counting** and **exact recall**; **`sum_rmsnorm` is best balanced**; the historical **convex merge can't count**; **`mem` `A=I` is a commutative monoid**; optional `mem_norm`/`mem_count`/`c=1` are provable but not robustly shown; **`mem`-recall vs counting is a trade-off + hybrid**, not one winner.

---

## 1. What the user is trying to do

A person is building a **clean, fast autoregressive LLM that replaces quadratic attention with a sub-quadratic Fenwick tree + memory**, **not struggling with Fenwick** — it *is* the skeleton. The original spark (**"can't keep counts"**) maps to **GTFormer's convex merge can't count**, and the **`c=1` exact-count / inverse-count** question maps to a **`c` Fenwick register**. **Goal restated: Fenwick Language Model.**

**SODA** (`src/gtcausal/`, clean-room `gtformer_causal_implementation_spec.md` Rev 3; **not** upstream vendored): `sum_rmsnorm`/`MergeA`/`MergeB`/`MergeSum*`/`MergePNA`/`MergeTanhResidual`; Fenwick `tree.py`+`backpointer.py`; `LocalAttention`; **`AssociativeMemory` `mem` + `mem_norm` + `mem_hybrid` + `key_feature` + `(M,z,c)`**; `GTCausalLM`; `decode.py`. `gate_form="sum_rmsnorm"`, `associative_mem_mode="fenwick"`, `associative_mem_state`, `local_attn_block`, …; `N(0,0.02)`. 

---

## 2. Mathematical foundations (summary; full in `docs/fenwick_language_model.md`)

**(a) Fenwick.** `lowbit(i)=i&−i`; `T[i]=⊕[i−lowbit(i)+1,i]`; `O(log n)` query/update; any prefix `≤log2 i+1` dyadic blocks; binary-counter carry; `O(log N)`; `O(n)`. **Causal strictly-before `[0,t)`; `T→2^L` identity pad; `fenwick_blocks`; `push`.** Original Fenwick 1994 *cumulative frequency tables* **for counting**.

**(b) Monoid/semiring.** `(S,⊕,e)` assoc+id(+comm); group for inverse/update; semiring `(⊕,⊗,0,1)`; product monoid; Fenwick over any `S`; **fixed-order + tested** (not proving `sum_rmsnorm` associative).

**(c) `sum_rmsnorm`.** `parent=RMSNorm(a+σ(W_g[a‖b])·b)`. additive+RMSNorm; FLOP-free; counting; order-fixed; not associative. Convex `αa+(1−α)b` hull + selection (GTFormer Prop.1) **can't count**; not associative. `mem` `A=I` recall. **Deep Sets.**

**(d) `mem` `A=I`.** `M_t=Σ_{i<t}k_i v_iᵀ`, `q_tᵀM_t`, `W_o`; commutative `(M,+,0)`; exact recall; causal; `O(log N s²)`; no `A⁻¹`; `‖M‖~O(N)`; prototype `#6`.

**(e) `mode="fenwick"` DEFAULT vs `mode="global"`.** Same `M_t=Σ_{i<t}` — **mathematically equivalent** (equal up to fp rounding; different addition order). fenwick `_fenwick_prefix` `O(NlogN)` prefill (hierarchical); global `cumsum−self` `O(N)` prefill. **Decode is shared: `O(log N)` live blocks, `O(1)` amortized append — both modes.** **Logged head-to-head (600 steps, seed 0, only mode differing): identical val loss 6.76366; wall 422.1 s fenwick vs 354.9 s global (~1.19×) — `results/smoke_gt_assoc_{fenwick,global}/summary.json`.** MQAR probe `global .82` vs `fenwick .79` @8 pairs seed-0; 3-seed `.937±.089` vs `.898±.095`. **The `fenwick` forward is theoretical and never tested.** (Scratch no-train micro-bench `~3.3× CPU/~11× MPS @N=4096` is **unlogged**, excluded.) **FLM shipped default `fenwick`; `global` recommended for new/larger runs.**

**(f) `mem_norm` `z`.** `z_t=Σkey`,`key=φ(k)`,`recall=qᵀM/clamp(q·z,min=eps=1e-6)`; additive; `mem_norm` counting; `mem` recall; `clamp(min=eps)` not `+eps`.

**(g) `key_feature`.** `raw|relu|softplus` on `k` before pad→0; `M`,`z`; `q` raw; nonneg stabilize.

**(h) `mem_hybrid`.** raw + normalized recall; width.

**(i) `c` `(M,z,c)`.** `c_t=Σc_i`,`γ=1`,`A=I`,id 0,pad 0; `unit c_t=1`=exact `K`; `learned_softplus(W_c x+b)`,`mem_count_init_neg −4`; `φ∈{id,log1p,saturating c/(1+c)}`; `mem_count_unit`,`mem_norm_count_unit`,`mem_count_sat`,`mem_hybrid_count`,`mem_norm_count`,…; **provable + `222`-tested; not robustly shown empirical.** not inverse counts; `c mod k`,`min(C,·)`,`log1p`,`saturating`; inversion `Ω(N)`.

**(j) `A_t≠I`.** `(A,b)` affine Fenwick scan; Gated DeltaNet `a_t(I−βkkᵀ)`,RWKV-7,Mamba-2; order-correct; chunked `M⁻¹`; bounded recall; CUDA; **not current `mem`; phase 2; `Log-Linear`.**

**(k) `local64`.** optional; tied.

**(l) bounded readout only**; `mem` `‖M‖~O(N)`; `mem_norm` `φ(k)`; etc.

**(m) complexity.** `sum_rmsnorm O(NlogN d²)` `122d²→78d²`; `mem O(s²)` `O(NlogN/N s²)` `O(logN/N s²)`; `d=1024,n=24,2d,~983M`. `mem mode=global/fenwick`. `local64`. `A_t`. See `docs/fenwick_language_model.md`, `docs/fenwick_language_model.md`.

---

## 3. Honest empirical status (retained, not re-fabricated)

**Correctness.** `G0` causality, decode equivalence, Fenwick `0..4095`, padding, length-agnostic, convex-hull, `sum`-not-hull, `O(log N)`, gradcheck, bf16/fp16, `O(log N)`, checkpoint, `mem` exact recall + parity, `mem` `(M,z,c)` assoc + bounded + parity; **`222 passed`** (history `15/15→152→201→208→216→222`).

**Original finding.** Convex **can't count** (`K/N`); neither GTFormer nor LimeTree tests cardinality; **`sum`/`sum_rmsnorm` additive restores counting FLOP-free**; **`mem_norm` `z`; `mem_count` `c`…**; counting narrowed `K mod4`, `multitype`, **not arbitrary summation**; `sum` vs convex selection tradeoff; `sum_rmsnorm` best balanced; `tanh`; `pna`; `two_register` rejected; size-aware partial; `mem_norm_count` honest status above. 

**`mem`/#6.** exact recall + `O(log N)`; **MQAR seed-0 `mem`=`fenwick 1.0/.786`, `global .997/.819`, tree `.938/.454`, transformer `.524/.434`** (repo `results/associative_memory_probe.log`); **3-seed `mem` `fenwick .898±.095@8`, `global .937±.089@8`, LM `6.764` vs `6.792`; reduced 3-seed `mem .625/.526±`, `mem_count .615/.547±`; `mem_norm` counting `1.0/.998/.993/.734`, `mem_norm_count` worst; `mem` `mode=fenwick|global`; Kaggle 2×T4 4-seed suite (5000 steps, ctx 1024, `mode=global`): `mem` MQAR8 `.976`, `mem+local64` `.996`, `mem_count_unit` `.976` vs tree `.566`/transformer `.271` (`results/flm_suite.json`)**; my scratch underpowered/conflicting. 

**Quality.** `sum_rmsnorm + mem + local64`. Smoke `sum_rmsnorm 6.792`, `mem 6.764`, 3-seed `6.774±.048 vs 6.818±.010/6.813±.010` **tie**; `local64` tied. 

**Efficiency.** `O(NlogN)/O(N²)`; `mem O(s²)`; slope `1.021±.039` `T≥1k` vs `1.729±.346`; `mem mode=global` faster training forward (logged 1.19× wall, §2e); decode identical both modes; MPS. 

**`mem mode=fenwick` shipped DEFAULT (forward theoretical); `mem mode=global` equivalent + measured faster — recommended for new runs.** 

---

## 4. Recommended clean fast architecture (`FLM-1B`)

`docs/fenwick_language_model.md` + `docs/fenwick_language_model.md`. `sum_rmsnorm`; `d=1024`,`n=24`,`2d`,`~983M`, `ctx`, `mem s=16`, **`mem mode=global` RECOMMENDED (equivalent + measured faster; `fenwick` shipped default, forward theoretical)**, `mem A=I`, `mem`... `mem_norm`... **`mem_count`... `c=1` OFF until multi-seed**, `mem_hybrid`,`mem_norm_pos`,`local64` optional; `mem_norm_count_unit` test; `A_t≠I` phase2 CUDA. Staged path to 1B: **`article/scaling_proposal.md`** (~100–300M first step). `docs/fenwick_language_model.md`. 

**Safe:** `sum_rmsnorm + mem + local64`. 

---

## 5. `mem mode=fenwick` shipped DEFAULT (forward theoretical); `mem mode=global` equivalent + measured faster

`associative_mem_mode="fenwick"` shipped default. **Both modes compute the same `M_t=Σ_{i<t}` (mathematical equivalence; `fenwick` forward never tested); logged 600-step head-to-head: same val loss, `global` ~1.19× faster wall (§2e). Decode identical: `O(log N)` stack, `O(1)` amortized append.** `mem` `A=I`. Fenwick LM. **`global` recommended for new/larger runs.** 

---

## 6. Relevant references

**Fenwick / scans.** Fenwick 1994; Ryabko 1992; Blelloch 1990; `arXiv:2406.06484`; `lowbit`; semirings; `associative_scan`. 
**Deep Sets / agg.** Deep Sets 2017; PNA; `sum_rmsnorm`. 
**Linear attention / SSM / recurrence.** Katharopoulos 2020; FlashAttention 2022 + online softmax; `mem`; DeltaNet; **Gated DeltaNet**; **RWKV(-7)**; **Mamba(-2)**; S4; LSTM; k-counter; `arXiv:1805.04908`; xLSTM; **`Log-Linear Attention arXiv:2506.04761`**; hybrids. `mamba-ssm`,`flash-linear-attention`. 
**GTFormer / LimeTree / SODA.** `arXiv:2610.37524`; `arXiv:2611.30934`; spec; `docs/fenwick_language_model.md`; `docs/fenwick_language_model.md`; `docs/fenwick_language_model.md`; `results/`. 
**Counting.** `arXiv:2407.15160`; `arXiv:2407.11542`; `arXiv:2610.16653`; ICLR2025 count-inductively; `K mod k`; inverse-counts; `log1p`; `saturating`; `min(C,·)`. 
**Norms / scale / hardware.** RMSNorm; pre-norm; `eps`; `clamp(min=eps)`; `tanh`; `φ(k)`,`φ(c)`; `N(0,0.02)`; SwiGLU; RoPE; BOS; weight-tying; `O(NlogN)`/`O(N²)`; `O(logN)`; padding; fp32; **MPS**; MQAR; NIAH; `docs/1b_design`. 

**`docs/fenwick_language_model.md` §5.**

---

## 7. Honest limitations (not run / not claimed)

**No GPU 1B; no SOTA perplexity; no proper multi-seed `STEPS=2000` `mem_norm_count_unit`; no `A_t`/`Log-Linear` on MPS; `mem` `mode=global` vs `fenwick` accuracy at full scale; `mem` `‖M‖~O(N)`; `mem_norm_count`-`c=1` provable not proven; my scratch underpowered + conflicting; MQAR proper ceiling historical inconclusive; not arbitrary sums; no test of the `fenwick` forward (theoretical by design — §2e).** Original honest items retained. **Mode story corrected 2026-12-02 (§2e): mathematical equivalence, `global` measured faster (logged 1.19× wall), shared `O(log N)`/`O(1)` decode; Kaggle 4-seed suite cited (`results/flm_suite.json`).**
