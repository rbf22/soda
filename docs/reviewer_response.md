Subject: Re: GTFormer report review — follow-up complete

Hi [Name],

Thanks for the detailed review. It caught several real issues — most importantly that
G0 was convex-only, the perplexity comparison was single-seed, and the counting result
confounded width/depth/curriculum. Here's what was already in the repo and what we changed.

## Already covered before the review

- **Exhaustive Fenwick test** for every `t` in 0…4095 (not sampled), plus prefix-block
  equivalence for L=0…11.
- Causality/padding/non-power-of-two coverage (partial: T=1,2,7,31,255,1000,2048).
- Full-sequence incremental decode vs parallel forward up to T=512 (convex only).
- B1 calls PyTorch `scaled_dot_product_attention`; on MPS this is **not guaranteed to be
  FlashAttention-class** and may materialize the T×T matrix.
- Loss curves were logged every 100 steps.
- Classifier counting evals already reached N=1024 (the LM probe only reached 256).

## Implemented in response

- **152/152 tests**, with G0 parametrized over convex/sum/tanh: causality, decode
  equivalence (with/without expander), padding, length-agnosticism, grad flow.
- fp16/bf16, CPU↔MPS parity, sum decode to T=2048 with a drift bound.
- Float64 gradcheck, activation norms (24-layer proxy + 4k leaf tree), batch independence,
  determinism, O(log N) decode-state assertion.
- Init regression, 1B YAML/meta config (~983M), checkpoint + optimizer + RNG resume.
- Synthetic task-generator label/overlap tests; deterministic per-config seeds in all probes.
- GitHub Actions CI (caught a missing NumPy dependency).

## What the new evidence changed

1. **Quality:** 3 seeds, GT **6.774±0.048** vs B1 **6.818±0.010** and B2 **6.813±0.010**.
   The 0.044 mean gap is smaller than GT's own std, so this is a **tie / no evidence of a
   quality difference**, not an edge. GT's higher variance comes from one better seed
   (6.719), not divergence.
2. **Counting (classifier-level):** `sum` restores multi-type counting
   (0.999/0.972/0.715 at N=64/256/1024 vs convex 0.38/0.29/0.28), but varied-range sums
   remain harder than convex. We narrowed the claim to *counting* and report the N1024
   drop explicitly.
3. **Scale/curriculum:** at d_model=128/2L, fixed-N learns 1.00 at N32 then collapses at
   N128/256; **cycled-N gives 1.00/1.00/1.00**. d_model=64 is insufficient; 2 layers
   suffice in this probe and 4 layers did not improve d=128. A d=256/4L point under the
   same seeded protocol is pending. The earlier "needs scale" statement was confounded.
4. **Selection:** at 2k–8k, convex stays at 0.74–0.76 while sum falls to 0.26 at 8k.
   **Sum wins counting; convex wins long-range routing.** We removed the unconditional
   "use sum" recommendation and now propose a hybrid comparison for the 1B run.
5. **Long-context LM:** loss-by-position at ctx=512 is flat, but the local-only window-128
   control is equally flat/slightly better. At loss ~6.8 this probe **lacks sensitivity**;
   no long-range advantage is demonstrated, but the probe cannot discriminate yet.
6. **Efficiency (3 repeats, batch=2, MPS):** full-range fwd-only slope **0.925±0.026**
   (GT) vs **1.617±0.109** (B1), but the sub-1 GT value is fixed-overhead dominated.
   Refitting only over **T≥1024** gives **GT 1.021±0.039** vs **B1 1.729±0.346**
   (B2 2.042±0.368). Throughput is ~2.9× at T=2048 and ~13× at T=4096; peak memory
   16.5GB vs 26.0GB. The earlier single-run 1.49 / ~45× figures were not repeatable
   and are superseded. B1 uses MPS SDPA, not FlashAttention; the crossover would move
   out on CUDA with flash kernels. B2's naive full mask is an unfair baseline.
7. **MQAR:** inconclusive. Even the Transformer stays near chance (0.070/0.064 vs 0.0625),
   so the task/readout setup fails the ceiling check; we do not use it as evidence.

Small items: fixed the `additve` typo and added a checkable token→word PPL conversion script.

## Deferred (with reasons)

- Proper MQAR: needs a simpler task or bilinear readout so the Transformer passes.
- Decode latency: needs an optimized decoder + KV-cache Transformer.
- Mamba-2 / Gated DeltaNet and CUDA parity: CUDA-only; no GPU locally.
- Longer training / real G1: pending GPU compute.

Public links:
- Repo: https://github.com/rbf22/soda
- Updated report: https://github.com/rbf22/soda/blob/main/REPORT.md
- Full triage/status matrix: https://github.com/rbf22/soda/blob/main/docs/review_followup.md
- Standalone finding: https://github.com/rbf22/soda/blob/main/docs/finding.md

Happy to address any remaining concerns.

Best,
[Your name]
