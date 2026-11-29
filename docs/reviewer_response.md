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
- B1 already uses fused `scaled_dot_product_attention`.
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
   Competitive/slightly ahead on average, with higher variance — not a decisive win.
2. **Counting:** `sum` restores multi-type counting (0.999/0.972/0.715 at N=64/256/1024),
   but varied-range sums remain harder than convex. We narrowed the claim to *counting*.
3. **Scale/curriculum:** at d_model=128/2L, fixed-N learns 1.00 at N32 then collapses at
   N128/256; **cycled-N gives 1.00/1.00/1.00**. d_model=64 is insufficient; extra depth
   is not required. The earlier "needs scale" statement was confounded.
4. **Selection:** at 2k–8k, convex stays at 0.74–0.76 while sum falls to 0.26 at 8k.
   **Sum wins counting; convex wins long-range routing.** We removed the unconditional
   "use sum" recommendation and now propose a hybrid comparison for the 1B run.
5. **Long-context LM:** loss-by-position at ctx=512 is flat, but the local-only window-128
   control is equally flat/slightly better. No long-range advantage is demonstrated yet.
6. **Efficiency (3 repeats):** fwd-only slope **0.925±0.026** (GT) vs **1.617±0.109** (B1);
   ~2.9× faster at T=2048, ~13× at T=4096; peak memory 16.5GB vs 26.0GB. B2's naive
   full-mask implementation is flagged as an unfair local baseline.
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
