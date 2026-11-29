# Changelog

## 2026-11-29 — Review rigor + public release
- 152/152 tests; G0 parametrized over convex/sum/tanh.
- bf16/fp16, CPU↔MPS parity, 2k sum decode, gradcheck, activation norms, checkpoint resume.
- Seeded counting ablation: width + curriculum matter; extra depth not required.
- Multi-type counting restored by sum; varied-range sums remain harder.
- Selection to 8k reveals the trade-off: convex wins routing, sum wins counting.
- Three-seed smoke: GT 6.774±0.048 vs B1 6.818±0.010 / B2 6.813±0.010.
- Loss-by-position: no long-range advantage over local-only control yet.
- Public repo, MIT license, CI, standalone finding, Lambda grant application, 1B design.

## 2026-11-28 — Core results
- Causal per-token tree-mixer + incremental decode (15/15 original tests).
- Phase 0: convex merge is selection-only; neither paper tests cardinality.
- Smoke LM ties Transformer++ at small scale.
- Efficiency: O(T·log T) vs O(T²), crossover ~T=1–2k at d=128.
- Paper validation (GTFormer + LimeTree); additive merge identified as free counting fix.
- 1B design (~983M params) and launch script prepared.
