# SODA

[![tests](https://github.com/rbf22/soda/actions/workflows/tests.yml/badge.svg)](https://github.com/rbf22/soda/actions/workflows/tests.yml)

**Public repo:** https://github.com/rbf22/soda  
**Report:** https://github.com/rbf22/soda/blob/main/REPORT.md  
**Standalone finding:** https://github.com/rbf22/soda/blob/main/docs/fenwick_language_model.md

A clean-room implementation and evaluation of a **causal, per-token GTFormer-style
tree-mixer language model**. SODA tests whether tree message passing (balanced
binary tree contraction + Fenwick prefix broadcast) is a viable replacement for
attention in an autoregressive LLM.

**Reframed as a *Fenwick Language Model (FLM)*:** `sum_rmsnorm` causal Fenwick tree
+ matrix-valued Fenwick associative memory `mem` (`A=I`; `associative_mem_mode="fenwick"`
**shipped default**; `"global"` mathematically equivalent + measured faster — recommended
for new runs; both modes share the `O(log N)` / `O(1)`-amortized decode; optional `(M,z,c)` count register; optional
local64) — sub-quadratic, `O(log N)`, exact recall + counting. See
[docs/fenwick_language_model.md](docs/fenwick_language_model.md) and `REPORT.md`.

## Key finding

The paper's convex merge (Proposition 1) keeps the root in the leaf convex hull —
great for norm stability, but it makes the tree a **selection/mean primitive that
cannot count**. An **additive merge restores counting at zero extra FLOPs**, but loses
long-range selection at 2k–8k. The honest result is a **trade-off**, and it motivates
a hybrid. See [docs/fenwick_language_model.md](docs/fenwick_language_model.md) for the evidence and limitations.

The design and evaluation plan come from `gtformer_causal_implementation_spec.md`
(Rev 3), which analyzes *GTFormer* (arXiv:2610.37524v1).

## Status

- **M1 (causal model + tests) — DONE.** Gate G0 passed: **222/222 tests** (was 152) across
  convex/sum/tanh merges, including bf16/fp16, long-T decode, gradcheck, activation
  norms, and checkpoint resume (`PYTHONPATH=src python3 -m pytest`).
- **Smoke LM (3 seeds, 600 steps):** GT **6.774±0.048** vs Transformer++ 6.818±0.010
  and sliding-window 6.813±0.010 — competitive/slightly ahead, higher variance.

## Layout

```
src/gtcausal/        clean-room causal model (config, tree, backpointer, model, decode)
src/baselines/       matched baselines (Transformer++, sliding window, Mamba-2, ...)
src/synthetic_stress/  Phase 0 synthetic stress tests (S1–S7)
tests/               unit tests (§4.6)
configs/             training configs (tierA / tierB / tierC 1B)
scripts/             train.py, eval_*.py, bench_*.py
docs/                fenwick_language_model.md, fenwick_language_model.md, fenwick_language_model.md, fenwick_language_model.md, ...
results/             raw JSON/CSV per run
REPORT.md            final report
```

## Running the tests

```bash
PYTHONPATH=src python3 -m pytest -q
```

## Environment

Developed on Apple M2 (MPS, no CUDA). Tier A/B pretraining is infeasible on this
hardware; see REPORT.md for what would need a real GPU.

## License

MIT with an added No-Claude restriction — see [LICENSE](LICENSE).
