# SODA

**Public repo:** https://github.com/rbf22/soda  
**Report:** https://github.com/rbf22/soda/blob/main/REPORT.md

A clean-room implementation and evaluation of a **causal, per-token GTFormer-style
tree-mixer language model**. SODA tests whether tree message passing (balanced
binary tree contraction + Fenwick prefix broadcast) is a viable replacement for
attention in an autoregressive LLM.

The design and evaluation plan come from `gtformer_causal_implementation_spec.md`
(Rev 3), which analyzes *GTFormer* (arXiv:2610.37524v1).

## Status

- **M1 (causal model + tests) — DONE.** Gate G0 passed: **152/152 tests** across
  convex/sum/tanh merges, including bf16/fp16, long-T decode, gradcheck, activation
  norms, and checkpoint resume (`PYTHONPATH=src python3 -m pytest`).

## Layout

```
src/gtcausal/        clean-room causal model (config, tree, backpointer, model, decode)
src/baselines/       matched baselines (Transformer++, sliding window, Mamba-2, ...)
src/synthetic_stress/  Phase 0 synthetic stress tests (S1–S7)
tests/               unit tests (§4.6)
configs/             training configs (tierA / tierB)
scripts/             train.py, eval_*.py, bench_*.py
docs/                upstream_audit.md and other notes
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

MIT — see [LICENSE](LICENSE).
