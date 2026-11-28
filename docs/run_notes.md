# Run notes

## Environment
- **Host:** Apple M2, 24 GB RAM, 8 cores; `torch 2.8.0`, MPS available, **no CUDA**.
- **Python:** system 3.9.6 (torch, tokenizers, transformers present); pytest installed locally.
- **Decision (§11.1):** M1 + smoke + stress tests on MPS/CPU. Tier A/B deferred to real GPU.

## §11 answers (recorded 2026-11-28)
1. Compute: **M1 + smoke + stress tests** on local MPS (no remote GPU).
2. Licensing: **clean-room only** (do not vendor/read upstream; upstream URL 404).
3. Use case: autoregressive LM (per spec), not encoder-only.
4. Data: **FineWeb-Edu slice** (streamed via HF datasets-server; GPT-2 BPE).
5. G−1 (synthetic stress) **non-blocking**: LM track proceeds regardless.

## Decisions & deviations from the spec
- `torch.compile` + bf16 are **not used**: MPS support is limited; smoke uses fp32.
- B3 (Mamba-2) / B4 (Gated DeltaNet) are **CUDA-only** (`mamba-ssm`, `flash-linear-attention`); not run on MPS. B1/B2 implemented in pure torch.
- Smoke tokenizer = GPT-2 BPE (50,257 → padded 50,304) per spec §6.
- Smoke model ≈5.9M params (d_model=96, n_layers=2) — slightly above the 3–5M target because the GPT-2 vocab (50,304 × 96) dominates the parameter count.
- Init fix: default PyTorch init gave logits std ≈ sqrt(d_model) ≈ 9.8 (init loss ≈ 90 vs ln(V) ≈ 10.8); switched to GPT-2-style N(0, 0.02) for Linear/Embedding. This affected **all** models equally.

## Runs
| Run | Command | Result |
|---|---|---|
| M1 unit tests | `PYTHONPATH=src python3 -m pytest -q` | 15 passed (Gate G0) |
| Smoke GT | `scripts/train.py --model gt ...` | see `results/smoke_gt/` |
| Smoke B1/B2 | `scripts/train.py --model b1/b2 ...` | see `results/smoke_b1|b2/` |
| Phase 0 stress | `src/synthetic_stress/stress.py` | see `results/synthetic_stress.json` |
