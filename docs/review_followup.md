# Reviewer follow-up — triage and implementation log

Every recommendation is classified: **implement now**, **defer (reason)**, or
**discard (reason)**. Results and file links are added as work lands.

## Completed so far

- **152 tests pass** (`tests/`): G0 parametrized over A/sum/tanh; edge lengths;
  batch independence; determinism; O(log N) decode state; float64 gradcheck;
  fp16/bf16 + CPU/MPS parity; sum decode to T=2048 with drift bound; 24-layer
  activation-norm checks; init regression; 1B YAML/meta config; checkpoint +
  optimizer + RNG resume; synthetic task-generator labels/overlap.
- `train.py --resume` now restores model, optimizer, step, and RNG state.
- `bench_efficiency.py` now reports repeats (mean±std), peak memory, and slope SE.
- `scripts/limetree_ppl_conversion.py` makes the token→word PPL conversion checkable.
- **GitHub Actions CI is green** (CPU test suite on push/PR); it caught and fixed a
  missing `numpy` dependency.
- **Seeded ablation:** d_model=64/2L/cycled is not sufficient (0.716 @ N32,
  0.268/0.302 @ N128/256). At **d_model=128/2L**, fixed-N learns 1.00 @ N32 but
  collapses at N128/256, while **cycled-N gives 1.000/1.000/1.000**. Width + curriculum
  matter; extra depth is not required. **d_model=256 rows dropped at user request to
  save time**; the 64/128 grid is saved in `results/counting_ablation.json`.
- **Extended counting (seeded):** `sum` restores multi-type count (0.999/0.972/0.715)
  but varied-range sums remain harder than convex — claim *counting*, not arbitrary sums.
- **Loss-by-position (ctx=512):** GT is flat, but local-only window-128 is equally flat
  and slightly better at long positions — no long-range advantage demonstrated yet.
- **Selection at 2k–8k (seeded):** convex 1.00/0.76/0.74/0.76; sum
  0.85/0.51/0.32/0.26; tanh 0.999/0.58/0.51/0.51. **Sum wins counting but loses
  long-range selection; convex wins routing.** The 1B design now calls for a merge
  comparison / hybrid, not an unconditional sum default.
- **Three-seed smoke (600 steps):** GT 6.774±0.048, B1 6.818±0.010, B2 6.813±0.010.
  The mean gap is smaller than GT's std: **tie / no evidence of a quality difference**.
- **MQAR (d=96/3L/2000):** convex 0.089/0.071, sum 0.180/0.094, tanh 0.244/0.130,
  Transformer 0.070/0.064 (8/32 pairs; chance 0.0625). **Inconclusive** — the
  Transformer fails the ceiling check, so the task/readout setup is not valid yet.
- **Repeated/memory-aware efficiency (3 repeats, MPS):** GT fwd-only slope
  **0.925±0.026** vs B1 **1.617±0.109**; ~2.9× faster at T=2048, ~13× at T=4096;
  peak memory at 4096 **16.5GB vs 26.0GB**. B2's naive full mask is an unfair local
  baseline (artifact noted).

## Round 2 (second review)

- **Perplexity claim corrected:** 3-seed GT 6.774±0.048 vs B1 6.818±0.010 is a **tie /
  no evidence of difference**, not "slightly ahead"; the 0.044 gap is smaller than GT's
  std. The old 1200-step single-seed numbers are removed from the primary report.
- **Efficiency corrected:** full-range 0.925 slope is fixed-overhead dominated; over
  T≥1024, GT **1.021±0.039** vs B1 **1.729±0.346** (B2 2.042±0.368). The old 1.49 / ~45×
  figures are explicitly superseded. B1 is MPS SDPA, not FlashAttention; batch=2.
- **Fenwick test extended to 2^16**; slow-test marker added; CI now has a Python
  3.10/3.11/3.12 fast matrix plus a separate slow job.
- **Trivial control added:** balanced count tasks have chance-level majority baselines;
  varied-sum has a 0.35 majority floor. Transformer-pass counting control already exists
  in `probe_recall_count.py` (1.00 at train length).
- **Normalized sum variants added:** fixed 1/√2 scaling and RMSNorm-after-sum, to test
  whether normalization restores long-range routing before ruling sum out.
- **#1 size-aware convex (3 seeds):** selection preserved (2/3 seeds 1.00 through 8k;
  third 0.74–0.76), multi-type counting improves over plain convex, but single-type
  counting still collapses at N1024 (0.24/0.49/0.25). Cheap add-on, not a full fix.
- **#4 tree + local64 (3 seeds):** tree-only 6.774±0.048, convex+local64
  6.769±0.022, sum+local64 6.761±0.019. **Perplexity-tied**; local64 lowers variance,
  but the seed-0 improvement did not replicate. Candidate for local recall, not a
  confirmed quality fix.
- **#6 matrix-valued associative memory:** MQAR 8-pair over 3 seeds = Fenwick
  0.898±0.095, global 0.937±0.089, vs tree 0.454 / Transformer 0.434 (seed-0 controls).
  LM smoke 6.764 vs tree 6.792 (seed 0). **First robust capability win**; exact recall +
  decode parity + O(log N) state tested. Causal selection remains inconclusive
  (Transformer fails).
- **Multi-seed round 2 running:** counting key configs (3 seeds), extended counting
  (3 seeds), selection to 8k (3 seeds, including normalized sums), and one d=256/4L
  cycled counting point. Easier MQAR (4 pairs, higher LR, longer) queued.

## 1. G0 / precision / long decode

| item | decision | reason |
|---|---|---|
| G0 parametrized over convex/sum/tanh | implement now | recommended default was untested |
| long-T sum decode (1k–8k) + error growth | implement 1k–2k; defer 4k–8k | Python reference decoder too slow beyond 2k; optimize first |
| activation-norm growth under sum | implement (narrow deep proxy + 4k leaf tree) | full 1B too heavy for unit tests; 24L/d=64 catches depth issues |
| bf16/fp16 forward + decode | implement | CPU and MPS support both; CUDA deferred |
| CPU/MPS/CUDA parity | implement CPU↔MPS; defer CUDA | no CUDA hardware |
| convex-hull skip/invert for sum | implement explicit A/B hull + sum-not-bounded test | locks intended semantics |

## 2. Tree/Fenwick machinery

| item | decision | reason |
|---|---|---|
| Hypothesis Fenwick tests | discard | existing exhaustive `t in range(0,4096)` is stronger for this range |
| edge lengths T=1,2,3,2^k±1, >train | implement | cheap, catches padding/index bugs |
| decode drift 1000+ steps/checkpoints | implement 1k checkpoints | cheap with tiny model; true persistent decode API deferred |
| decode state O(log N) | implement | directly inspect `_LayerState.stack` |
| gradcheck float64 | implement | cheap and catches custom backward bugs |
| batch independence | implement | cheap |
| determinism | implement | cheap |

## 3. Regressions

| item | decision | reason |
|---|---|---|
| init regression | implement | catches the logits-std bug we already found |
| YAML config/meta build/~983M | implement | PyYAML available; meta avoids allocation |
| checkpoint round trip | implement | cheap |
| optimizer resume | implement | multi-day 1B run needs it; trainer currently doesn't save optimizer |

## 4. Experimental claims

| item | decision | reason |
|---|---|---|
| 3–5 seeds, mean±std | implement 3 seeds | cheap enough at reduced token budget |
| longer training run | defer to GPU | MPS time cost too high; loss curves already logged |
| generator label/overlap/curriculum tests | implement | cheap and important |
| count beyond N256 | implement to 1024 in LM probe | classifier already goes to 1024 |
| trivial-fail + Transformer-pass control | implement | known floor/ceiling |
| varied sums / multi-type counts | implement | broadens the "counts and sums" claim |
| width/depth/curriculum ablation | implement small grid | reviewer correctly flagged confounding |
| selection at 2k–8k | implement 2k/4k/8k | tests unbounded selection risk |

## 5. Benchmarks / deferred gates

| item | decision | reason |
|---|---|---|
| warmup/repeats/CI | implemented; full MPS run pending | harness smoke passed on CPU |
| fused SDPA check | covered | B1 already uses `F.scaled_dot_product_attention` |
| memory measurement | implemented; full MPS run pending | harness reports peak MPS/CUDA memory |
| MQAR proper scale | inconclusive; defer | Transformer also near chance (0.070/0.064), so no valid ceiling; needs simpler task/readout |
| passkey / loss-by-position | loss-by-position done; passkey via select-length | select-length is a one-signal retrieval probe to 8k |
| decode latency | defer | needs optimized decoder + KV-cache Transformer |
| Mamba-2 / Gated DeltaNet | defer to CUDA | not runnable on MPS |
| CPU/MPS linear-attention baseline | defer | separate architecture; not a correctness blocker |

## 6. Small

| item | decision | reason |
|---|---|---|
| `additve` typo | fixed | REPORT.md |
| LimeTree token→word conversion | implement script | makes the PPL claim checkable |
