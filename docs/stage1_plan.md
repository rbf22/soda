# Stage-1 experiment plan and Wave-0 pilot (Dec 29 2026)

_Status: Wave 0 pilot complete on GH200; Wave 1 seed-0 anchor race launched._

## 1. Protocol (pre-registered before Wave 1)

- **Budget:** 190M-parameter class, **1,000,000,000 training tokens per arm/seed**,
  drawn randomly from the first published 1B-token train shard
  (`train/train_000000.bin`) of `rbkiwi/soda-pretrain-v1` at revision
  `c08cf367b0e4ca5532c86ea92b7f0489183375aa`; validation uses the published
  100M-token `val/val_000000.bin`.
- **Optimisation recipe (identical across arms):**
  - sequence length 2048, effective batch 32,768 tokens/step (`bs16 × ga1` on
    GH200; equals the earlier `bs1 × ga16` token budget), AdamW, lr 6e-4,
    weight decay 0.1, 1% warmup + cosine decay, grad clip 1.0.
  - `target_tokens=1,000,000,000` → 30,518 steps.
  - fp32 master weights with bfloat16 autocast (`--amp --amp_dtype bfloat16`),
    `torch.compile` enabled on CUDA.
  - `eval_interval=1000`, `eval_iters=20` (20 × 32,768 = 655k val tokens per
    eval), `ckpt_interval=5000`; `best.pt` model-only saved on every improvement,
    full `ckpt.pt` every 5,000 steps and at the end.
- **Primary metric:** validation NLL at 1B tokens (and the logged learning curve
  at 100M / 250M / 500M / 1B). Secondary: throughput, peak VRAM, loss-by-position,
  long-doc streaming NLL, decode state bytes, capability probes.
- **Seeds:** seed 0 first for the anchor trio so the first comparison lands early;
  seed 1 replication for the anchor trio and only the decision-critical winners.

## 2. Wave ordering

1. **Wave 0 — preflight (complete).** Publish dataset; verify shard download;
   short pilot for throughput/VRAM/compile/resume/checkpoint; fix obvious crashes.
   Pilot results are not used for architecture decisions.
2. **Wave 1 — matched anchor race (running, seed 0).**
   - `transformer_768` — dense Transformer++ control, ~189.7M params.
   - `memv3_delta` — primary SODA candidate (tree + PNA + small delta-rule
     memory, state 64, 1 head), ~192.6M params.
   - `gla_512` — gated linear-attention peer (~92.9M params; label as a
     cost-normalised efficiency peer, not parameter-matched).
   Evaluate all three on val NLL, loss-by-position, long-doc streaming NLL,
   state bytes, throughput, VRAM. Then replicate seed 1.
3. **Wave 2 — decomposition / attribution (seed 0, prune aggressively).**
   Only arms that answer a live Wave-1 question: `tree_only`,
   `mem_only_small_delta`, `tree_mem_large_delta` vs `tree_mem_large`,
   `mem_only_large_delta`, `sliding_tree_mem_large` / `..._delta`, and
   `looped_memv3_delta`. Drop any family clearly worse (>~0.05 nats) with no
   state/cost advantage.
4. **Wave 3 — state-budget Pareto + sliding mixes.**
   Around the best base from Waves 1–2: `memv3_delta_s512`,
   `memv3_delta_s1024`, `memv3_delta_s1024_w512`,
   `memv3_delta_s1024_w1024`, plus `sliding_transformer_768` and `gla_768`
   controls if still relevant. Target the knee near ~100× smaller decode state
   than the matched transformer KV (~22–39 MB at 190M), not maximal compression.
5. **Wave 4 — confirmation and publication package.**
   Seed 1/2 at 1B tokens for top two SODA candidates; full battery (val NLL,
   loss-by-position, long-doc NLL, capability probes, decode latency/state at
   2K/8K/32K/128K, peak VRAM/throughput, grad-norm stability, resume check);
   apply decision gates and publish all arms including negatives. Only then
   choose Model A and launch the two 1B-parameter / 20B-token runs.

### Wave-1 decision gates
- If `memv3_delta` is within ~0.02–0.05 nats of `transformer_768` (or better)
  and has no long-context regression → continue with `memv3_delta` as base.
- If clearly behind → still run one full-hybrid arm early
  (`sliding_tree_mem_large_delta` seed 0) before spending on decomposition; if
  no hybrid closes the gap, stop at 190M and report the negative result / diagnose.

## 3. Wave-0 pilot results (GH200 96GB, us-east-3, 29 Dec 2026)

Setup: Lambda `gpu_1x_gh200`, torch 2.7.0+CUDA, bfloat16 autocast + fp32 master
weights, `torch.compile`, dataset shard 0 + val shard local. 20-step runs
(`eval_interval=10`, `eval_iters=4`), so steady-state throughput is measured
between steps 10 and 20 (excludes one-time compile/warmup) and includes one
evaluation of 4 × bs batches.

| Arm | Microbatch | Params | Steady tok/s | Peak VRAM | 1B-token time (extrap.) |
|---|---:|---:|---:|---:|---:|
| `transformer_768` | bs16 × ga1 | 189.7M | ~160k | 42.1 GB | ~1.7 h |
| `gla_512` | bs16 × ga1 | 92.9M | ~218k | 45.9 GB | ~1.3 h |
| `memv3_delta` | bs16 × ga1 | 192.6M | ~104k | 54.0 GB | ~2.7 h |
| `sliding_tree_mem_large_delta` | bs8 × ga2 | 231.4M | ~46k | 43.1 GB | ~6.0 h |

Key findings:
- The tree pathway in eager fp32-master AMP at `bs1×ga16` was **CPU/kernel-launch
  bound** (~2.7k tok/s, ~100 h per 1B tokens). Raising the microbatch to `bs16`
  and enabling `torch.compile` cut the per-token time by ~40× with the same
  effective token batch; this makes Stage 1 affordable (~$15–20 per anchor seed 0
  trio on one GH200).
- One-time `torch.compile` warmup is ~2 min fresh (seconds with cache); full
  `ckpt.pt` (~2.2 GB) save, model-only `best.pt` (~735 MB), and `--resume` from
  `ckpt.pt` were all verified on GPU. Sampling at teardown no longer fails if
  `transformers` is absent.
- Early 20-step pilot val losses are not meaningful for architecture decisions
  (only smoke validation): transformer 7.33, memv3_delta 7.84, hybrid 8.02,
  gla_512 9.64.

Commands (one arm):
```bash
cd ~/soda && PYTHONPATH=src python3 scripts/run_arm.py --arm memv3_delta \
  --data_dir /home/ubuntu/data/soda-pretrain-v1 --max_train_shards 1 \
  --out_dir /home/ubuntu/results/stage1/wave1_seed0_memv3_delta \
  --batch_size 16 --grad_accum 1 --target_tokens 1000000000 \
  --eval_interval 1000 --ckpt_interval 5000 --eval_iters 20 \
  --seed 0 --compile
```

## 4. Wave 1 seed-0 results (1B tokens, 29 Dec 2026)

All three arms completed 1,000,013,824 training tokens with 0 skipped steps;
logs and eval JSONs are under `results/stage1_wave1_seed0/`; model-only
`best.pt` + logs uploaded to `rbkiwi/soda-stage1-v1` at
`stage1/wave1_seed0/<arm>/`.

| Arm | Params | tok/s | Wall | Peak VRAM | Best val NLL | Final val NLL | Gap vs transformer |
|---|---:|---:|---:|---:|---:|---:|---:|
| `transformer_768` | 189.7M | 203.8k | 1.36 h | 42.1 GB | **2.7055** | 2.7570 | — |
| `memv3_delta` | 192.6M | 139.5k | 1.99 h | 54.0 GB | 2.8891 | 2.9469 | **+0.1836** |
| `gla_512` | 92.9M | 283.2k | 0.98 h | 46.0 GB | 3.0000 | 3.0570 | +0.2945 |

Validation learning curve (val NLL at matched training tokens):

| Tokens | `transformer_768` | `memv3_delta` | `gla_512` |
|---:|---:|---:|---:|
| 32.8M | 4.4914 | 4.6859 | 5.2781 |
| 163.8M | 3.3906 | 3.6445 | 3.9414 |
| 327.7M | 3.0883 | 3.3055 | 3.4742 |
| 655.4M | 3.0086 | 3.2016 | 3.3234 |
| 983.0M | 2.7055 | 2.8891 | 3.0000 |

Loss-by-position (val, best checkpoints, 30 × 4 windows × 2048 ctx):

| Position bucket | `transformer_768` | `memv3_delta` | Gap |
|---|---:|---:|---:|
| 0–1 | 6.426 | 5.992 | −0.434 (mem better) |
| 1–4 | 4.596 | 4.795 | +0.199 |
| 4–16 | 3.892 | 3.989 | +0.097 |
| 16–64 | 3.272 | 3.420 | +0.148 |
| 64–256 | 2.881 | 3.121 | +0.240 |
| 256–1024 | 2.842 | 2.966 | +0.124 |
| 1024–2048 | 2.834 | 2.911 | +0.077 |
| Overall | 2.862 | 2.974 | +0.111 |

Analytic cost accounting (`scripts/cost_report.py`, ctx 2048):

| Arm | Params | Context-mixing frac | Decode state @2K (fp32) |
|---|---:|---:|---:|
| `transformer_768` | 189.7M | 19.9% | 201.3 MB |
| `memv3_delta` | 192.6M | 10.4% | 0.66 MB |
| `gla_512` | 92.9M | 18.1% | 2.10 MB |
| `sliding_tree_mem_large_delta` | 231.4M | 25.4% | 36.0 MB |
| `sliding_transformer_768` | 189.7M | 19.9% | 25.1 MB |

Interpretation and decision:
- `memv3_delta` is **+0.184 nats behind** the parameter-matched `transformer_768`
  across the whole learning curve; `gla_512` is further behind (+0.295) despite
  being 2× smaller and fastest per token.
- Per the Wave-1 gate this is "clearly behind", so instead of sweeping
  decomposition arms (Wave 2), the next run is the early full-hybrid arm
  `sliding_tree_mem_large_delta` seed 0 (`bs8 × ga2`, 231.4M, state 512 / 8 heads,
  sliding window 512), launched 2026-12-29T21:29Z after the pilot showed
  ~46k tok/s steady (est. ~6.0 h). It tests whether adding sliding-window
  attention plus a larger delta memory closes the gap.
- `memv3_delta`'s advantage at positions 0–1 (−0.43 nats) confirms its strong
  local token-shift pathway, but it loses 0.10–0.24 nats in every longer bucket
  (the context-mixing bottleneck persists at 1B tokens).
- After the hybrid arm, the queue is seed-1 replication of the anchor trio
  (`transformer_768`, `memv3_delta`, `gla_512`), then Wave 2 only for arms that
  remain decision-relevant.

## 5. Wave 1 hybrid seed-0 result (30 Dec 2026)

`sliding_tree_mem_large_delta` (tree + PNA + delta memory state 512 / 8 heads +
sliding window 512; 231.4M params; `bs8 × ga2`; 1,000,013,824 tokens, 0 skips;
wall 5.81 h = 20,901 s; 47.85k tok/s; peak 43.1 GB VRAM) completed at
2026-12-30T03:17Z. `best.pt` + logs uploaded to
`rbkiwi/soda-stage1-v1/stage1/wave1_hybrid_seed0/sliding_tree_mem_large_delta/`.

**Robust fixed-window comparison** (best.pt checkpoints, identical 100 × 4 ×
2048 = 819,200-token fixed validation set, seed 1234; `scripts/eval_fixed_val.py`):

| Arm | Params | Fixed-val NLL | Gap vs transformer | Train-eval best | Wall | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| `transformer_768` | 189.7M | **2.8116** | — | 2.7055 | 1.36 h | 203.8k |
| `sliding_tree_mem_large_delta` | 231.4M | 2.8711 | **+0.0595** | 2.8359 | 5.81 h | 47.9k |
| `memv3_delta` | 192.6M | 3.0060 | +0.1943 | 2.8891 | 1.99 h | 139.5k |
| `gla_512` | 92.9M | 3.1115 | +0.2999 | 3.0000 | 0.98 h | 283.2k |

Hybrid loss-by-position (val, best checkpoint, seed-matched 120 windows):

| Bucket | `transformer_768` | `sliding_tree_mem_large_delta` | `memv3_delta` |
|---|---:|---:|---:|
| 0–1 | 6.426 | 5.789 | 5.992 |
| 1–4 | 4.596 | 4.796 | 4.795 |
| 4–16 | 3.892 | 3.997 | 3.989 |
| 16–64 | 3.272 | 3.401 | 3.420 |
| 64–256 | 2.881 | 3.093 | 3.121 |
| 256–1024 | 2.842 | 2.981 | 2.966 |
| 1024–2048 | 2.834 | 2.906 | 2.911 |
| Overall | 2.862 | 2.974 | 2.974 |

Cost / state at 128K (`scripts/cost_report.py --context_len 131072`):

| Arm | Params | State @128K (fp32) | Fwd FLOPs/tok |
|---|---:|---:|---:|
| `transformer_768` | 189.7M | 12,885 MB | 6.82 GFLOPs |
| `sliding_tree_mem_large_delta` | 231.4M | **36.0 MB** (358× smaller) | 0.43 GFLOPs |
| `memv3_delta` | 192.6M | 0.66 MB | 0.33 GFLOPs |
| `gla_512` | 92.9M | 2.10 MB | 0.20 GFLOPs |

Interpretation:
- Adding sliding attention + larger delta memory improves on `memv3_delta` by
  **0.135 nats** on the robust eval and closes most of the transformer gap
  (from +0.194 to **+0.060 nats**), but does not yet match the transformer.
- It costs +22% parameters, 4.3× wall time/token and ~2.9× the forward FLOPs of
  the 189.7M transformer arm (though with a 358× smaller 128K decode state).
  Single seed; the +0.06 gap is just outside the pre-registered 0.02–0.05
  "close enough" band.
- Loss-by-position: hybrid is best at positions 0–1 (5.79) and roughly matches
  `memv3_delta` elsewhere; the long-context (64–2048) gap vs the transformer is
  still ~0.07–0.21 nats.

Next: seed-1 replication queue launched at 2026-12-30T03:23Z (sequentially on
the same GH200): `transformer_768` (bs16×ga1, ~1.4 h),
`sliding_tree_mem_large_delta` (bs8×ga2, ~5.8 h), `memv3_delta` (~2 h),
`gla_512` (~1 h); est. ~10.2 h total (~$26). After seed-1, decide between
hybrid variants/decomposition (e.g. `sliding_tree_mem_large` additive-memory
control, tree-off hybrid, sliding-transformer control) and whether the +0.06
gap is stable.

**Pause after seed-1 (user directive, 30 Dec 2026):** once the seed-1 queue
finishes, archive all four seed-1 model-only `best.pt` + logs/evals to
`rbkiwi/soda-stage1-v1`, record results in this file and the repo, then
**terminate the GH200 instance** (`993b5e1eb47e4720bcb4bc5da9933258`) and
confirm zero active Lambda instances so nothing bills during the multi-day
pause. Resume later from the published dataset + HF artifacts (no local data
needed beyond the repo).

## 6. Wave 1 seed-1 replication (30 Dec 2026)

Seed-1 queue completed 2026-12-30T13:18Z (all four arms, 1B tokens each, 0
skipped steps; logs/eval JSONs under `results/stage1_wave1_seed1/`; model-only
`best.pt` + logs uploaded to `rbkiwi/soda-stage1-v1/stage1/wave1_seed1/<arm>/`).

| Arm | Params | Seed-0 robust | Seed-1 robust | Mean robust NLL | Gap vs transformer (mean) | Seed-0/1 train-eval best |
|---|---:|---:|---:|---:|---:|---:|
| `transformer_768` | 189.7M | 2.8116 | 2.8056 | **2.8086** | — | 2.7055 / 2.7055 |
| `sliding_tree_mem_large_delta` | 231.4M | 2.8711 | 2.8986 | 2.8849 | **+0.0763** | 2.8359 / 2.8836 |
| `memv3_delta` | 192.6M | 3.0060 | 3.0016 | 3.0038 | +0.1952 | 2.8891 / 2.9125 |
| `gla_512` | 92.9M | 3.1115 | 3.0950 | 3.1032 | +0.2946 | 3.0000 / 3.0055 |

Robust metric = `scripts/eval_fixed_val.py` on the same fixed 819,200-token
validation windows (100 × 4 × 2048, seed 1234). Seed-1 walls: transformer
1.36 h, hybrid 5.45 h, memv3_delta 2.12 h, gla_512 0.97 h.

Findings:
- Ordering is stable across seeds: transformer < hybrid < memv3_delta < gla_512.
- Hybrid seed variance is small (seed0 2.8711, seed1 2.8986); the mean gap to
  the matched transformer is **+0.076 nats** (not within the 0.02–0.05 band),
  and it uses +22% params / 4.3× wall time / 2.9× forward FLOPs. It does retain
  the ~358× smaller 128K decode state.
- Compared to its base `memv3_delta`, hybrid is consistently **~0.12 nats
  better** — the sliding + large-delta combination helps, but not enough on its
  own to beat all-attention transformer at this scale/recipe.
- The transformer train-eval best being identical (2.70546875) for seeds 0/1
  was coincidental quantisation; checkpoints differ (md5) and robust vals differ
  (2.8116 vs 2.8056).

## 7. Pause state and resume checklist (30 Dec 2026)

Paused for a few days after Wave 1 seed 0+1. GH200 instance
`993b5e1eb47e4720bcb4bc5da9933258` terminated; zero Lambda instances remain.
All artifacts are off-instance: dataset at `rbkiwi/soda-pretrain-v1` rev
`c08cf367b0e4ca5532c86ea92b7f0489183375aa`; seed-0/seed-1 model-only `best.pt`,
logs and summaries at `rbkiwi/soda-stage1-v1` (`stage1/wave1_seed0/` and
`stage1/wave1_seed1/`); eval JSONs and train logs also committed in `results/`.

Resume steps:
1. Launch a GH200 (or fallback) and recreate `~/.soda_secrets.env`; clone
   `https://github.com/rbf22/soda.git`.
2. Download `manifest.json`, `train/train_000000.bin`, `val/val_000000.bin` from
   `rbkiwi/soda-pretrain-v1` (revision above; `max_train_shards=1` uses shard 0).
3. Pull `best.pt` artifacts from `rbkiwi/soda-stage1-v1` if needed for evals;
   download `scripts/eval_fixed_val.py` from the repo (commit `bcaf899`+).
4. Next experiments (decision needed): hybrid mechanism decomposition —
   `sliding_tree_mem_large` (same 223M w/ additive decayed memory),
   `mem_only_small_delta`/`tree_only` decomposition, `sliding_transformer_768`
   (matched sliding-window transformer control, 189.7M), and a tree-off
   sliding+large-delta variant if added to `run_arm.py` — plus threshold
   decision: the matched transformer still wins val NLL by 0.076 nats, so
   before committing to 1B-parameter Model A vs B runs, either find a variant
   that closes the gap at 190M or document the negative result and decide
   whether Model A is still worth training as a long-context/state-efficiency
   alternative rather than an NLL winner.

## 8. Diagnostic wave (Dec 30 2026) — eval-only forensics

Goal: explain the Wave-1 gap to `transformer_768` before spending on more 1B-token
arms. Script: `scripts/eval_ablation.py` (paired fixed-val windows, seed 1234,
819,200 tokens: base + component zero-ablations + branch RMS ratios + sliding/attention
diagnostics). Results in `results/stage1_diag/` (summary: `summary.json`).

**Corrected gap shape (paired fixed-val buckets, seed mean).** Earlier 120-window LBP
had suggested a short-range deficit; on the larger paired fixed-val set that was
sampling noise. The hybrid is *better* than the transformer at positions 0–4 and
essentially tied at 4–16, and the gap grows monotonically with position:

| Bucket | `transformer_768` | hybrid | gap |
|---|---:|---:|---:|
| 0–1 | 6.176 | 5.995 | −0.181 |
| 1–4 | 4.732 | 4.717 | −0.016 |
| 4–16 | 3.857 | 3.885 | +0.029 |
| 16–64 | 3.246 | 3.294 | +0.048 |
| 64–256 | 2.918 | 2.971 | +0.052 |
| 256–1024 | 2.812 | 2.875 | +0.063 |
| 1024–2048 | 2.743 | 2.837 | +0.093 |
| Overall | 2.8086 | 2.8849 | +0.076 |

The gap is therefore **long-context** (context compression / memory quality / window),
not local token modeling or token-pathway width.

**Component zero-ablation (seed-mean ΔNLL vs full model; positive = component matters).**

| Arm | sliding | tree | memory | all |
|---|---:|---:|---:|---:|
| hybrid | +0.880 | +2.065 | +1.731 | +3.131 |
| memv3_delta | — | +1.039 | +7.825 | +2.379 |

- No dead component: all three hybrid branches are used heavily. Sliding ablation hurts
  progressively more with position (+0.13 at 0–1 → +0.95 at 1024–2048); memory ablation
  also grows with position (+0.42 at 1–4 → +1.80 at 1024–2048), and in `memv3_delta`
  removing memory is catastrophic at long positions (+9.5 at 1024–2048).
- Branch output RMS / residual RMS (later layers, seed1): transformer attn ~0.16–0.33,
  MLP ~0.24–0.68; hybrid sliding ~0.05–0.24, memory ~0.05–0.37, tok_out ~0.06–0.63,
  SwiGLU ~0.21–0.43. Branch usage is comparable; sliding is the weakest branch.
- Attention sharing: transformer full attention has mean max weight 0.247, normalized
  entropy 0.531, mean attended distance 191 tokens; hybrid sliding (window 512) has
  0.186, 0.677, 132 tokens — the sliding branch is more diffuse, but the window is
  already matched to its training distribution: evaluating the hybrid checkpoint with
  window 64/128/256/512/1024/2048 gives 3.141/3.016/2.938/**2.888**/2.909/2.944, so the
  loss rises for both smaller and larger windows at eval (softmax shift over unseen
  distances — a retrain with a larger window would be needed to test wider attention).

Interpretation: the hybrid has closed local modeling; remaining loss is at long
positions where the 512-window + compressed memory/tree cannot match exact 2048-token
attention. Next controls: recipe sweep (100M tokens, lr 3e-4..2e-3), then
`sliding_transformer_768` (window 512 control), `sliding_only` (tree-off/mem-off GT
token pathway), `transformer_512` (width control), and window-1024 retrain
(`sliding_tree_mem_large_delta_w1024`); `sliding_mem_large_delta` enables tree-off GT
streaming eval >2K.

## 9. Recipe sweep and architecture controls (Dec 30 2026, in progress)

100M-token screening runs (`--target_tokens 100000000`, bs16×ga1 for b1/b2/memv3,
bs8×ga2 for hybrid, seed 0 unless noted, lr cosine, fixed-val = `eval_fixed_val.py`
100×4×2048 seed1234). Raw summaries under `results/stage1_sweep/` and
`results/stage1_controls/` after syncing from the instance.

### Recipe sweep (lr sensitivity)

| Arm | lr 3e-4 | lr 6e-4 | lr 1e-3 | lr 2e-3 |
|---|---:|---:|---:|---:|
| `memv3_delta` | 4.3099 | **4.0495** | 4.0987 | 5.1293 |
| `transformer_768` | — | 3.7345 | **3.7243** | 4.0450 |
| `sliding_tree_mem_large_delta` | 4.2875 | 3.8977 | **3.6432** | skipped |

- `memv3_delta` and `transformer_768` are near-optimal at lr 6e-4–1e-3 and diverge at
  2e-3. The **hybrid is strongly lr-sensitive**: lr 1e-3 improves it by **0.25 nats**
  over the Wave-1 lr 6e-4 and, at 100M tokens, **beats `transformer_768` at its best lr
  by 0.081 nats** (3.6432 vs 3.7243). The Wave-1 lr 6e-4 recipe was under-tuned for the
  hybrid; single seed, confirmation running.

### Controls at lr 6e-4 (100M tokens)

| Arm | Active params | Window | Fixed-val |
|---|---:|---:|---:|
| `transformer_512` | 92.9M | full | 3.9684 |
| `sliding_transformer` d512 | 92.9M | 512 | 3.9202 |
| `sliding_transformer_768` | 189.7M | 512 | 3.7631 |
| `transformer_768` (lr 1e-3) | 189.7M | full | 3.7243 |
| `sliding_tree_mem_large_delta_w1024` | 231.4M | 1024 | 3.8876 |
| `sliding_tree_mem_large_delta` | 231.4M | 512 | 3.8977 |
| **`sliding_only`** (tree-off, no memory, GT token path + sliding) | **189.5M active** | 512 | **3.6341** |

- **`sliding_only` beats full-attention `transformer_768` by ~0.10 nats at matched active
  params and tokens** (3.6341 vs 3.7345) with a constant ~34 MB decode state (window 512).
  It also beats `sliding_transformer_768` (same window, plain transformer token path) by
  0.13 nats → the GT token pathway (leaf-shift + gated token output) contributes real
  gains when decoupled from tree/memory.
- Longer window alone (`w1024` hybrid at lr 6e-4) gives only ~0.01 nats.
- `sliding_only` has 206.2M total state-dict params but 16.8M are unused tree merge
  params (tree off): 189.5M active.
- Follow-up queue (running): hybrid lr 1.5e-3/2e-3 seed0, hybrid lr 1e-3 seed1,
  `sliding_transformer_768`/d512 lr 1e-3, `sliding_only` lr 1e-3; then seed-1
  replication of the winner and a 1B-token confirmation vs `transformer_768`.

### Follow-up queue results (Dec 30 2026, completed 23:00 UTC)

| Arm | lr | seed 0 | seed 1 | Fixed-val |
|---|---:|---:|---:|---:|
| `transformer_768` | 6e-4 / 1e-3 | 3.7345 / **3.7243** | — | 3.7243 |
| `sliding_tree_mem_large_delta` | 1e-3 | 3.6432 | **3.5797** | **3.6115** (mean) |
| `sliding_only` | 1e-3 | **3.5883** | — | 3.5883 |
| `sliding_only` | 6e-4 | 3.6341 | — | 3.6341 |
| `sliding_transformer_768` (w512) | 1e-3 | 3.7347 | — | 3.7347 |
| `sliding_transformer` d512 (w512) | 1e-3 | 3.8823 | — | 3.8823 |
| `transformer_512` | 6e-4 | 3.9684 | — | 3.9684 |
| `memv3_delta` | 6e-4 | 4.0495 | — | 4.0495 |
| hybrid lr 1.5e-3 / 2e-3 | 1.5e-3, 2e-3 | 5.1155 / 5.1146 | — | unstable (lloss ~4.8/5.1) |

Headline findings (100M tokens, all lr sweep):
- **Recipe was the main culprit for the hybrid.** At lr 6e-4 the hybrid was 0.16 nats behind
  `transformer_768`; at lr 1e-3 it is **0.11 nats ahead** (seed mean 3.6115 vs 3.7243), and
  the effect replicates (seed 0 3.6432, seed 1 3.5797). lr 1.5e-3/2e-3 are unstable (val ~5.1).
- **`sliding_only` (GT token pathway + sliding window 512, no tree/memory) is the best
  single-seed arm** (3.5883 at lr 1e-3, 3.6341 at 6e-4), matching/edging the tuned hybrid
  with far less machinery and a constant 34 MB decode state (vs 201 MB full KV at 2K,
  12.9 GB at 128K for the transformer).
- **Sliding attention alone explains most of the transformer gap:** same-window
  `sliding_transformer_768` is 3.7347 (only 0.01 behind full attention `transformer_768`),
  while window-512 `sliding_only` is 3.5883. The GT token pathway clearly helps beyond
  plain transformer blocks. `memv3_delta` (no sliding) is 4.05 — far behind.
- The tree and large delta memory do **not** add value at this scale/recipe when sliding
  attention is present (hybrid 3.6115 vs `sliding_only` 3.5883; the difference is within
  one-seed noise but the hybrid costs +22% params and 3.1× wall time).

**Instance terminated** at ~23:05 UTC 2026-12-30; zero active Lambda instances (confirmed
via API). Total diagnostic spend ~7 h on 1×GH200 ≈ $18. Results synced to
`results/stage1_sweep/`, `results/stage1_controls/`, `results/stage1_followup/` and
`results/stage1_diag/`.

### Proposed next step (after the pause)

Run the **1B-token, 2-seed confirmation of the two winners** at lr 1e-3 vs the existing
`transformer_768` Wave-1 anchor:
1. `sliding_only` (189.5M active params, window 512) at lr 1e-3, seed 0+1 (~0.9 h/seed).
2. `sliding_tree_mem_large_delta` at lr 1e-3, seed 0+1 (~5.8 h/seed; only if the memory/
   tree path is worth keeping for long-context promises, otherwise deprioritise).
3. Confirm `transformer_768` at lr 1e-3 (1B tokens) if the recipe is changed for all arms —
   the Wave-1 transformer anchor used lr 6e-4 (2.8116/2.8056 robust).

If the 100M ordering holds at 1B, SODA finally has a configuration that beats the matched
transformer on val NLL while retaining the long-context state advantage, and the next
question becomes whether `sliding_only` or the tuned hybrid is the better long-context
base (eval_long_context on >2K docs).
