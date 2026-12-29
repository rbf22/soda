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
