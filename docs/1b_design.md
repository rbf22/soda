# Fenwick Language Model 1B design — training-efficient Fenwick tree + memory

**Fenwick Language Model (FLM).** `sum_rmsnorm` causal Fenwick tree + `mem` `A=I`
(`associative_mem_state`, `associative_mem_mode="fenwick"` **shipped default**, `"global"` **mathematically equivalent + measured faster — recommended for new/larger runs**; optional `mem_norm`/`mem_hybrid`/`(M,z,c)`, `mem_norm_count_unit`,
`local64`). See `docs/fenwick_language_model.md`. **Merge form for 1B is NOT decided.**
`sum_rmsnorm` is the configuration the smokes/suite/pilot happened to run (best
balanced among the small probes, #3 below) — it was inherited as the FLM default,
not selected as the scaling/1B merge. The 1B shortlist below compares convex vs
sum vs `sum_rmsnorm` vs tanh vs hybrid; do not lock the backbone to any one form.
Honest status in `REPORT.md`; `mem` recall + `mem_norm` counting; `c=1` provable not
proven. Both modes decode identically (`O(log N)` stack, `O(1)` amortized append);
prefill `mode=global O(N)` vs `mode=fenwick O(N log N)` — logged head-to-head `global`
~1.19× faster wall at same val loss (`results/smoke_gt_assoc_*`). Staged path to 1B:
**`article/scaling_proposal.md`** (~100–300M first step). No new results; config plan
only; needs GPU.

---

# SODA 1B design — training-efficient tree-mixer

## The principle

From the FLOPs accounting (REPORT §"training speed"), the tree-mixer's per-token,
per-layer cost is dominated by three *per-token MLPs*, not by the tree itself:

| component | current FLOPs/token | params/layer (d=1024) |
|---|---|---|
| leaf shift (2d→4d→d) | 24d² | 12.6M |
| token-output gate+update (2×[3d→4d→d]) | 66d² | 34.6M |
| SwiGLU | 24d² | 12.6M |
| merges (bottom-up + top-down) | 8d² | 2.1M |
| **total** | **122d²** | **61.9M** |

The merges — the actual tree — are only **6%** of the cost. The rest is overhead we
inherited by applying the paper's *classifier* readout (Eqs. 12–13) at **every layer**.

So: **shrink the readout/leaf, and spend the saved budget on depth** (more tree levels
= more sequential computation + longer effective range, which is the tree's strength).

## The config (`soda-1b`)

| field | value | rationale |
|---|---|---|
| vocab_size | 50304 | GPT-2 BPE, per spec |
| d_model | 1024 | |
| n_layers | **24** | depth reinvestment (vs ~15 at full width) |
| gate_form | **undecided** (suite/smokes/pilot ran `"sum_rmsnorm"` by inheritance) | open comparison — see trade-off below; counting + routing; **`mem`+`local64`; `mem mode="global"` (equivalent + measured faster; `fenwick` shipped default)** |
| leaf_mlp_hidden | **2048 (2d)** | halved from 4d |
| gate_mlp_hidden | **2048 (2d)** | halved from 4d (the biggest lever) |
| mlp_ratio | 4.0 | SwiGLU standard |
| share_across_levels | True | merge weights shared across tree levels |
| use_expander | False | paper's best variant; keeps decode memory O(log T) |
| use_shift | True | left-neighbour leaf binding |
| max_train_len | 2048 | |

## Merge trade-off (important)

`gate_form="sum"` is a **counting-oriented candidate, not an unconditional LM default**.
The seeded selection-length probe (2k–8k) shows:

| merge | selection @ N8192 | counting @ N256 (cycled) |
|---|---|---|
| convex | **0.76** | fails |
| sum | 0.26 | **1.00** |
| tanh | 0.51 | ~0.99 |

So the 1B run should compare **convex vs sum vs tanh vs a hybrid** (convex routing +
additive counting channel). For a long-context LM, routing/recall may matter more than
counting; do not lock the backbone to pure sum before this comparison.

## Architecture pivot (reviewer ideas #1–#4)

- **#1 size-aware convex:** classifier probe gives the readout `log(1+N)` so it can
  recover K from K/N. Early results are not robust (count collapses at long N); full
  multi-seed probe in `results/size_aware.json` when complete.
- **#3 normalized sum:** `sum_scaled` (fixed 1/√2 per level) hurts; **`sum_rmsnorm` is
  the best balanced merge so far** — it retains counting (0.940 @ N1024) while lifting
  selection to 0.995/0.905/0.573 at N=1024/2048/4096 (raw sum: 0.67/0.51/0.42).
  8k selection remains weak (0.34). The actual LM smoke is perplexity-neutral
  (6.792 vs tree-only 6.794 / raw sum 6.790, seed 0), making it the leading candidate.
- **#4 tree + exact local attention:** `local_attn_block=64` adds block-causal SDPA
  inside each layer, alongside the global tree path. Three-seed smoke means are
  tree-only **6.774±0.048**, convex+local64 **6.769±0.022**, sum+local64
  **6.761±0.019**: **perplexity-tied**, with lower variance but no quality edge.
  It remains a candidate for exact local recall, not a confirmed perplexity fix.
- **#6 matrix-valued associative memory:** key/value outer-product states with Fenwick
  partitioning. MQAR 8-pair accuracy over 3 seeds is **0.898±0.095 (Fenwick)** and
  **0.937±0.089 (global)**, vs tree 0.454 / Transformer 0.434 (seed-0 controls). LM smoke
  is **6.764** for both modes vs RMSNorm-sum tree 6.792 (seed 0). This is the leading
  capability candidate for the 1B run; the two modes are mathematically equivalent
  (logged head-to-head: same val loss, `global` ~1.19× faster wall) — **use `global`
  for the large run**; `fenwick` only as a cheap compatibility ablation.

The 1B shortlist should therefore include **RMSNorm-sum**, **RMSNorm-sum + local64**,
and **RMSNorm-sum + matrix memory (`mode="global"`)** — not just a raw sum/convex swap.

## Parameter breakdown (d=1024)

| component | params |
|---|---|
| embedding (50304×1024) | 51.5M |
| per layer: leaf 6.3M + merge 2.1M + tok_out 17.8M + swiglu 12.6M | 38.8M |
| × 24 layers | 931M |
| **total** | **≈ 983M (~1B)** |

## FLOPs and the crossover

Per-token-per-layer FLOPs drop from **122d² → 78d²** (the readout 66→34d², leaf 24→12d²).

| d_model | crossover T (vs Transformer++ 32d² + 4T·d) |
|---|---|
| 128 | ~1.5k |
| 1024 | ~11.8k |
| 2048 | ~23.6k |

At d=1024 the crossover moves from ~23k (full-width design) to **~12k** — so at a
4k–16k training context the tree is now *competitive*, not 3–4× slower.

## Ablations to run (quality vs speed trade-off)

The readout is the knob that buys speed at possible quality cost. Ablate, at fixed
~1B params and same token budget:

1. **Readout width:** gate_mlp_hidden ∈ {4d, 2d, d, "bare linear `u + W_td·P`"}.
2. **Leaf width:** leaf_mlp_hidden ∈ {4d, 2d, "single linear [2d→d]"}.
3. **Merge:** convex vs sum vs tanh-residual vs hybrid — measure the counting/routing
   trade-off and perplexity at scale, not just counting.
4. **Depth vs width:** n_layers ∈ {16, 24, 32} at fixed params.

Success criterion: the winning config keeps perplexity within a few % of the full-width
design while training ~2× faster (measured tok/s, not FLOPs).

## What this still needs

A GPU. The config is a plan; confirming "~2× faster training at 1B with no perplexity
loss" requires the Tier C run the spec already anticipated, and the `merge_mlp`/readout
ablations above are exactly the §7.5 set narrowed to the lever that matters most.

## Compute estimate (GPU)

At ~1B params × ~20B tokens (20 tok/param), training FLOPs ≈ 6 × 1e9 × 20e9 = 1.2e20.

| GPU | bf16 peak | ~50% MFU | Transformer-equiv time |
|---|---|---|---|
| A100 | 312 TF | 156 TF | ~9 days |
| H100 | 990 TF | 495 TF | ~3 days |

The tree's per-token overhead (78d² vs a Transformer's 32d², at ctx 2048 where the
attention T·d term is still small) makes it roughly **2× the Transformer time**, so
~6–18 days on H100/A100 for a full 20B-token run. A shorter "does it match baseline
loss curve" check at ~5B tokens would be ~2–5 days.

**Launch:** `scripts/run_1b.sh` (config + hyperparameters ready; requires the ~20B-token
data shard, not the 7.8M smoke slice).
