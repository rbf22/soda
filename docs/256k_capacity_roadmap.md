# 256K capacity roadmap — from merge-form fixes to readout architecture

**Status:** active (started 2026-12-15). Companion to `docs/memv3_handoff_summary.md` (the
merge-form campaign, now settled) and `docs/qk_norm_escape_frontier.md`. This doc owns the
*next* question: **capacity at long context (target 256K) for a 1B model.**

## 0. The reframe (why "beat the transformer" is the wrong bar at 256K)

Full attention is infeasible at 256K: KV cache ≈ 25 GB/layer at d1024, and O(N²) = 6.9e10 per
head. At that scale FLM's peers are **linear attention / SSM / log-linear attention**, not a
softmax transformer. FLM's Fenwick skeleton *is* the log-linear-attention skeleton
(`arXiv:2506.04761`; "matches prototype #6" in `docs/fenwick_language_model.md` §10) — so the
tree scales structurally: 256K is only **18 levels** vs 11 at 2048. FLM's differentiator over
those peers is the exact **monoid registers** `(M, z, c)` — exact counting + exact recall.
The capacity work below is about making the *node/readout algebra* carry enough bits, without
giving up `O(log N)` decode or the monoid registers.

## 1. Levers (ranked by leverage × readiness)

| # | lever | capacity effect | decode cost | readiness |
|---|---|---|---|---|
| 1 | **Multi-slot Fenwick block bank** (K channels/node + content selection) | widens per-token readout O(d)→O(K·d) | O(K·log N) — still log in N | **first cut implemented** (per-channel merge + content selection; suite gates pending) |
| 2 | **Assoc memory full-width / multi-head** (rank-16 → s=d or h×s) | recall spine capacity (exact retrieval) | O(s²) state (fine at s=d) | config-only, **testing now** |
| 3 | **Param reallocation** (94% per-token MLPs → context mixing) | funds #1/#2 at fixed params | — | spec exists (1B plan) |
| 4 | **Cycled/curriculum training + extrapolation evals** | length generalization | — | probe infra exists |

## 2. Lever 2 first (recall spine) — TESTED, negative

`scripts/probe_capacity.py` (n_keys=64, n_values=4, train L=10 → eval {8,16,32} pairs,
mem-v3 config, 5000 steps, seed 0; `results/probe_capacity.json`):

| state | MQAR8 | MQAR16 | MQAR32 |
|---|---:|---:|---:|
| 16 | 0.396 | 0.358 | 0.299 |
| 64 | 0.280 | 0.258 | 0.238 |
| 128 | 0.400 | 0.377 | 0.315 |

**No rank-scaling trend** (128 ≈ 16; 64 worse; single-seed noise dominates). Diagnostic
(8 keys → 0.999 vs 64 keys → 0.691 at s=16) shows key-space matters, but larger rank does not
recover it. Conclusion: **rank is NOT the binding capacity constraint at d128/n4** — consistent
with Phase A ("assoc branch not the binding constraint"). MQAR is too noisy/finicky a capacity
probe here (the docs deferred "proper MQAR ceiling — needs simpler task/bilinear readout").

**Harder-ceiling probe (Dec 2026, `results/probe_capacity_hard.json`, states 64/128/256 ×
MQAR16/32/64, seed 0, 5000 steps):** state 64: 0.365/0.281/0.266; state 128: 0.300/0.291/0.262;
state 256: 0.329/0.268/0.233 (chance 0.25). **Still no rank-scaling trend** (if anything worse
at 256); confirms the redirect. MQAR generalization from the 4 trained pairs is the task
bottleneck, not state rank.

**Multi-head assoc memory (v31 seeds 0/1 + v34 seeds 2/3, Dec 2026,
`results/multihead_suite_probe.json`):** at the same total state 64 and params,
`mem_count_unit_h4` (4 heads × 16) vs single-head `mem_count_unit` (1×64), 5000 steps.
2-seed screening (v31): **MQAR8 0.9948** (0.9896, 1.0) vs **0.8359** (0.9677, 0.7042); MQAR4
1.0 vs 0.999; counting N32/N128 1.0 both, N256 0.9521 (seed1 0.9042) vs 1.0. 4-seed confirmation
(v34 seeds 2/3): MQAR8 mean **0.9336** (0.9896, 1.0, 0.9906, 0.7542) vs **0.5487** (0.9677,
0.7042, 0.2615, 0.2615); MQAR4 **0.9997** vs **0.6396** (single-wide collapses on seeds 2/3);
counting N32/N128 ~1.0 both, N256 h4 **0.8133** (seed2 0.975, seed3 0.374) vs h1 **0.9292**
(seed3 0.7177) — counting N256 not improved and seed-sensitive. Matches/beats the state-16
reference (MQAR8 0.9823, N256 0.9995) at the same params on recall. Interpretation:
**per-head width ~16 (not total state) governs recall**; splitting total rank into heads avoids
single-wide dilution (consistent with no rank-scaling trend for single-head 64/128/256). Caveat:
seed 3 shows counting-N256 instability in h4. **LM smoke (v33, `results/multihead_lm_smoke/`):**
d512 n16 ctx256, 300 steps, bs8, seed 0: `4×16` best val **6.8519** vs `1×64` **7.0614**
(−0.21 nats; better at every eval 100/200/300: 7.329/7.012/6.852 vs 7.557/7.242/7.061), same
params (283.89M vs 283.89M) and wall (585 s vs 581 s). Low-power screening (300 steps, 1 seed,
ctx256; kernel status ERROR afterwards due to disk-full preserving checkpoints, not training).
**d512/ctx2048 multi-head validation (v35, complete, `results/memv3_mh.json`):** state 64 = 4×16,
bs1×ga16, 1400-step cosine, 45.9M tokens. mem **5.3596** @1400 vs transformer control **4.7677**
(relative gap 0.592); v27 state-16 baseline at the same step was 5.1866 vs tr 4.58 (gap 0.607),
with its transformer control also 0.188 better at @1400 — v35's shorter cosine (1400 vs 2000)
confounds absolute comparison, but relative gap is essentially unchanged: modestly ahead through
step 500, then no clear LM win from 4×16 over state 16. **Loss-by-position
(`results/loss_by_position/memv3_mh_summary.json`, local MPS on data/smoke):** mem 5.448 vs
transformer 4.840 (gap 0.608) vs v27 5.143 vs 4.476 (gap 0.667). Relative bucket gaps (mem−tr):
16–64 +0.52 (v27 +0.51), 64–256 +0.55 (v27 +0.62), 256–1024 +0.60 (v27 +0.65), 1024–2048 +0.63
(v27 +0.71), with 1–4/4–16 worse than v27. So 4×16 slightly narrows the long-context relative
gap but leaves the 16–256 plateau gap ~0.52–0.55 and is absolutely worse at 1400 steps (schedule
confound: transformer control also ~0.36 worse locally). Not a clear LM win. (CPU sibling v7/v8
failed to mount v35 output because v36 had a higher version number — see AGENTS pitfalls;
evaluated locally on MPS instead.) **v37 K-channel LM pair:** K=4 **OOM at first backward** on T4
(14.41 GiB used) — does not fit d512/ctx2048; K=2 running (~1257 tok/s, step 500 val 5.7783
@20:47, ETA ~04:00).

**Redirect:** measure capacity via **loss-by-position on real LM checkpoints** (the 16–256
retrieval gap is directly visible there), and attack the **single-vector readout** (Lever 1,
multi-slot), not the recall spine. Rank scaling may still matter at 1B/256K (s=d full-rank), but
it is not the pilot-scale bottleneck — de-prioritize until Lever 1 lands.

**Baseline loss-by-position (v27 mem-v3 vs transformer, `results/loss_by_position/memv3_summary.json`):**
mem-v3 effective context is now ~64–256 tokens (vs ~16 for v1): it *beats* the transformer at
0–1 (6.10 vs 6.54) and 1–4 (5.60 vs 5.91), and the gap to transformer is down to ~0.5–0.7
(vs ~1.9 for v1), opening in the 16–256 range and flat beyond. The remaining ~0.6 retrieval
plateau is exactly the single-vector readout limit that block_readout targets.

**v28 block_readout result — NEGATIVE on the target slope (Dec 2026,
`results/loss_by_position/memv3_br_summary.json`):** the first-cut multi-slot readout
(2000 steps, seed 0, best val 5.2023 vs v27 5.1183) does **not** move the 16–256 retrieval
plateau. Loss-by-position vs v27 mem-v3: 4–16 improved (5.374→5.160), 16–64 unchanged
(5.235→5.250), 64–256 ~flat (5.139→5.117), 256–2048 worse (5.126→5.152; 5.147→5.237);
overall 5.143→5.195. Gap to transformer in 16–256 stays ~0.58–0.70. So the block-attended
concat summary (D→2D, same node vectors) is not enough — the "lossy single vector per block"
side of the problem remains; Lever 1's real form (K channel vectors *inside* each tree node,
content selection among them) is still untested.

**v30 resume 2000→2600 of v28 (Dec 2026, `results/memv3_br_2600/`):** both arms improved
with the extra ~30% tokens but the gap **widened**: mem best **5.0534** (@2300; step 2600
5.1702) vs v28 5.2023; transformer best **4.2161** (@2500; 2600 4.4004) vs v28 4.4350;
gap 0.767 → **0.837 nats**. This does not rescue `block_readout` (gates still FAIL); more
LM steps don't close the gap. Session timing: resumed mem 1,684 tok/s (11,675 s for 600
steps), transformer 2,131 tok/s (9,226 s); both exit 0.

**Beyond-train-ctx eval (Dec 2026, `results/loss_by_position/memv3_br_beyond_ctx_summary.json`):**
ran the v28 checkpoints (trained ctx2048) at ctx 4096 (bs1×10 iters) and 8192 (bs1×6) on the
CPU kernel, `build_ctx=8192` for both (state_dict shapes unchanged; mem shares merge weights
across all 13 levels, transformer RoPE tables non-persistent). **No extrapolation gain, but no
blow-up.** Within-run out-of-range vs in-range buckets: mem beyond-train 2048–4096 **5.261**
vs in-range 64–2048 ~5.17–5.24 (+~0.05); ctx8192 avg 2048–8192 **5.350** (est 4096–8192
~5.39). Transformer 2048–4096 **4.788** vs in-range ~4.43–4.58 (+~0.25); ctx8192 avg
2048–8192 **5.118** (est 4096–8192 ~5.28). Relative degradation beyond train ctx is larger
for the RoPE transformer, so the absolute gap narrows from ~0.6 nats in-range (16–256) to
~0.3 at 2048–4096 and ~0.1–0.2 at 4096–8192 — but the transformer stays better at every
bucket, and neither model improves with >2048 context. Caveat: single-seed, ctx8192 has
only 6 windows (0–16 buckets noisy: e.g. transformer 0–1 = 8.46 is sampling noise; long
out-of-range buckets average 12k–37k tokens so the direction is reliable).

## 3. Lever 1 (multi-slot readout) — the architectural change

The 16–256-token retrieval gap (flat loss-by-position after ~16 tokens) is the single-vector
prefix summary. The tree *already* computes O(log N) disjoint Fenwick blocks per prefix — the
infra to expose them exists (`_prefix_attention` in `src/gtcausal/model.py` gathers the blocks;
it was a wash only because each block was a lossy single vector). The change:

- Each tree node holds **K channel vectors** instead of 1 (merge becomes pairwise per channel,
  or a K×K interaction).
- The readout selects/attends over the **O(log N) live blocks** (content-based, the
  log-linear-attention routing) rather than collapsing to one pooled vector.
- Preserve the additive registers `M/z/c` untouched so counting/recall stay exact.

Target signature: decode state `O(K·log N)` vectors (linear in K, log in N — the "capacity for
context" trade made correctly). At K=16, d=1024, 256K: ~27 MB/layer decode state, fine.

**First cut shipped (commit `3992155`):** `block_readout` flag widens the readout D→2D by
concatenating the additive fold `P` with a content-attended summary over the O(log N) Fenwick
blocks (`tok_out` context_dim=2D). Decode mirrors it (O(log N) state preserved; 3 new
decode-equiv tests). **d512/ctx256/300-step smoke: tie (6.959 vs 6.943 baseline)** — perplexity
neutral at this scale, as expected. **2000-step scaling + loss-by-position (v28): NEGATIVE on
the 16–256 slope** (see §2) — widening the readout with the same single-vector-per-block tree
does not recover the missing retrieval capacity.
**Capability gates (v29, `results/block_readout_suite_probe.json`, 5000 steps, seeds 0/1/4/5):
FAIL.** `mem_count_unit` + block_readout: MQAR8 **0.5497** (vs 0.9823 without; all 4 seeds
below 0.9: 0.268, 0.863, 0.836, 0.232), counting N256 0.9622 (seed4 0.874); `mem` control:
MQAR8 0.8742 (seed4 0.667), counting N256 0.9094 (seed0 0.639). Per-seed logging shows the
damage is seed-bimodal, hidden by means. **Reject the first-cut block_readout** (negative on
target slope + breaks recall/counting); next lever is K channel vectors *inside* tree nodes
(node capacity) rather than an attended concat over single-vector blocks.

**K-channel node first cut (implemented Dec 2026, config `node_channels=K`):** each leaf emits
K channel vectors (`LeafShift` out width K·D; token repr = channel mean rescaled by √K to
preserve single-channel init variance). Bottom-up merges and the additive prefix fold apply the
shared merge independently per channel (so additive registers/counting are untouched); readout
content-attends over all O(K·log N) live block channels (`_channel_block_attention`), and the
K-channel prefix fold is averaged to D (×√K). Decode keeps the Fenwick stack of `[B,K,D]` nodes
and mirrors the channel attention (`O(K·log N)` state; `tests/test_node_channels.py` verifies
bit-for-bit parallel/decode equivalence including `block_readout` and expander). Suite arms
`mem_count_unit_h4_k{2,4,8}` wired through `flm_suite.py`/`train.py`/`run_scaling_kaggle.py`.

**K-channel capability gates (v36, Dec 27 2026, `results/kchannel_suite_probe.json`, seeds 0/1,
5000 steps, baseline K=1 = h4 from `multihead_suite_probe.json`):** K=2 cN256 0.8693 (seed1
0.7385), MQAR4 0.9995, MQAR8 0.9781; K=4 cN256 **0.9896** (seed0 0.9990, seed1 0.9802), MQAR4
1.0, MQAR8 0.9516; K=8 **FAIL/collapse** cN256 0.8818, MQAR4 0.6406 (seed0 0.281), MQAR8 0.1323
(seed0 0.265, seed1 0.0). Baseline K=1: cN256 0.9521, MQAR4 1.0, MQAR8 0.9948. So K=2/4
preserve the recall/counting spine (K=4 best counting N256) but do not improve the capability
gates — reject K=8. Decisive test is LM loss-by-position: v37 runs d512/ctx2048 K=2 and K=4 mem
arms (1400 steps, paired on 2 GPUs) vs v35 K=1 baseline. Gate note: v36 ran before the √K
init-scale fix; architecture unchanged, initialization scale only.

## 4. Combination matrix (run order)

1. `probe_capacity.py`: state ∈ {16,64,128} × MQAR{8,16,32} pairs. *(done: no trend §2)*
2. `probe_capacity.py`: state ∈ {64, 128, 256} × MQAR{16,32,64} pairs (harder ceiling).
   *(done Dec 2026: still no trend, `results/probe_capacity_hard.json`, §2)*
3. Multi-head assoc memory (h heads × s) vs single wide s, same total rank — which scales
   better per param? *(done Dec 2026, `results/multihead_suite_probe.json`, §2: 4-seed,
   4×16 `mem_count_unit_h4` MQAR8 mean 0.9336 vs 1×64 0.5487, counting N32/N128 ~1.0 both,
   N256 0.813 vs 0.929 (seed-sensitive); LM smoke v33 d512/ctx256/300: 4×16 6.852 vs 1×64
   7.061. v34 seeds 2/3 complete; v35 1400-step d512/ctx2048 validation complete: mem 5.3596
   vs transformer 4.7677 @1400 — relative gap unchanged vs v27; loss-by-position: 16–256
   relative gap ~0.52–0.55, no clear gain over state-16; not promoted.)*
4. Multi-slot K ∈ {2,4,8} block bank on the suite (MQAR8 + counting) + a local LM smoke
   (d512) to check the 16–256 slope moves. *(gates v36 done: K=2/4 preserve, K=8 fails; LM
   K=2/4 vs K=1 d512/ctx2048 1400-step runs v37: K=4 OOM on T4, K=2 in flight; loss-by-position next.)*
5. Multi-slot + full-width mem + param-reallocation (reduced design) → pilot at ctx4096/8192,
   then a 1B-token cycled-ctx run with evals at 4K/16K/64K/256K.

**Pilot-scale checkpoints (Dec 2026, v28 memv3_br):** beyond-train-ctx eval at ctx 4096/8192
shows no extrapolation gain but no blow-up: mem out-of-range 2048–4096 5.26 / 2048–8192 5.35 vs
in-range ~5.17–5.24; transformer 2048–4096 4.79 / 2048–8192 5.12 vs in-range ~4.43–4.58 —
transformer degrades faster beyond 2048 but stays ahead in every bucket
(`results/loss_by_position/memv3_br_beyond_ctx_summary.json`).

## 5. Baselines for 256K (add before claiming anything)

- Log-linear attention (`github.com/HanGuo97/log-linear-attention`) at matched params/tokens.
- Mamba-2 / SSD (CUDA-only; run on Kaggle).
- Our own `mem` at `s=d` with QKV-norm = full-rank linear attention (the honest internal ceiling).

## 6. Risks / unknowns

- Multi-slot all-to-all merge is O(K²·N·log N) prefill — keep K small or use pairwise merges.
- Content-selection routing may reintroduce the "selecting among lossy summaries" failure (A2);
  the fix is richer blocks (K>1), not better attention over K=1 summaries — test both.
- Length extrapolation: only `M/z/c` are exact at any length; the tree merge is order-fixed but
  not associative under norm — validate decode≡parallel at every K.
