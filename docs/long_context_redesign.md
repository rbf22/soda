# Long-context architecture redesign (Dec 2026)

**Status:** architecture switches implemented + tested; comparison arms defined and smoke-checked;
Stage 0 long-context harness complete (streaming chunked prefill, long-doc corpus/eval,
GLA baseline, cost accounting); Stage 1 decomposition runs planned on Lambda, not Kaggle.
**Goal reframed:** the scoreboard is **cost-normalised long-context quality** against
linear-attention / SSM peers (benchmark quality per FLOP and per byte of decode state),
not 2K validation loss against a softmax transformer.

## 1. Diagnosis (why mem-v3 stalls)

From the review of code, docs and results (`docs/256k_capacity_roadmap.md`,
`results/loss_by_position/memv3_summary.json`, T-scaling probes):

1. **The tree compresses first and selects later.** The prefix readout is a query-independent
   budget fold (`sum_rmsnorm` is not even associative); each token gets the same lossy summary,
   whereas attention selects before compressing.
2. **The associative memory is tiny.** State 16–64 per layer vs ~10^5 state elements in
   Mamba-2-style models (heads x 64 x 128). Weights are linear and unsharpened, there is no
   decay/position, and the unit-count readout saturates after ~100 tokens.
3. **Compute is in the wrong place.** ~94% of parameters live in per-token MLPs, only ~6% in
   context mixing. Long-context ability is bounded by that ~6%.
4. **Eval data barely tests long range.** FineWeb-Edu validation improves only ~0.08 nats
   beyond 256 tokens, so 2K LM loss mostly measures local modelling.
5. **Prior tuning did not move the needle.** v35 4x16 multi-head was ~neutral at LM level;
   K=2 tied at step 500 and was ~35% slower; K=4 OOMs on a T4.

## 2. Architecture changes (implemented)

All changes are opt-in; the default config reproduces the legacy model exactly.

| Component | Switch | Default (legacy) | New behaviour |
|---|---|---|---|
| Tree pathway | `tree_context` | `True` | `False` zeroes prefix context `P`; tree params stay in the state dict so shapes match; token MLP still runs on leaf `u` |
| Memory size | `associative_mem_state`, `associative_mem_heads` | 0 / 1 | large memory = `state = d_model`, `heads = 8` (head dim 64 at d512) |
| Memory decay | `associative_mem_decay`, `associative_mem_decay_half_life_min/max` | off | per-head fixed recency `lam_h = exp(-softplus(a_h))` on `(M, z)`; half-lives initialised log-spaced in `[min, max]` (64..4096 tokens) |
| Chunkwise form | `associative_mem_chunk_size` | 0 (legacy prefix sums) | `>0` runs the chunkwise decayed prefix, memory `O(T*C)`; **required** for decay |
| Sliding attention | `sliding_attn_window`, `sliding_attn_heads` | 0 / 8 | overlapping causal window over the last `W` tokens, RoPE absolute positions, own pre-norm residual branch |
| Weight decay | — | — | `decay_rate` parameters are excluded from AdamW weight decay in `scripts/train.py` |

Invariants kept:

- Legacy path (`chunk_size=0`, `tree_context=True`, `sliding_attn_window=0`) is default and
  bit-compatible with the previous model (`test_decode_equivalence` passes unchanged).
- Raw memory readout is retained (normalised/hybrid readouts hurt counting probes:
  `mem_norm` 0.69 / `mem_hybrid` 0.39 vs raw 0.99 at N256); the `c` count register is exact
  and **never decayed**.
- Decode equivalence holds for every switch: `tests/test_context_pathways.py` checks
  step-by-step `decode_logits` against the parallel forward for tree-off, chunked/decayed
  memory, sliding window, and all combined.

### Chunkwise decayed memory (math)

State per head: `S_t = lam_h S_{t-1} + key_t v_t^T`, `lam_h in (0, 1)`.
Readout at token `t` is the **exclusive** prefix `raw_t = sum_{j<t} lam_h^(t-1-j) (q_t . key_j) v_j`.
The normaliser `z` is carried by appending a constant-ones column to `v` (state width
`head_dim + 1` when `collect_z`), so `z` decays at the same rate as `M`; the unit `c` register
does not decay.

Within a chunk of length `L` (rows `i`, keys `j`), the intra-chunk weights are
`lam^(i-1-j)` for `j < i` (zero otherwise). The chunk state is
`S_chunk = sum_j lam^(L-1-j) key_j v_j^T`, and the next chunks are read as
`(lam^i q_i)^T S_in` with `S_in <- lam^L S_in + S_chunk`. No inverse powers of `lam` are
ever formed, so arbitrary decay rates are numerically safe. Decode uses the same recurrence
via `init_state` / `readout_state` / `push_state`.

### Sliding-window attention

`SlidingWindowAttention(d, n_heads, window, max_len)` computes exact causal attention over
the last `window` tokens (current included) with RoPE absolute positions, chunked into
`window`-sized query blocks with one look-back block of keys, so attention memory is
`O(T*W)` rather than `O(T^2)`. Decoding keeps only the last `window - 1` rotated `(k, v)`
pairs per layer.

## 3. Comparison arms

Launcher: `scripts/run_arm.py` (wraps `scripts/train.py`). Common GT defaults at full scale:
d512 / n16 / ctx2048 / `pna` / leaf+gate MLP hidden 1024 / batch 1 x grad_accum 16 / lr 6e-4.
"Small memory" = state 64, 1 head, global, QK+value norm, unit count + saturating readout
(the current mem-v3 recipe). "Large memory" = state `d_model`, 8 heads, same norms/count,
decay on, chunk size 256.

| Arm | Tree | Memory | Sliding | Notes |
|---|---|---|---|---|
| `memv3_delta` | on | small (delta rule, chunked) | off | current small-memory baseline (RWKV-7 `A_t != I`; old `memv3` arm dropped) |
| `looped_memv3` | on | small | off | half the unique layers looped twice, per-LI heads, aux loss 0.1 |
| `looped_memv3_delta` | on | small (delta rule, chunked) | off | looped_memv3 + delta-rule memory |
| `tree_only` | on | none | off | tree-only decomposition |
| `mem_only_small` | off | small | off | memory-only small |
| `mem_only_large` | off | large+decay | off | memory-only large |
| `mem_only_large_delta` | off | large (delta rule, chunked) | off | memory-only large + delta-rule memory |
| `tree_mem_large` | on | large+decay | off | tree + large memory |
| `sliding_mem_large` | off | large+decay | window 256 | sliding + large memory |
| `sliding_tree_mem_large` | on | large+decay | window 256 | sliding + tree + large memory |
| `sliding_mem_small` | off | small | window 256 | sliding + small memory |
| `sliding_transformer` | — | — | window 256 | sliding-window transformer (baseline b2, d512 n16 h8) |
| `gla_512` | — | — | — | gated linear attention control (baseline b3, d512 n16 h8, head dim 64, chunk 256) |
| `transformer_512` | — | — | — | full transformer control (b1, d512 n16 h8) |
| `transformer_768` | — | — | — | full transformer control (b1, d768 n16 h12, prior scaling control) |

Usage:

```bash
python scripts/run_arm.py --arm memv3_delta --data_dir /path/to/data --out_dir results/arms --seed 0
python scripts/run_arm.py --arm sliding_mem_large --dry_run
python scripts/run_arm.py --arm all --smoke --out_dir /tmp/soda_arm_smoke   # tiny local check
```

Planned full run matrix: d512, n16, ctx 2048, 2 seeds, ~1B tokens per arm (Lambda, not Kaggle).
All arms are smoke-verified locally (4 steps, CPU, tiny d64/n2/ctx128).

`scripts/eval_loss_by_position.py` accepts the same new switches so checkpoints built with
any arm can be evaluated (pass the same flags used at training).

## 4. Staged plan

- **Stage 0 — long-context harness (in progress).**
  - *Done:* chunked prefill with cross-chunk state carry. `AssociativeMemory.forward_chunk`
    carries the chunkwise/decayed state + count register; `SlidingWindowAttention.forward_chunk`
    carries the KV cache (RoPE is dynamic beyond the precomputed buffer, so context can exceed
    `max_train_len`); `GTCausalLM.forward_chunk` handles the tree-off arms (including the
    leaf-shift previous token); `TransformerLM.forward_chunk` supports b1 (unbounded KV) and
    b2 sliding-window KV. Exact parity to the parallel forward is tested in
    `tests/test_context_pathways.py` (including sequences longer than `max_train_len`).
  - *Done:* `scripts/eval_long_context.py` — streams documents in `--prefill_chunk` chunks,
    supports `--docs` text/code files (GPT-2 tokenizer) or `data_dir/val.bin`, reports
    per-token NLL by position bucket, throughput, and per-doc losses.
  - *Done:* `scripts/cost_report.py` — per-arm parameter breakdown (token pathway vs context
    mixing), analytic forward FLOPs/token (projections + chunk/sliding/full attention terms),
    and decode state elements/bytes (memory state, KV cache, Fenwick stack) at a given context
    length. E.g. at d512/n16: memv3 191.6M params / 9.9% context mixing / ~3.3 MB fp32 decode
    state; sliding+large-memory 223.0M / 22.6% context mixing / ~18.8 MB; full transformer
    d512 92.9M / 18.1% / ~134 MB at ctx 2048 (sliding window 256: ~16.7 MB).
  - *Done:* `src/baselines/linear_attention.py` — GLA baseline (model `b3`, arm `gla_512`):
    data-dependent per-head decay `g_t = softplus(gate_proj(x_t) + b_h)` with log-spaced
    half-life init (16..4096), chunked exclusive readout, RMSNorm + SwiGLU, tied embeddings.
    Exact chunk-size invariance, token-recurrence equivalence and streaming parity beyond ctx
    are tested in `tests/test_linear_attention.py`; wired into `train.py`, `run_arm.py`,
    `eval_long_context.py`, and `cost_report.py` (2.1 MB fp32 decode state at d512/n16 vs
    16.7 MB sliding transformer and 134 MB full transformer).
  - *Done:* `scripts/build_long_docs.py` — builds `data/long_docs/` (git-ignored): 8 curated
    Project Gutenberg public-domain books (11k–849k GPT-2 tokens each) and 5 concatenated
    repo code/markdown docs (25k–63k tokens each), with manifest. `eval_long_context.py
    --docs 'data/long_docs/books/*.txt'` evaluates streamed NLL by position bucket up to
    any doc length (verified on a 4K-token book with 512-token chunks).
- **Stage 1 — decomposition runs.** The arm matrix above at 2K to identify which context
  pathway earns its parameters/compute. Decision: keep a component only if it improves
  cost-normalised quality on the long-doc eval set.
- **Stage 2 — length curriculum.** 2K -> 8K -> 32K (-> 128K), using the surviving hybrid;
  verify gains on long-doc eval, not just loss-by-position on 2K web text.
- **Stage 3 — scale.** Only if Stage 2 passes: scale the hybrid and compare against
  same-cost linear-attention/SSM peers at matched tokens/FLOPs.

## 5. RWKV-7 delta rule, weight-tied looping, and speculative rollback (Dec 28 2026)

Three testable extensions were added without changing any legacy default path:

**A. RWKV-7 delta-rule associative memory (`associative_mem_rule="delta"`).**
Per-token affine state update `T_t = P_t T_{t-1} + Q_t` with
`P_t = diag(w_t) - k_t (a_t * k_t)^T`, `Q_t = k_t v_t^T`, evaluated with the vectorized
chunkwise solver. New config/CLI switches: `--associative_mem_rule {additive,delta}`,
`--associative_mem_delta_a_bias_init` (default `-1.0`). Keys are L2-normalized; `w_t =
exp(-softplus(w_proj + w_bias))` is initialized from the log-spaced half-life range and
`a_t = sigmoid(a_proj + a_bias)`. The exact additive count register `c` is kept unchanged
and never decayed. Delta requires `chunk_size > 0` (the legacy `chunk_size == 0`
delta Fenwick-stack path was removed in the Dec 28 cleanup) and matches step decode and
streaming prefill. `memv3_delta`, `looped_memv3_delta`, and
`mem_only_large_delta` arms are wired through `run_arm.py`, `train.py`,
`eval_loss_by_position.py`, `eval_long_context.py`, and `cost_report.py`.
Risk: the delta rule overwrites repeated keys (counting state saturates where additive
accumulates), so gate with `scripts/probe_delta_rule.py` (counting N=32/128/256 and
MQAR8/32, additive vs delta) before any LM scaling run.

**Delta readout init fix (Dec 28 2026).** A local MPS follow-up on easy MQAR exposed a
real bug: pre-fix delta stayed at chance (0.25) while additive reached 1.0/0.97
(`results/probe_delta_rule_mqar_pre_fix.json`), because L2-normalized keys (norm 1) make
the raw recall readout `sqrt(head_dim)` smaller than additive RMS-normalized keys (norm
`sqrt(head_dim)`): at model init delta memory output norm was ~1.7 vs additive ~7.7 with
the standard 0.02 `o_proj` init. The chunked delta forward *and backward* match a naive
RWKV-7 recurrence (grad diffs ~1e-5), so the scan was correct. Fix: `GTCausalLM.__init__`
scales only the **recall columns** (`[:output_width]`) of the delta `o_proj` weight by
`sqrt(head_dim)` in-place; the exact count-register column keeps the normal scale (scaling
it degraded counting). Verified locally: post-fix delta easy MQAR L10 **0.996** / L18
**0.940** at 800 steps **without gradient clipping**, repeated-key overwrite MQAR L10
**0.998** / L18 **0.982** (`results/probe_delta_rule_mqar_fixed.json`), and clipped
delta counting N32/N128/N256 = **1.000 / 0.973 / 0.835** at 800 steps
(`results/probe_delta_rule_counting_fixed.json`, up from 1.000 / 0.800 / 0.734 pre-fix).
With the probe's grad clipping (norm 1.0), easy MQAR delta is much lower (T4 .386/.317;
CPU/MPS .46-.55), while overwrite stays .997/.978 — easy MQAR training is clipping/lr
sensitive. Regression test: `test_delta_o_proj_init_scaled_by_sqrt_head_dim`.

**B. Weight-tied looping with per-LI heads.**
Config/CLI switches `--n_loops` (repeat the same `layers` stack; unique layer count can
be halved), `--loop_li_heads/--no-loop_li_heads` (separate LM head per loop index), and
`--loop_aux_weight` (per-LI auxiliary cross-entropy in `train.py`; 0 = off). Final
logits still use the tied `lm_head`; per-LI logits are available from
`model.forward_loop_logits(x)`, `model.forward_aux(x)` (`(final, per_li)`),
`decode.decode_loop_logits(model, ids)`, and `GTCausalDecoder.step(..., return_all=True)`.
Decoder state and streaming prefill carry one state per `(loop index, layer)`. Diagnostic
probe: `scripts/probe_looping.py` (per-LI loss and per-position buckets, greedy agreement
between early-LI drafts and final head). `looped_memv3`/`looped_memv3_delta` arms use
`n_layers//2` unique layers, `n_loops=2`, `loop_aux_weight=0.1`.

**C. Exact snapshot/rollback for pipelined speculative decoding.**
`GTCausalDecoder` now exposes a persistent session: `reset_session()`, `step(token_ids,
return_all=False)`, `snapshot()` -> `DecodeSnapshot`, and `restore(snapshot)`. Because all
state updates are functional (new tensors / copied Python containers), snapshots are
reference copies and restore performs **zero model replay** (verified bit-identical
continuations across tree-stack, chunked/decayed, delta-rule, sliding-window, expander,
and looped state). `scripts`/tests cover greedy speculative verification with reject ->
restore -> replay-accepted-only matching sequential greedy decoding exactly.

**Tests added:** `tests/test_delta_rule.py` (chunked == naive RWKV-7 recurrence, Fenwick
stack == chunked, decode/streaming parity, repeated-key saturation, gradients, config
validation), `tests/test_looping.py` (parameter tying/head counts, per-LI logits, decode
and streaming parity, gradients), `tests/test_speculative_rollback.py` (bit-identical
rollback, repeatable branches, no-replay restore, full greedy speculative loop; plus
low-precision bf16/fp16 delta forward/decode and long repeated-key stability, chunk sizes
through 1024 including learned-softplus streaming, extreme-decay adaptive sub-chunking,
and snapshot isolation when the base
session advances / multiple live snapshots). Full
suite: **357 passed** locally (`PYTHONPATH=src python3 -m pytest -q`). Smoke
`run_arm.py` checks for `memv3_delta`, `looped_memv3`, `looped_memv3_delta`, and
`mem_only_large_delta` complete 4 steps on CPU; `probe_delta_rule.py --quick` and
`probe_looping.py --quick` run end-to-end (quick runs are structural smoke checks only,
not accuracy gates). `scripts/kaggle_validation.sh` is the Kaggle job wrapper: CPU sibling
runs tests + quick probes + cost checks; the T4 kernel runs the full delta/loop probes and
short realistic-config arm smokes. `cost_report.py` scales looped-arm FLOPs and decode
state by `n_loops` and groups per-LI heads under `output_heads`.

Local verification commands:

```bash
PYTHONPATH=src python3 -m pytest tests/test_context_pathways.py -q   # 49 pathway tests
PYTHONPATH=src python3 -m pytest tests/test_linear_attention.py -q   # 5 GLA tests
PYTHONPATH=src python3 -m pytest -q                                  # full suite
python3 scripts/run_arm.py --arm all --smoke --out_dir /tmp/soda_arm_smoke
```

**Kaggle validation (Dec 28 2026, commit `4e019e0`):** CPU sibling
`rfenwick/sodacan-cpu-eval` v9 and T4 kernel `rfenwick/sodacan` v38 both completed.
CPU/GPU pytest: 331 passed, 4 skipped (Python 3.13); arm dry-run, cost reports, and both
quick probes passed (`scripts/kaggle_validation.sh`; status in
`results/kaggle_validation_v38_status.txt`).

- **Delta rule counting gate (`results/probe_delta_rule.json`, 800 steps, d64/n2/state32):**
  additive 0.995 / 0.254 / 0.252 vs delta **1.000 / 0.800 / 0.734** at counting
  N=32/128/256. The delta rule preserves long-range counting (the exact additive count
  register keeps N=256 well above the additive baseline). **MQAR is inconclusive:** both
  rules stayed at chance (additive 0.060/0.057, delta 0.080/0.067 for 8/32 pairs); this
  32-key/16-value probe at 800 steps/lr3e-4 is too hard — the earlier easy MQAR probe
  (8 keys/4 values, 4 train pairs) needed 4000 steps at lr1e-3. Need a longer/easier MQAR
  follow-up before reading delta vs additive on recall.
- **Loop probe (`results/probe_looping.json`, 300 steps, n_loops=2, d64/n2):** per-LI
  loss li1 3.783, li2 3.605, final 3.580; greedy agreement with final li1 46.7%,
  li2 76.6% — later loops improve monotonically and LI2 is a useful draft head.
- **T4 realistic-config arm smokes (d512/ctx2048/bs1xga16, 4 steps, 131k tokens):**
  `memv3_delta` (192.6M params) val 10.191 -> 9.811 at ~190 tok/s, 696s;
  `looped_memv3_delta` (160.7M params, 8 unique layers x 2 loops) val 10.352 -> 10.012
  at ~188 tok/s, 701s. `mem_only_large_delta` OOMed at the first backward on T4
  (14.40 GiB allocated, 20 MiB request denied; 8 heads x 64 state) — do not run that arm
  at d512/ctx2048 on T4 without shrinking ctx/batch or using a larger GPU. Four steps is
  a memory/runtime smoke only, not a quality signal.

**Kaggle validation v39 (Dec 28 2026, commit `8a67e1f`/vectorized delta):** T4 kernel
`rfenwick/sodacan` v39 COMPLETE (pytest 340 passed, 4 skipped on Kaggle Python 3.13; all
steps rc=0, `SKIP_ARM_SMOKES=1`; status in `results/kaggle_validation_v39_status.txt`).
- Delta counting (clipped): additive 1.000 / 0.254 / 0.252 vs delta **1.000 / 0.885 /
  0.772** at N=32/128/256 (`results/probe_delta_rule.json`; up from v38 .800/.734).
  Delta probe wall time 47 s vs 98 s pre-vectorization.
- New MQAR probes (`results/probe_delta_rule_mqar.json`, lr 1e-3, 800 steps, clip 1.0):
  easy MQAR additive .983/.817 vs delta .386/.317; repeated-key overwrite additive
  .912/.625 vs delta **.997/.978** (the delta overwrite win is robust; easy MQAR delta
  is clipping/lr sensitive as noted above).
- Looping probe (`results/probe_looping.json`): LI1/LI2/final 3.783/3.605/3.580;
  teacher-forced greedy acceptance LI2 0.766 at k=1, mean **2.257 accepted tokens per
  4-token block** (LI1 0.876/4).

**Kaggle AMP smoke v40 (Dec 28 2026, commit `0da0ccc`):** T4 kernel
`rfenwick/sodacan` v40 COMPLETE: pytest **337 passed, 4 skipped** (Kaggle Python 3.13);
quick CUDA delta/loop probes rc=0; CUDA AMP (`dtype=float32`, `--amp --amp_dtype
bfloat16`, fp32 master weights) smokes rc=0 for `memv3_delta` (d128/n4/ctx256 bs2xga2,
4 steps, val 10.750, ~2006 tok/s) and `looped_memv3_delta` (val 10.688, ~1801 tok/s);
`FAILED_STEPS=0` (`results/kaggle_amp_smoke/status.txt`). This validates the sync-free
fp64-factor delta path on CUDA with AMP.

**Follow-up checks (Dec 28 2026, commit `af977a7`+):**
- **Low precision / chunk / resume:** delta scan+decode in bf16/fp16 finite and close to
  fp32 (tests added); long repeated-key fp16 recurrence bounded; chunk sizes
  1..1024 and learned-softplus streaming match (tests added); `--resume` at step 2 -> 4
  verified for `memv3_delta` and `looped_memv3_delta` (strict checkpoint load including
  delta `w/a` params and `li_heads`, finite loss continuing).
- **Rollback edge cases / snapshot cost:** added tests for base-session advancing after a
  snapshot, snapshot taken after a restore, and multiple live snapshots restored in any
  order (batch 3, delta+loops+sliding and tree-stack configs); all bit-identical.
  Snapshot benchmark (d128/n4, 2 loops, delta+sliding, 33-token prefill): 270 KB live
  decoder tensors, 144 tensor references; snapshot ~4 us, restore ~5 us, zero tensor copy.
- **Looping ablations (`results/looping_ablations/summary.json`, probe_looping 300 steps
  d64/n2/state16, 2 seeds):** aux loss + per-LI heads: LI1 3.747 / LI2 3.608 / final
  3.577; aux=0 per-LI heads stay at random (LI1 4.182, agreement 2.3%); shared heads aux
  0.1 final 3.632; unlooped n2 (same unique params ~548k) **3.313**; unlooped n4 (same
  effective depth, ~1.09M params) **3.398**. So looping is worse than unlooped at this
  budget. At 1000 steps (seed0) gap narrows: looped 2.342 vs unlooped n2 2.319 vs
  unlooped n4 2.243 (still not a cost-normalized win). Delta helps both: unlooped n2
  delta 3.204 vs additive 3.313; looped delta 3.516 vs looped additive 3.577. Theoretical
  speculative acceptance (teacher-forced greedy blocks, 300-step 2-seed): LI2 draft
  accepts 0.729 at k=1 / mean 2.05 tokens per 4-token block (delta looped ~same 2.05);
  at 1000 steps LI2 agreement 0.854, mean 2.74/4. Aux loss is essential for useful LI
  drafts; actual speedup not yet measured because reference decoder has no early-exit
  loop path.
- **Small LM A/B (pre-vectorization `results/lm_ab/summary.json`, post-vectorization
  `results/lm_ab/vectorized_summary.json`, d128/n4/ctx256 bs4, 300 steps, MPS fp32,
  data/smoke, 2 seeds for core pair):** `memv3` best val **7.476** / 20-batch
  position-bucket loss 7.514 / wall 71 s; `memv3_delta` best val **7.375** / LBP 7.500 /
  wall 76 s after vectorization (was 302 s pre-vectorization, ~3.5x slower than additive).
  Delta train/val loss is consistently ~0.10 lower on both seeds, but 20-batch LBP gain
  is small/noisy (~0.014). Seed0 post-vectorization looped arms: `looped_memv3` val
  7.492 / LBP 7.508 / 173 s; `looped_memv3_delta` val 7.372 / LBP 7.439 / 124 s — no
  cost-normalized win over unlooped delta (4.5x params 20.7M vs 9.2M).
- **Delta scan vectorization (commit `c8b6fff`):** `_chunked_delta_prefix` now solves
  the per-chunk delta recurrence via cumulative log-decay factors + unit-lower-triangular
  solves (`solve_triangular`) and computes all chunk affine summaries (`P_chunk`,
  `Q_chunk`) in parallel; only the sequential state carry and readout combination loop
  over chunks (no per-token Python loop). Cumulative logs keep pairwise decays stable.
  The CPU/CUDA path now uses fixed internal chunks (cap 64) with fp64 decay factors
  centered at half the chunk log-decay (`_DELTA_DOUBLE_MAX_LOG_RANGE=500`, numerically
  floored below that), eliminating the per-layer `.item()` host sync; MPS lacks float64
  and keeps the fp32 adaptive-subchunk fallback (cap 256, `_DELTA_MAX_LOG_RANGE=60`).
  Internal delta compute disables autocast and casts output back to input dtype. MPS
  forward+backward microbench (B1/T512/s64): H1 C64 **16 ms** (10x) / C256 **10 ms**
  (65x); H8 C64 **37 ms** (8x) / C256 **112 ms** (9x) vs old loops. LM A/B wall time for
  `memv3_delta` dropped 305->75.5 s (seed0) and 299->76.3 s (seed1) with essentially
  identical losses (val 7.3633->7.3637, LBP 7.4848->7.4858); `looped_memv3_delta`
  dropped 330->124 s. **Cleanup/training optimizations (Dec 28):** removed the legacy
  delta Fenwick-stack path (`delta_leaf`/`push_delta`/`_merge_delta`/`_query_delta`/
  `_forward_delta_fenwick` and its decode branch), moved vectorization bounds to module
  constants, made `associative_mem_rule="delta"` require `chunk_size > 0`, and dropped
  the old `memv3` arm from `run_arm.py`/`cost_report.py` (historical results retained).
  `train.py` gains `--amp` / `--amp_dtype` (mixed precision autocast with fp32 master
  weights and fp32 AdamW states; `run_arm.py` defaults to fp32 + `--amp` on CUDA; use
  `--no-amp` or explicit `--dtype` for pure-cast runs), and accumulates losses without
  per-microstep `.item()`/`isfinite` host syncs (one sync per optimizer step). Full
  suite now **357 passed**.

Kaggle status note: v37 K=2 validation (tagged `e07b195`) is complete and archived in
`results/memv3_kch.json` (+ logs in `results/memv3_kch/k2/`): K=2 reached val 5.3378 vs
v35 K=1 5.3596 (transformer control 4.7677) at 1.55x wall time/step and +8.8% params —
marginally better but not a cost-normalized win; K=4 OOMed on T4. No further Kaggle GPU
architecture runs are planned.
