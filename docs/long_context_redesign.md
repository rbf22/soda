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
| `memv3` | on | small | off | current baseline (full/current mem-v3) |
| `tree_only` | on | none | off | tree-only decomposition |
| `mem_only_small` | off | small | off | memory-only small |
| `mem_only_large` | off | large+decay | off | memory-only large |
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
python scripts/run_arm.py --arm memv3 --data_dir /path/to/data --out_dir results/arms --seed 0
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

Local verification commands:

```bash
PYTHONPATH=src python3 -m pytest tests/test_context_pathways.py -q   # 49 pathway tests
PYTHONPATH=src python3 -m pytest tests/test_linear_attention.py -q   # 5 GLA tests
PYTHONPATH=src python3 -m pytest -q                                  # full suite
python3 scripts/run_arm.py --arm all --smoke --out_dir /tmp/soda_arm_smoke
```

Kaggle status note: v37 K=2 validation (tagged `e07b195`) is complete and archived in
`results/memv3_kch.json` (+ logs in `results/memv3_kch/k2/`): K=2 reached val 5.3378 vs
v35 K=1 5.3596 (transformer control 4.7677) at 1.55x wall time/step and +8.8% params —
marginally better but not a cost-normalized win; K=4 OOMed on T4. No further Kaggle GPU
architecture runs are planned.
