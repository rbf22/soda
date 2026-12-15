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
| 1 | **Multi-slot Fenwick block bank** (K channels/node + content selection) | widens per-token readout O(d)→O(K·d) | O(K·log N) — still log in N | **needs impl** (big) |
| 2 | **Assoc memory full-width / multi-head** (rank-16 → s=d or h×s) | recall spine capacity (exact retrieval) | O(s²) state (fine at s=d) | config-only, **testing now** |
| 3 | **Param reallocation** (94% per-token MLPs → context mixing) | funds #1/#2 at fixed params | — | spec exists (1B plan) |
| 4 | **Cycled/curriculum training + extrapolation evals** | length generalization | — | probe infra exists |

## 2. Lever 2 first (recall spine) — the current test

`scripts/probe_capacity.py` measures MQAR at **8/16/32 pairs** (chance 1/16) under the mem-v3
config (pna + qkv_norm + value_norm + unit `c`), across assoc state `s ∈ {16, 64, 128}`, with a
short→long curriculum. Hypothesis: rank-16 caps recall below 32 pairs; larger `s` (now bounded
by QKV-norm) raises the ceiling. First run: `results/probe_capacity.json` (local MPS, in flight).

Why state scaling matters for 256K: `M = Σ kᵢvᵢᵀ` with rank-s is the model's exact-retrieval
mechanism; s=16 at d1024 is 1/64 of width and can hold ~16 orthogonal associations. A 256K
context with real content needs rank ~d (full-rank linear attention) or multi-head h×s. The
earlier state-16→64 *failure* was pre-QKV-norm (unbounded readout); re-test under mem-v3.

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

## 4. Combination matrix (run order)

1. `probe_capacity.py`: state ∈ {16,64,128} × MQAR{8,16,32} pairs. *(running)*
2. `probe_capacity.py`: state ∈ {64, 128, 256} × MQAR{16,32,64} pairs (harder ceiling).
3. Multi-head assoc memory (h heads × s) vs single wide s, same total rank — which scales
   better per param?
4. Multi-slot K ∈ {2,4,8} block bank on the suite (MQAR8 + counting) + a local LM smoke
   (d512) to check the 16–256 slope moves.
5. Multi-slot + full-width mem + param-reallocation (reduced design) → pilot at ctx4096/8192,
   then a 1B-token cycled-ctx run with evals at 4K/16K/64K/256K.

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
