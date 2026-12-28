# SODA: A Constant-State Tree-Mixer with Delta-Rule Associative Memory for Efficient Long-Context Language Modeling

**Robert Fenwick**  
*Independent researcher*  
Code and run logs: <https://github.com/rbf22/soda>

*GenRxiv preprint draft — 28 December 2026*  
*Status: methods + preliminary small-scale evidence + pre-registered Stage-1 protocol. The two 1B-parameter training runs have not been launched yet.*

---

## Abstract

Transformer language models spend quadratic compute and linearly growing key-value memory on context. We study **SODA**, a causal language-model architecture built from a Fenwick-tree token mixer, an associative memory with an exact additive count register, and optional sliding-window attention. The starting point is the GTFormer/LimeTree tree-mixer; we identify a limitation in its convex merge (it can route and select but cannot count/sum) and show that an additive merge restores exact counting at matched arithmetic cost.

This paper reports the architecture and engineering work needed to make the memory pathway competitive at scale: (i) an RWKV-7-style delta-rule associative memory with a vectorized chunkwise triangular solve and a corrected readout initialization; (ii) weight-tied looping with per-loop-index (per-LI) LM heads and auxiliary losses; and (iii) an exact reference-only snapshot/rollback API for self-speculative decoding. On CPU/CUDA the delta scan is implemented without a per-layer host sync and trains under mixed precision with fp32 master weights. The decode state of the SODA memory arms is constant-size in context length (for `memv3_delta` at d512/n16/ctx2048: ~0.64 MB fp32 including the Fenwick stack and memory state, versus ~134 MB for a full-attention transformer KV cache at the same context).

Evidence so far is deliberately bounded: synthetic capability probes, controlled small-scale language-model ablations, unit/decode/rollback tests, and Kaggle T4 smoke validations. Prior 200M-scale pilots exposed a sizeable loss gap for the earlier tree/memory recipe, which motivated the redesign. We therefore **pre-register a Stage-1 evaluation protocol on Lambda** at ~190M parameters to select the context pathway, followed by **two 1B-parameter training runs**: the Stage-1-selected SODA model and a parameter-matched dense Transformer++ control, each on a 20B-token budget. We specify the arms, metrics, go/no-go rules, and compute budget below. The 1B results are pending.

---

## 1. Introduction

Sub-quadratic sequence models promise cheaper long-context language modeling, but they trade away exact recall, counting, or length generalization. The GTFormer/LimeTree line proposes a hierarchical binary-tree mixer with linear memory and no attention. We previously showed that its convex merge can select and route, yet cannot compute cardinality: a convex parent is a weighted average of its children, so repeated merging can encode a proportion but not a count. Replacing the convex merge with an additive (gated) merge fixes counting at the same FLOPs and parameter count.

SODA extends that tree-mixer toward a long-context language model. Our design goal is not merely lower training FLOPs: for inference we want **constant or slowly growing decode state** so that token generation at long context does not pay a growing KV-cache cost. In the current design:

- A **Fenwick-tree prefix pathway** retains `O(log T)` live summary blocks per layer (for the tree-on arms).
- The **associative memory** has a fixed-size running state per layer (`O(state_dim^2)`), not a per-token KV cache.
- An optional **sliding-window attention branch** supplies exact local attention with a fixed `W`-token cache.
- The **delta-rule memory** replaces the additive memory update with the RWKV-7-style affine recurrence, giving overwrite semantics and a gated recurrence while keeping the exact additive count register separate.

We also study two inference-oriented extensions:

1. **Weight-tied looping with per-LI heads.** The same layer stack is applied `n_loops` times; each loop index has an optional LM head and auxiliary loss, so earlier loops can act as cheap draft heads for self-speculative decoding.
2. **Exact snapshot/rollback.** A persistent decoder session exposes `snapshot()`/`restore()` with reference-only copies and zero model replay, verified bit-identical across stack, chunked, decayed, delta, sliding-window, expander, and looped state.

The contributions of this report are:

- A clear statement of the convex-merge counting limitation and the additive fix, with a reproducible codebase and probe suite.
- A vectorized, numerically stable chunkwise delta-rule memory implementation, including a readout-initialization correction discovered by capability probes.
- Weight-tied looping/per-LI heads and no-replay speculative rollback with exactness tests.
- AMP fp32-master training and a sync-free CPU/CUDA delta fast path suitable for Lambda scale-up.
- A previously unmeasured constant-state characterization and a concrete, budgeted Stage-1 protocol leading to two 1B-parameter runs.

---

## 2. Related Work

**Tree-mixers and GTFormer/LimeTree.** GTFormer and its language-model follow-up LimeTree replace self-attention with hierarchical binary-tree message passing. Their merge is convex, giving a bounded-output guarantee. Our counting analysis shows this guarantee also precludes summation/cardinality, and that an additive gated merge restores counting at equal cost.

**Linear attention and gated delta rules.** Gated linear attention (GLA) and delta-net variants maintain matrix-valued recurrent state with learned decays. RWKV-7 introduces a rank-one delta update `P_t = diag(w_t) - k_t (a_t k_t)^T` with per-token in-context gates. We implement that recurrence as a chunkwise associative scan and keep an exact additive count register that is never decayed.

**Looping and self-speculation.** LoopSpec-style weight-tied looping reuses a layer stack and exposes intermediate heads as draft predictors. Our per-LI heads and persistent decoder session are built to make speculative verification exact and rollback cheap; the theoretical acceptance curves are measured in our loop probe, while an early-exit decoder path is left for future deployment work.

---

## 3. Method

### 3.1 Causal tree-mixer and the counting fix

A `TreeMixerLayer` performs, per layer:

1. a left-shifted leaf update (`LeafShift`),
2. a bottom-up pairwise merge over a balanced binary tree,
3. a top-down prefix broadcast,
4. a gated token update, followed by a SwiGLU token-wise MLP.

With a convex merge, a parent is a convex combination of its children; by induction every node lies in the convex hull of its leaves. The root can represent a proportion but not a sum. With an additive gated merge, `parent = left + g * right`, the root can retain count information. Our implementation keeps legacy defaults unchanged and adds switchable merge forms.

### 3.2 Associative memory: additive and decayed variants

The base memory state per head is a matrix `M = sum_t k_t v_t^T`, a key normalizer `z = sum_t k_t`, and an exact additive count register `c = sum_t c_t`. `c` is never normalized or decayed. For chunkwise causal decay (`associative_mem_decay`), each head has a fixed recency decay `lam_h = exp(-softplus(a_h))` and computes the exclusive prefix readout

\[
  \mathrm{raw}_t = \sum_{j<t} \lambda_h^{\,t-1-j} (q_t \cdot k_j) v_j .
\]

The chunkwise form uses `scores_{ij} = (q_i \cdot k_j) \lambda^{i-1-j}` for `j < i`; no inverse powers of `lambda` are formed. The `c` register is not decayed.

### 3.3 RWKV-7 delta-rule memory

For `associative_mem_rule="delta"`, each token writes an affine transformation on a key-by-value state `T`:

\[
  T_t = P_t T_{t-1} + Q_t,\qquad
  P_t = \operatorname{diag}(w_t) - k_t (a_t \odot k_t)^T,\qquad
  Q_t = k_t v_t^T .
\]

Keys are L2-normalized; keys and values have optional RMS normalization; `w_t = exp(-softplus(w_proj u + w_bias))` and `a_t = sigmoid(a_proj u + a_bias)`. The additive count register remains exact and undecayed.

**Vectorized chunkwise solver.** Within a chunk, define `W_t` as the delta-corrected value written by token `t`. The recurrence is solved as the unit-lower-triangular system

\[
  (I + L) W = V - A_{\text{state}} T_{\text{in}},\qquad
  L_{i,j} = a'_i \cdot k'_j \ \ (j < i),
\]

and all per-chunk affine summaries `T_out = P_chunk T_in + Q_chunk` are computed in parallel. Only the sequential state carry and readout combination loop over chunks; there is no per-token Python loop. Cumulative log-decay differences keep pairwise decays numerically stable. On CPU/CUDA the implementation uses fixed internal chunks (cap 64) with fp64 decay factors centered at half the chunk log-decay and casts only factor products back to fp32; this removes a per-layer `.item()` host sync. MPS lacks float64 and keeps an fp32 adaptive-subchunk fallback (cap 256).

**Init correction.** A probe-driven diagnosis showed that delta keys being L2-normalized (norm 1) make the raw recall readout `sqrt(head_dim)` smaller than the additive path. `GTCausalLM.__init__` therefore scales only the recall columns of the delta `o_proj` weight by `sqrt(head_dim)` in place; the count-register column keeps the normal scale. A regression test locks this in.

### 3.4 Sliding-window branch and hybrids

A `SlidingWindowAttention` branch supplies exact causal local attention over the last `W` tokens with RoPE absolute positions. Its forward is computed in overlapping query blocks of size `W` with one look-back block, giving `O(T*W)` attention work and a fixed `(W-1)`-token decode cache. Arms can combine tree, memory, and sliding branches, or drop the tree (`tree_context=False`) for memory-only/hybrid ablations.

### 3.5 Weight-tied looping and per-LI heads

With `n_loops > 1`, the layer stack is applied repeatedly using the same weights. With `loop_li_heads=True`, a separate LM head is initialized per loop index; `train.py` optionally adds a per-LI auxiliary cross-entropy (`--loop_aux_weight`). Per-LI logits are available from `model.forward_loop_logits`, `model.forward_aux`, `decode_loop_logits`, and `GTCausalDecoder.step(..., return_all=True)`. Earlier loop indices are intended as draft predictors for self-speculative decoding.

### 3.6 Exact snapshot/rollback and streaming inference

`GTCausalDecoder` exposes a persistent session: `reset_session()`, `step(..., return_all=...)`, `snapshot()`, and `restore(snapshot)`. All state updates are functional (new tensors / copied Python containers), so snapshots are reference copies and restore requires zero model replay. This was verified bit-identical across:
- Fenwick tree stack, chunked/decayed memory, delta chunked state, sliding-window cache, expander state, and looped per-`(loop, layer)` states;
- greedy self-speculative verification with reject → restore → replay only accepted tokens.

Streaming chunk prefill carries state across arbitrary chunks for the tree-off GT arms, sliding-window attention, GLA, and transformer baselines; exact parallel-vs-streaming parity is tested beyond training context.

### 3.7 Training and precision implementation

`train.py` supports mixed precision with **fp32 master weights and fp32 AdamW states**: `--amp` enables `torch.autocast` for forward/backward/validation/sampling, while model parameters and optimizer remain fp32. `run_arm.py` defaults to fp32 + `--amp --amp_dtype bfloat16` on CUDA. Delta internal math explicitly disables autocast so its stable fp32/fp64 arithmetic is preserved. Losses over gradient accumulation are accumulated as detached tensors with a single host sync per optimizer step.

---

## 4. Preliminary Results

All results below are from the public repository and logged result files. They are small-scale and diagnostic; the 1B runs are future work.

### 4.1 Capability probes

- **Counting and the convex-merge limitation.** In the classifier counting probe, convex merging reaches 1.00 at the training length but collapses at longer lengths; additive merging reaches 1.00 across lengths when width and length curriculum are appropriate, at matched arithmetic cost.
- **Memory probes (4-seed suite, T4).** Memory arms solve MQAR-8 and counting N=256 where a same-size transformer does not (`results/flm_suite_final.json`).
- **Delta-rule gate (T4, d64/n2, state32, 800 steps, gradient clip 1.0).** On counting N=32/128/256, additive memory scores `1.000 / 0.254 / 0.252`, while delta memory scores **`1.000 / 0.885 / 0.772`**. On repeated-key overwrite MQAR, delta scores **`0.997 / 0.978`** (4 and 8 pairs) versus additive `0.912 / 0.625`. On easy unique-key MQAR, additive scores `.983/.817` while delta is `.386/.317` under the probe's gradient clipping; an earlier local unclipped run reached `.996/.940`, so easy-MQAR delta training is clipping/lr sensitive. The overwrite result is the robust delta-rule win.

### 4.2 Looping ablations and speculative acceptance

Using `scripts/probe_looping.py` (d64/n2, state16, 300 steps, 2 seeds; 1000-step seed-0 check):

| Config | Params | Final loss (300 steps) | Final loss (1000 steps) | Notes |
|---|---:|---:|---:|---|
| looped n2, per-LI heads, aux 0.1 | 556k | 3.577 | 2.342 | useful LI drafts |
| looped n2, per-LI heads, aux 0 | 556k | 3.635 | — | LI heads random (2.3% agreement) |
| looped n2, shared heads, aux 0.1 | 548k | 3.632 | — | LI2 = final head |
| unlooped n2 additive | 548k | 3.313 | 2.319 | |
| unlooped n4 additive | 1.09M | 3.398 | 2.243 | same effective depth as looped n2 |
| looped n2 delta | 560k | 3.516 | — | delta helps looped |
| unlooped n2 delta | 552k | 3.204 | — | delta helps unlooped |

Per-LI auxiliary loss is essential for useful draft heads. LI2 teacher-forced greedy acceptance reaches mean **2.05 accepted tokens per 4-token block** at 300 steps and **2.74/4** at 1000 steps (LI2 agreement 85.4%). Looping is not yet a cost-normalized win over unlooped depth in this probe, which is one reason Stage 1 includes a looped arm against unlooped controls.

### 4.3 Small LM A/B: delta memory and vectorization

At d128/n4/ctx256, batch 4, 300 steps on `data/smoke` (MPS, fp32, 2 seeds for the core pair; historical additive `memv3` arm later dropped from the launcher):

| Arm | Params | Best val loss | 20-batch position-bucket loss | Wall time (s) |
|---|---:|---:|---:|---:|
| additive small memory (control) | 9.13M | 7.477 | 7.514 | 71.4 |
| delta small memory (`memv3_delta`) | 9.20M | **7.375** | **7.500** | **75.9** |
| looped additive (seed 0) | 20.66M* | 7.492 | 7.508 | 172.9 |
| looped delta (seed 0) | 20.70M* | 7.372 | 7.439 | 123.8 |

\*Looped params include two per-LI heads at vocab 50304. Delta improves train/val loss by ~0.10 on both seeds, but the 20-batch loss-by-position difference is small (~0.014). Vectorization reduced the delta chunk scan by roughly 8–65× in MPS microbenchmarks and brought LM arm wall time from 302–305 s to ~76 s pre/post vectorization (losses essentially unchanged). A previous 200M-parameter tree/memory pilot (`memv3`, 1400 steps, ~46M tokens) still trailed a transformer control by ~0.59 nats (`results/memv3_mh.json`); that gap is the motivation for the staged recalibration below.

### 4.4 Static decode state and cost

For d512/n16/ctx2048, `cost_report.py` reports:

| Component | Params | Decode state per sequence (fp32) |
|---|---:|---:|
| `memv3_delta` | 192.6M | **~0.64 MB** total (0.26 MB memory + 0.39 MB tree stack) |
| `memv3_delta` + sliding window 256 | ~193M | + ~16.7 MB |
| GLA baseline (d512/n16) | — | ~2.1 MB |
| full transformer baseline (d512/n16, ctx 2048) | 92.9M | ~134 MB KV cache (grows linearly with context) |

For our memory/tree arms the decode state is constant or `O(log T)` in context length, not `O(T)`. In contrast, a 4B dense model is mostly limited by weight bytes and activations: inference on a 10 GB GPU would require int8/int4 weights (fp32 16 GB, bf16 8 GB, int8 4 GB, int4 2 GB).

### 4.5 Correctness and platform validation

- **Local test suite:** 357 tests pass (`PYTHONPATH=src python3 -m pytest -q`), covering causality, decode/streaming parity across all switches, chunk-size invariance through 1024, low-precision delta forward/decode, extreme-decay subchunking, rollback/snapshot edge cases, looping parity, and gradients.
- **Kaggle T4 v39:** 340 passed / 4 skipped; counting/MQAR/looping probes and vectorized delta validation complete. T4 realistic-config arm smokes: `memv3_delta` and `looped_memv3_delta` train; `mem_only_large_delta` OOMs at d512/ctx2048 with 8 heads × 64 state on T4 (T4 memory limit, not correctness).
- **Kaggle T4 v40:** 337 passed / 4 skipped; quick CUDA probes + CUDA AMP smoke for `memv3_delta` (val 10.750, ~2006 tok/s) and `looped_memv3_delta` (val 10.688, ~1801 tok/s) both rc=0 with `FAILED_STEPS=0`.

---

## 5. Stage-1 Plan on Lambda and the Two 1B Runs

### 5.1 Resource agreement

We commit to **two 1B-parameter training runs** as the final scale-up deliverable:

- **Model A — SODA candidate (~1B params):** the winning Stage-1 configuration, expected around `d_model=1024`, `n_layers=24`, leaf/gate hidden 2048, vocab 50304, plus the selected context pathway. With small delta memory (state 64, 1 head) this is ~0.99B parameters; optional larger memory/looping changes will be locked by Stage 1.
- **Model B — parameter-matched dense Transformer++ control (~1B):** a full-attention transformer tuned to match parameter count and compute budget (approximately `d_model≈1536`, `n_layers=24`, same tokenizer/vocab and training data). Stage 1 will also report GLA and sliding-transformer peers as efficiency references.

Both runs use the same pre-tokenized corpus, same context length (2048 for the primary comparison), same token budget target of **20B tokens each** (compute-optimal order, ~20 tokens/param), same seed policy, and the same evaluation harness. We will not run a 4B model in this phase.

### 5.2 Stage 1 objective and timing

Stage 1 is a **~190M-parameter decomposition and selection study on Lambda**. It answers:

> Which context pathway earns its parameters and compute at fixed scale, and is a SODA variant competitive with a matched dense Transformer++ and linear-attention peer on language-model loss, long-context generalization, recall/counting, and decode efficiency — before spending the two 1B runs?

The base scale is d512/n16/ctx2048 (~190M params for the tree/memory arms), matching the existing arms and prior pilots. Runs use 1B tokens per arm (except explicitly budget-limited ablations), 2 seeds for primary arms and 1 seed for exploratory component arms.

### 5.3 Stage-1 arms

All arms are in `scripts/run_arm.py` unless marked “add if selected.” Primary candidates are tested with 2 seeds; anchors and ablations as noted.

| Arm | Tree | Memory | Sliding | Role | Seeds |
|---|---|---|---|---|---|
| `memv3_delta` | on | small delta (state 64, 1 head) | off | primary SODA candidate (~192.6M) | 2 |
| `looped_memv3_delta` | on | small delta, 2 loops, per-LI heads, aux 0.1 | off | weight-tying / draft-head candidate | 2 |
| `tree_only` | on | none | off | tree contribution, no memory | 2 |
| `mem_only_large_delta` | off | large delta (state=d, 8 heads) | off | tree-off large-memory test | 1 |
| `tree_mem_large` | on | large decayed additive | off | large-memory reference (additive) | 1 |
| `sliding_mem_large` | off | large decayed additive | window 256 | sliding/memory hybrid without tree | 1 |
| `sliding_tree_mem_large` | on | large decayed additive | window 256 | full hybrid reference | 1 |
| `gla_512` | — | GLA state | — | linear-attention/SSM peer | 2 |
| `transformer_768` | — | — | off | parameter-matched dense control (~190M, full attention) | 2 |
| `sliding_transformer` | — | — | window 256 | sliding-window dense control | 1 |

If Stage-1 probes show large delta memory is competitive, we will add delta versions of the tree/sliding-large hybrids (`tree_mem_large_delta`, `sliding_tree_mem_large_delta`) before the final Stage-1 comparison. The dropped legacy `memv3` additive arm is retained only as archived historical evidence and is not re-run.

### 5.4 Stage-1 test battery

Every Stage-1 run is evaluated on:

1. **Language-model validation NLL** at 1B tokens, plus **loss-by-position buckets** (0–1, 1–4, 4–16, 16–64, 64–256, 256–512, 512–2048) using `eval_loss_by_position.py`.
2. **Long-document streaming NLL** with `eval_long_context.py` on the repository’s long-doc corpus (Project Gutenberg books 11k–849k tokens and code/markdown docs 25k–63k tokens), using chunked prefill and reporting NLL by position relative to document start, including context beyond `max_train_len` (4K/8K/32K if feasible).
3. **Capability probes:** counting N=32/128/256 (additive vs delta), MQAR easy/hard, repeated-key overwrite, and passkey/needle recall. Record probe clipping sensitivity rather than relying on a single training hyperparameter.
4. **Cost and efficiency:** training tok/s, step time, peak VRAM, parameter count, analytic/measured decode state bytes, and batch-1/batch-8 decode latency/token throughput at context 2K/8K/32K using the persistent decoder; for looped arms also report per-LI greedy acceptance (mean accepted tokens per draft block) and snapshot/restore latency.
5. **Stability and precision:** gradient norms, no non-finite losses, AMP fp32-master vs fp32 checks on a short run, extreme-decay / repeated-key saturation tests, and full checkpoint-resume validation.

### 5.5 Pre-registered decision rules

Stage 1 selects **Model A** for the first 1B run only if a SODA candidate satisfies all of:

- **Quality:** validation NLL within ~0.02 nats of the best matched dense Transformer++/GLA control on the 1B-token run, or a clearly better cost-normalized tradeoff (NLL per training FLOP and per decode byte) at matched tokens.
- **Long-context value:** better long-document streaming NLL and/or loss-by-position at longer buckets than the matched dense control, with no regression on short contexts.
- **Capabilities:** counting/MQAR/overwrite probes remain solved at least as well as the matched control where applicable.
- **Efficiency:** training throughput within an acceptable factor of the dense control (e.g. ≤1.3× wall time at matched tokens) and decode state/latency consistent with the constant-state design.
- **Stability:** no divergence/NaN, reproducible seeds, and checkpoint resume verified.

If no candidate passes, we **stop before the two 1B runs** and diagnose at 190M rather than spending the 1B budget. The second 1B slot is reserved for the matched dense Transformer++ control; if Stage 1 reveals two competitive SODA variants, the second slot may instead be used as a seed replication of the selected SODA model, with the transformer control evaluated by the matched baseline at the same scale.

### 5.6 Compute and budget estimate

Assumptions: Lambda on-demand prices as of December 2026; 30% effective MFU for this nonstandard architecture; 6·N·D FLOPs; 30% overhead/eval/contingency (use current prices before launch).

- **Stage 1 (~190M arms, 1B tokens, ~20 runs):** ≈ 2.3e19 FLOPs total ≈ 20–35 GPU-hours at 30% MFU on H100/GH200-class hardware, ~35–55 GPU-hours including eval/restarts. Estimated cost: **~$100–350** (GH200/H100; add ~$50 for long-doc evals/data prep).
- **Two 1B models, 20B tokens each:** `2 × 6 × 1e9 × 20e9 = 2.4e20` FLOPs. At 30% MFU this is roughly:
  - ~224 GPU-hours on H100/GH200-class ≈ **$600–$1,500** including ~30% overhead depending on GPU price ($2.59/GH200-hr to $4.89/H100-hr);
  - ~99 GPU-hours on B200-class (higher peak) ≈ **$800–$1,100** including overhead;
  - A100-80GB would require ~712 GPU-hours ≈ $2,270 before overhead — over budget, so **prefer H100/GH200/B200**.
- Total Stage 1 + two 1B runs + contingency fits **$2,000** on GH200/H100/B200; if using H100, keep a firm token cap (~15–20B each) and monitor actual MFU.

Memory: a 1B model under fp32-master AMP needs ~16 GB static (weights + grads + AdamW moments) plus activations; this fits a single 80–96 GB GPU comfortably (no FSDP required). The 20B-token corpus is ~40 GB as uint16 tokens and must be prepared/stored before the 1B runs; Stage 1 can use a 1B-token shard.

### 5.7 Deliverables and reporting

For every Stage-1 and 1B run we will archive:

- `train_log.jsonl`, `summary.json`, config, seed, git commit SHA, and checkpoint resume test;
- validation curves and loss-by-position buckets;
- long-doc streaming NLL by bucket;
- capability probe JSONs;
- throughput/VRAM/decode-state/latency table;
- a short decision memo selecting Model A and documenting any negative result.

All code, configs, logs, and checkpoints will be published in the public repository.

---

## 6. Limitations and Open Questions

- **No 1B results yet.** The previous 200M tree/memory pilot trailed a transformer control; the redesign is motivated by that gap but not yet proven at scale.
- **Looping is not yet a win.** In the small probe, 300-step looped models underperform unlooped models; convergence narrows at 1000 steps, but no cost-normalized advantage is established. Per-LI draft acceptance is promising, but actual speculative tokens/s requires an early-exit decoder path not yet implemented.
- **Delta easy-MQAR sensitivity.** Repeated-key overwrite is strong and robust; easy unique-key MQAR is sensitive to gradient clipping/lr. Stage 1 will report both.
- **Delta speed is implementation-sensitive.** Vectorization removed the major Python-loop bottleneck; measured end-to-end training speed still depends on GPU and chunk size, and the 1B budget assumes ~30% MFU. Short pilots on the chosen Lambda GPU are mandatory before committing full runs.
- **Constant state helps long-context memory, not weight-read cost.** In a 4B model on a 10 GB inference GPU, weight bytes dominate per-token decode; our architecture's advantage is avoiding KV growth, not avoiding weight bandwidth. This is why the 1B phase is the target here.
- **Data scale.** The 20B-token shard preparation/storage must be scheduled before the 1B runs; training data order and reproducibility need to be recorded.

---

## 7. Conclusion

SODA combines an additive tree-mixer, fixed-size associative memory with exact counting, an optional sliding-window branch, a vectorized RWKV-7 delta memory, and weight-tied looping with exact speculative rollback. The architecture is designed for long-context inference with constant-size state, and all components are implemented with correctness/parity tests and preliminary capability diagnostics. The remaining decisive question is scale: we have pre-registered a 190M-parameter Stage-1 decomposition on Lambda, with explicit arms, metrics, go/no-go gates, and a budgeted commitment to **two 1B-parameter training runs** — the Stage-1-selected SODA model and a parameter-matched dense Transformer++ control — to test whether the architecture's long-context and efficiency advantages survive at billion-parameter scale.

---

## References and Artifacts

- GTFormer (arXiv:2610.37524) and LimeTree (arXiv:2611.30934); clean-room implementation and analysis in `gtformer_causal_implementation_spec.md`, `docs/fenwick_language_model.md`.
- Repository: <https://github.com/rbf22/soda>
- Stage-0/Stage-1 design: `docs/long_context_redesign.md`.
- Preliminary results: `results/flm_suite_final.json`, `results/probe_delta_rule.json`, `results/probe_delta_rule_mqar.json`, `results/probe_looping.json`, `results/looping_ablations/`, `results/lm_ab/`, `results/kaggle_amp_smoke/`, `results/memv3_mh.json`.
- Tests: `tests/` (357 local tests; Kaggle T4 v39/v40 validation logs in `results/kaggle_validation_v*_status.txt`).
