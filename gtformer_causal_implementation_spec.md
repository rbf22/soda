# GTFormer → Causal LM: Implementation & Evaluation Spec (Rev 3)

Prepared 2026-11-28. Rev 2 incorporated the full paper (arXiv:2610.37524v1) in place of the earlier `[ASSUMED]` architecture details. **Rev 3 adds a fast track (§2.5) and Fenwick-block background (§4.1a), and makes the synthetic stress tests non-blocking.**

**Priority: reach a working, trained causal LM as soon as possible.** Everything on the critical path (§2.5) comes first; reproduction and stress tests run in parallel and change how results are interpreted, not when the LM gets trained.

**Goal:** decide, with evidence, whether GTFormer-style tree message passing is a viable attention replacement for a real autoregressive LLM.

**Headline finding that shapes this plan:** the paper's model is a *non-causal sequence classifier* (one 64-class readout per sequence), evaluated on synthetic tasks where signal tokens are easy to separate from filler. Nothing in it shows per-token prediction, language modeling, or causal operation. So this plan first stress-tests the synthetic claims cheaply (Phase 0), then builds a causal per-token variant (Phase 1), then trains and evaluates it as an LM.

---

## 0. Working rules for the agent

1. **Never fabricate results.** If compute is unavailable, implement, unit-test, and dry-run, then say what was not run. Every number in a report must come from a logged run.
2. **Record everything:** git hash, config, seed, hardware, wall-clock, library versions, per run.
3. **Licensing.** Upstream code (`github.com/emfink/GTFormer`) is AGPL-3.0 with a `COMMERCIAL.md` (not read). Do **not** copy upstream code into our implementation. Vendor it unmodified under `third_party/gtformer_upstream/` for reproduction only. Implement the causal model from this doc (clean-room). Ask the user before reusing any upstream code.
4. **Stop at the blocking decision gates (§9: G0, G1, G2).** If one fails, write up the failure and stop. G−1 (synthetic stress) is informational and never blocks the LM track.
5. **Ask the user** (once, up front) the questions in §11.
6. **The paper and code are partly AI-generated** (the paper's declaration says Gemini generated the code and helped draft the manuscript) and the paper has internal inconsistencies (§1.3). Treat every stated number as a claim to verify, not a fact.

---

## 1. What is known

### 1.1 Paper-verified architecture (arXiv:2610.37524v1, E. Fink, 27 Oct 2026)

Single model = one pass over a balanced binary tree, one readout per sequence. d_model = 128, vocab 320, weights **shared across tree levels**.

| Stage | What the paper specifies |
|---|---|
| **1. Leaf shift (Eq. 3)** | Leaf-level only. `u_i = W2·GELU(W1·LN[e(x_i) ‖ e(x_{i+1})])`, i.e. each leaf sees its **right** neighbor (zero-padded at the end). Not applied at higher levels. |
| **2a. Expander (Eq. 4)** | At each level d with >2 nodes, one random permutation `π_d` gives each node one shortcut. Gated residual: `h̃_j = h_j + σ(W_exp[h_j ‖ h_π(j)] + b_exp) ⊙ V_exp h_π(j)`, with `b_exp = −4` (gate starts ≈0.018). |
| **2b. Contraction (Eqs. 5–6 *and* 7–8, inconsistent)** | Channel-wise convex interpolation of the two children, **no MLP afterward**. Form A: `α = σ(W_g[h̃_2k ‖ h̃_2k+1] + b_g)`, parent = `α⊙left + (1−α)⊙right`. Form B ("salience"): `g = σ((s_R(right) − s_L(left))/√d + tanh(W_cross[...]) + b_override)`, parent = `g⊙right + (1−g)⊙left`, `b_override` init +0.2 (recency prior). The paper presents both without saying which the code uses. |
| **3. Top-down + readout (Eqs. 12–13)** | `z_i = u_i ⊙ W_td h_root`; gated MLP update `û_i`; then **softmax over all N positions** (`h_td = Σ_i softmax_i(W_q û_i) ⊙ û_i`, streamed in 16,384-token chunks); `h_final = W_merge[h_root ‖ h_td]` → MLP → 64 logits. |
| **Loss (Eq. 14)** | `L_joint + λ1·L_slots + λ2·(L_vars + L_ptrs)`: includes **direct supervision of internal variables and pointers**, plus 3 auxiliary slot heads (removed at eval). |
| **Proposition 1** | Root lies in the per-channel convex hull of leaf values. Holds only with the expander gate closed. |
| **Training** | 2,200 steps, online-generated data, N_train cycled through {16…512} (the Results section says {32…512}), AdamW wd 1e-4, cosine to 5% of lr. |

### 1.2 Paper-verified benchmark and results
- 8 synthetic tasks, 64-class label `y = 16·s0 + 4·s1 + s2`. Filler tokens = IDs 0–199 (uniform random); signal tokens = IDs ≥ 200. A small, fixed number of signal tokens is injected per segment, so **signal count does not grow with N**.
- Several tasks are non-causal by design (pointer_hop and multi_needle_rag place references before/after definitions; the paper says causal models "fail" on pointer_hop).
- Baselines: **2-layer encoder Transformers** (sinusoidal+mean-pool; RoPE+attention-pool), evaluated only to N=4,096 and recorded as OOM beyond, from naive-attention memory arithmetic. FlashAttention/SDPA was not run (the paper argues it would not fix accuracy collapse; untested). No sliding-window, ALiBi/NoPE, Mamba, or linear-attention baselines.
- Results (cross-task mean accuracy, Table 4), at N=4,194,304: **NoExpander 98.1%**, Bottom-Up+Shortcuts 87.5%, **full Bidirectional (shift+expander+top-down) 71.1%**, Pure Binary Tree 67.3%, Unbounded (no convex gate) 4.2%. Transformers drop to ~5–16% by N=4,096.
- The **full proposed model underperforms its ablations**; per the paper it nearly fails pointer_hop (6.3%) and multi_needle_rag (10.1%). The 98.1% headline is the variant *without* the expander.
- Reported cost (NoExpander): 796.62 ms/sequence and 22.1 GB at N=4M; latency roughly linear in N.

### 1.3 Inconsistencies found in the paper (verify; do not rely on)
1. Two different contraction gates (Eqs. 5–6 vs 7–8), with Eqs. 9–10 repeating 5–6.
2. Intro says 98.1% ± 0.2%; Results say 98.1 ± 3%; per-task tables show stds up to ±40%.
3. Table 2 lists top-down ✓ for NoExpander; the Discussion says it is "strictly bottom-up".
4. Section 3 says GPU memory was "explicitly capped at 4 GB", but results report 22.1 GB.
5. Text says NoExpander runs 0.88 ms/seq at N=4,096 (RoPE 5.58 ms); the latency table lists 1.12 ms (RoPE 2.59 ms). The latency table is captioned "training times".
6. Memory table is non-monotonic around N=65,536/131,072 (1.4 GB → 725 MB → 1.4 GB); the text says 1.43 GB at 131,072.
7. Accuracy values at large N are multiples of 1.25%, which suggests only ~80 evaluation examples per point (inferred).
8. Wrong arXiv ID `2610.37624` appears in some auto-generated digests; the correct ID is `2610.37524`.

### 1.4 Unverified
- The Python script (`GTFormer_full_test_suite.py`) has not been read. The README says `test_suite.py` but the file has a different name.

### 1.5 Concerns that drive this plan
| # | Concern | Evidence |
|---|---|---|
| C1 | **Non-causal by design** | Right-neighbor shift; softmax over all positions; root broadcast; single sequence-level output. |
| C2 | **No per-token outputs** | The model emits one label per sequence. LM needs one prediction per position. |
| C3 | **Merge is selection, not computation** | Convex interpolation with no MLP can only blend existing channel values (hull property). It can route a salient token but cannot count, sum, or compose. |
| C4 | **Benchmark may be too easy** | Signal and filler are separable token types; constant signal count; direct supervision of internal variables; tiny eval sets at huge N. |
| C5 | **Weak/unfair baselines** | 2-layer encoders, absolute/rotary positions, naive attention, no modern efficient or length-robust baseline. |
| C6 | **Expander is content-agnostic and, in their own results, harmful** | Adding it lowers accuracy (87.5%/71.1% vs 98.1%); may also force O(T) decode memory in a causal version. |
| C7 | **Complexity** | The paper's O(N) claim is consistent with 2N−1 nodes. Wall-clock still needs measurement (dense tensor ops; sequential depth log N). |

---

## 2. Scope

**In scope:** (a) stress-test the paper's synthetic claims; (b) causal per-token variant with unit tests; (c) ≈125M LM pretraining vs matched baselines; (d) recall, long-context, efficiency evals; (e) ablations; (f) report.

**Out of scope for now:** >1B scale, instruction tuning, multimodal, custom CUDA kernels (note where needed; use PyTorch + `torch.compile` first).

---

## 2.5 Fast track: critical path to a working LM

**Principle:** get a causal GTFormer LM training end-to-end first. Run everything else in parallel.

| Milestone | Deliverable | Exit criterion | Rough compute |
|---|---|---|---|
| **M1** | `gt_causal_lm` model with parallel and decode paths, plus `tests/` (§4) | `test_causality`, `test_decode_equivalence`, `test_fenwick_decomposition` pass | CPU is enough |
| **M2** | Smoke LM: ~3–5M params on TinyStories (or a ~50M-token FineWeb-Edu slice), with B1 (Transformer++), B2 (sliding window), B3 (Mamba-2) pre-wired | Loss decreases smoothly, no NaNs, samples look like text, val loss reported next to B1–B3 | minutes to a few hours |
| **M3** | Tier A (~20M params, ~0.4B tokens, ctx 1024): GTFormer configs + B1–B4, 3 seeds | Val perplexity table; **early read on G1** | ≲1 GPU-hour per dense run |
| **M4** | Tier B (~125M, ~2.5B tokens, ctx 2048): best 1–2 GTFormer configs + B1, B3/B4 | **G1 decision**, then recall, long-context, and efficiency evals | ~5–10 GPU-hours per dense run (A100/H100-class); tree model may be 2–5× slower until optimized |
| **M5** | `REPORT.md` | All blocking gates have verdicts | — |

*Back-of-envelope only: training FLOPs ≈ 6 × params × tokens ≈ 5e16 (Tier A) and 2e18 (Tier B), assuming 20–35% MFU on one A100/H100-class GPU. Replace with measured numbers after M2.*

**Parallel workstreams (none block W1):**
- **W1 (critical path):** model + tests → M2 → M3 → M4.
- **W2:** data pipeline (tokenize once into memory-mapped shards, identical data order for all models), baselines via `mamba-ssm` and `flash-linear-attention`, train/eval scripts, logging.
- **W3:** Phase 0 reproduction and synthetic stress tests (informational, §3).
- **W4:** efficiency/profiling harness, started once M1 passes.

**Speed rules:**
1. From M2 on, train **two configs side by side**: `paper` (`merge_mlp=False`, convex-only merge) and `lm` (`merge_mlp=True` plus token-wise SwiGLU between layers). Carry forward whichever has lower validation loss. Keep `use_expander=False` as the default.
2. Use a fixed power-of-two training length (1024 or 2048) for M2–M3, so no padding logic is needed on the critical path.
3. `torch.compile` and bf16 only. No custom kernels until M3 shows the model is worth optimizing.
4. Only the 3-value learning-rate sweep, and only at Tier A. Reuse the winning lr at Tier B.
5. **Debug small before spending more:** overfit a single batch; log per-level activation norms and gradient norms; confirm loss decreases at ~3M params before launching Tier A. If M2 diverges, fix that before anything else.
6. Pre-register the comparison: same tokenizer, data order, token budget, and parameter count (±3%) for every model.

---

## 3. Phase 0 (parallel, non-blocking): Reproduce, audit, and stress-test the synthetic claims

### 3.1 Reproduce
1. Clone upstream to `third_party/gtformer_upstream/` (unmodified).
2. Run the README quick command:
   ```bash
   python GTFormer_full_test_suite.py --target_hours 2.0 --steps 1000 \
       --base_seeds 1 --max_eval_len 131072 --out_dir ./results/upstream_quick
   ```
   Save `results_summary.csv`. Compare to paper Tables 4–6 and record deviations.

### 3.2 Audit (read the script; fill `docs/fenwick_language_model.md`)
- [ ] Which contraction gate (Form A or B) is used? Is the expander gate still ≈closed after training?
- [ ] Does the NoExpander model use top-down? (Table 2 vs Discussion.)
- [ ] How is `π_d` generated for N never seen in training? Seeded? Same permutation across sequences?
- [ ] Where do auxiliary variable/pointer labels come from, and are they used for every task?
- [ ] Number of test examples per (task, N, seed). Are latency/memory numbers per sequence or per batch?
- [ ] Is the 4 GB cap actually applied?
- [ ] How are non-power-of-two lengths padded?
- [ ] Are Transformer baselines trained to convergence (2,200 steps ≈ 20 s)?

### 3.3 Stress tests (extend the vendored suite in a separate wrapper; same models, harder data)
| ID | Change | What it tests |
|---|---|---|
| S1 | Make signal-like tokens also appear as **distractors at constant density** (so distractor count grows with N); distinguishing signal from distractor requires pair structure/context, not token type | Whether "salience" is just a token-type detector |
| S2 | Scale the number of true signals with N (fixed density) | Constant-signal shortcut |
| S3 | Remove `L_vars`/`L_ptrs`/`L_slots` (joint label only) | Dependence on internal supervision |
| S4 | Add baselines on the same tasks: Transformer with SDPA/FlashAttention + **ALiBi or NoPE**, sliding-window + global token, Mamba-2 or Gated DeltaNet with a pooling readout; train all for matched wall-clock/steps and with convergence checks | C5 |
| S5 | **Aggregation probes** that need computation, not selection: count of a token mod 4, majority token, sum of values mod 4 | C3 (predict: convex-only merge fails) |
| S6 | ≥1,000 eval examples per (task, N, seed) for N ≤ 2^16, ≥200 above; ≥5 seeds; report 95% CIs | C4 |
| S7 | Evaluate the **causal-masked** version of each task (references only after definitions) | Whether performance needs look-ahead |

**Gate G−1 (informational, non-blocking):** record whether the best GTFormer variant keeps a clear, CI-separated advantage over the strongest S4 baseline on S1–S3 at N ≥ 64k, and whether it passes any of S5. The result **does not delay the LM track**. It determines how the final report frames the synthetic claims (e.g., "advantage vanishes under S1" means the paper's extrapolation result should not be used as evidence for LM suitability) and whether a hybrid design (§4.3) is recommended.

---

## 4. Phase 1: Causal per-token GTFormer

### 4.1 Design principle
Leaves are positions `0..T-1` (right-pad T to a power of two; right padding is causal-safe because padded leaves only affect nodes feeding later positions). Node `(ℓ, j)` spans leaves `[j·2^ℓ, (j+1)·2^ℓ)`.

**Causality rule:** a node summary `S(ℓ,j)` is only consumed by leaves *after* its span, so it may depend only on leaves within its span or earlier. This forbids right-neighbor shifts, forward expander edges, root broadcast, and global softmax pooling.

For leaf `t`, the allowed context is the prefix `[0, t)`, decomposed into aligned blocks by the set bits of `t` (Fenwick / binary-counter decomposition, independent of T). This **prefix broadcast** replaces the paper's root broadcast and gives per-token outputs.

### 4.1a Fenwick-style blocks (background)
- **Origin.** Peter Fenwick (University of Auckland) introduced the binary indexed tree in 1994 ("A New Data Structure for Cumulative Frequency Tables", *Software: Practice and Experience*), to keep running frequency totals cheap for arithmetic coding. It answers prefix-sum queries and applies updates in O(log n) by using the binary digits of the index. *(Citation details are from memory; verify before citing.)*
- **The decomposition.** Split the positions before `t` by the set bits of `t`, highest first. Each set bit `k` gives one block of size `2^k`, starting at a multiple of `2^k`. Example: `t = 13 = 1101₂` gives `[0,8)`, `[8,12)`, `[12,13)`. There are at most `bit_length(t)` blocks, and they exactly tile `[0, t)`.
- **Link to the tree.** These blocks are the left siblings you pass walking from the root to leaf `t` whenever the path turns right. Their bottom-up summaries `S` already exist, so the prefix context is a left fold of `merge` over them, oldest (largest) first. This is exactly what `top_down_prefix` computes in parallel.
- **Link to decoding.** Appending a token is like incrementing a binary counter: two equal-size blocks merge into one block of double size (a "carry"). Only O(log T) summaries are kept per layer.
- **What differs from Fenwick's original.** The original combines blocks by addition, which is associative. Our `merge` is a learned gate and is **not** associative, so the bracketing matters. The parallel path and the decode path must produce the identical left fold over identical aligned blocks, which `test_decode_equivalence` checks.

```python
def fenwick_blocks(t: int):
    """Blocks tiling [0, t), oldest/largest first, as (level k, index j) with span [j*2^k, (j+1)*2^k)."""
    blocks, start = [], 0
    for k in reversed(range(t.bit_length())):
        if (t >> k) & 1:
            blocks.append((k, start >> k))   # start is always a multiple of 2^k here
            start += 1 << k
    return blocks
# fenwick_blocks(13) == [(3, 0), (2, 2), (0, 12)]
```

### 4.2 Paper-faithful causal variant (`gt_causal_paper`)
```python
# x: [B, T, D] token embeddings, T = 2**L
leaf  = MLP_shift( LN(cat[e(x_{t-1}), e(x_t)]) )          # LEFT neighbor (paper uses right); zero at t=0

def merge(l, a, b):      # a = left child (older), b = right child (newer); shared across levels
    # Form A: alpha = sigmoid(Wg[a||b] + bg);  parent = alpha*a + (1-alpha)*b
    # Form B: g = sigmoid((sR(b)-sL(a))/sqrt(D) + tanh(Wc[a||b]) + b_override[+0.2]);  parent = g*b + (1-g)*a
    ...

def expander(h, l):      # causal version of Eq. 4; bp(j) < j, same level
    src = h[bp(l, j)]
    return h + sigmoid(Wexp @ cat[h, src] + b_exp) * (Vexp @ src)      # b_exp = -4 init

def bottom_up(u):        # S[l]: [B, T>>l, D]
    S = [u]
    for l in range(1, L+1):
        h = expander(S[l-1], l-1) if use_expander else S[l-1]
        S.append(merge(l, h[:, 0::2], h[:, 1::2]))
    return S

def top_down_prefix(S):  # P: causal context of everything strictly BEFORE each leaf
    P = zeros(B, 1, D)   # root: empty prefix
    for l in range(L, 0, -1):
        right = merge(l, P, S[l-1][:, 0::2])       # older prefix, newer left-sibling block
        P = interleave(P, right)                    # [left_child, right_child]
    return P                                        # [B, T, D]

# per-token output (causal analog of Eq. 12; NO global softmax pooling):
z   = u * (Wtd @ P);  gamma = sigmoid(MLPgate(cat[u, Wtd@P, z]))
out = u + gamma * MLPupd(cat[u, Wtd@P, z])
```
- **Causal back-pointer** (replaces the non-causal permutation), length-agnostic and deterministic:
  ```python
  def bp(level, idx, seed):           # returns index in [0, idx-1]; none if idx == 0
      u = hash64(level, idx, seed) / 2**64
      return idx - floor(exp(u * log(idx)))      # log-uniform offset in [1, idx]
  ```
  Alternative `expander_mode="pow2_skip"`: `idx − 2**k` with `k` hash-selected. Cache index tensors per level.
- **Shift edge:** leaf-level only, left neighbor only. (A bottom-up left-boundary shift at higher levels, `S[l-1][2j-1]`, is also causal-safe; ablate it.)
- **Level sharing** is on by default (it is the mechanism the paper credits for extrapolation); optional level embedding as an ablation.

### 4.3 LM-ready extension (`gt_causal_lm`) (our design, not from the paper)
Because the convex merge cannot compute (C3), stack **L layers**, each = tree-mixer (above) + token-wise SwiGLU MLP, pre-norm residual. Ablate adding an MLP after each merge (`merge_mlp=True`) and a non-convex `concat_mlp` merge (the paper's "Unbounded" variant, which failed catastrophically at depth without the convex constraint, so test for stability at 20+ levels).

### 4.4 Incremental decoding (must match the parallel path)
Per layer, keep a binary-counter stack of `(level, S)`:
```
step(x_t):
  P = 0
  for (lvl, S) in stack:                  # oldest/largest block first
      P = merge(lvl + 1, P, S)
  out = leaf_output(x_t, x_{t-1}, P)
  push (0, leaf_t)
  while len(stack) >= 2 and stack[-1].lvl == stack[-2].lvl:
      right, left = pop(), pop()
      push((left.lvl + 1, merge(left.lvl + 1, expander(left.S), expander(right.S))))
```
- The expander needs arbitrary earlier nodes at each level. With `use_expander=True`, keep all nodes → **O(T) decode state** (≈2T·D per layer, comparable to a KV cache). With `use_expander=False`, only the stack plus O(1) neighbors → **O(log T) state per layer**. Report both.

### 4.5 Config
```python
@dataclass
class GTCausalConfig:
    vocab_size: int = 50304
    d_model: int = 768
    n_layers: int = 12
    gate_form: str = "A"                 # "A" | "B" | "concat_mlp"
    merge_mlp: bool = False
    share_across_levels: bool = True
    use_shift: bool = True               # leaf-level, left neighbor
    use_expander: bool = False           # off by default: paper's best variant had none
    expander_mode: str = "hash_back"     # "hash_back" | "pow2_skip"
    b_exp_init: float = -4.0
    b_override_init: float = 0.2
    level_embedding: bool = False
    max_train_len: int = 2048
    seed: int = 0
```

### 4.6 Required unit tests (`tests/`)
| Test | Pass criterion |
|---|---|
| `test_causality` | fp32, eval mode. For T ∈ {1, 2, 7, 64, 1000, 2048}, random tokens; perturb token `k`; logits at `<k` identical (≤1e-6); logits at `≥k` change. 50 random `k` each. |
| `test_decode_equivalence` | Parallel logits vs step-by-step decode agree (max abs diff ≤1e-4) for T up to 512, with and without expander. |
| `test_fenwick_decomposition` | For every `t` in `0..4096`, `fenwick_blocks(t)` tiles `[0, t)` exactly with no gaps or overlaps, blocks are ordered oldest-first, and the blocks the parallel `top_down_prefix` folds for leaf `t` equal `fenwick_blocks(t)`. |
| `test_padding_invariance` | Prefix logits unchanged under different right-padding. |
| `test_length_agnostic` | Runs at 4×/16× train length with no index errors; back-pointers for a shared prefix are identical regardless of T. |
| `test_convex_hull` | With expander off and `merge_mlp=False`, each tree-summary channel lies within the min/max of its leaf channels (paper's Prop. 1). |
| `test_gate_range` | Gate values in (0,1); `b_exp` init gives ≈0.018. |
| `test_grad_flow` | All parameters get nonzero gradients on a toy batch. |

**Do not start Phase 3 until `test_causality` and `test_decode_equivalence` pass.**

---

## 5. Phase 2: Baselines (all causal, same tokenizer/data/budget)

| ID | Model | Notes |
|---|---|---|
| B1 | Transformer++ | RoPE, RMSNorm, SwiGLU, FlashAttention |
| B2 | Sliding-window attention | window 512; also window 128 as a "local-only" control |
| B3 | Mamba-2 | `mamba-ssm` |
| B4 | Gated DeltaNet or GLA | `flash-linear-attention` |
| B5 (optional) | Log-linear attention | closest conceptual cousin (Fenwick-tree prefix states); verify availability |

Match parameters within ±3% and report FLOPs/token. Verify package versions and CUDA compatibility before use.

---

## 6. Phase 3: Pretraining

**Tokenizer:** one shared BPE (GPT-2, 50,257 padded to 50,304). **Data:** FineWeb-Edu (or SlimPajama) sample; 50M-token validation holdout; PG19 for long-document eval.

| Tier | Params | Tokens | Train ctx | Purpose |
|---|---|---|---|---|
| A | ~20M | ~0.4B | 1024 | Debug, hyperparameter sanity, 3 seeds |
| B | ~125M | ~2.5B (≈20 tok/param) | 2048 | Main comparison, ≥2 seeds for GTFormer and best baseline |
| C (optional, gated) | ~350M | ~7B | 2048 | Only if Gate 1 passes |

**Defaults (tune lightly and equally for all models):** AdamW β=(0.9, 0.95), lr 6e-4 (Tier B), wd 0.1, 1% warmup then cosine to 10%, ~0.5M tokens/batch, clip 1.0, bf16. Tune lr in {3e-4, 6e-4, 1.2e-3} for **every** model. Log train/val loss, tokens/s, MFU, grad-norm, NaN/inf events; checkpoint every ~500M tokens. Watch for activation drift in deep trees (the paper's key failure mode for non-convex merges).

---

## 7. Phase 4–5: Evaluation and ablations

### 7.1 Quality
Validation perplexity at training length. `lm-eval-harness` zero-shot: HellaSwag, ARC-e/c, PIQA, WinoGrande, LAMBADA (skip MMLU at this scale).

### 7.2 Recall / in-context ability (expected weak point)
- **MQAR** (Zoology-style): sweep length {64…2048} and number of KV pairs.
- **Passkey / needle-in-a-haystack** scored by answer log-likelihood (125M models generate poorly). Vary depth and length. Include a variant where needle and distractors use the **same token types** (mirrors S1).
- **Induction probe:** copy-after-repeat on random-token sequences.
- **Aggregation probes** from S5 in causal form (count / majority / sum).

### 7.3 Long context and extrapolation
- Mean loss **by position bucket** on PG19 / concatenated long docs at 2k…64k (extend if memory allows).
- Compare to the local-only control (B2, window 128). **If GTFormer's long-position loss equals the local-only control, it isn't using long-range context.**
- Re-run recall tasks at 4×–16× the training length.

### 7.4 Efficiency
- Forward+backward tokens/s/GPU and MFU for T ∈ {1k…128k} until OOM; compare with FlashAttention (B1).
- Prefill and per-token decode latency; peak memory; decode state size vs T (with and without expander) vs KV cache.
- Fit the time-vs-T exponent; find the crossover T vs FlashAttention; profile (`torch.profiler`) to see whether the log T sequential levels or gather ops dominate. Do **not** compare against naive-attention OOM numbers.

### 7.5 Ablations (Tier A at 3 seeds; Tier B for the top 3)
1. Gate form A vs B vs `concat_mlp`.
2. `merge_mlp` on/off.
3. Shift on/off (leaf-level; plus higher-level left-boundary shift).
4. Expander off / `hash_back` / `pow2_skip`; gate-bias init.
5. Prefix broadcast on/off (children-only tree reduces to local context).
6. Level sharing on/off; level embedding on/off.
7. Depth vs width at fixed params; back-pointer seed variance.

---

## 8. Repo layout
```
gtformer-causal/
  third_party/gtformer_upstream/   # vendored, unmodified, AGPL; reproduction only
  src/gtcausal/{model.py, tree.py, backpointer.py, decode.py, config.py}
  src/baselines/{...}
  src/synthetic_stress/            # S1–S7 wrappers
  tests/
  configs/{tierA,tierB}/*.yaml
  scripts/{train.py, eval_lm.py, eval_recall.py, eval_longctx.py, bench_efficiency.py}
  docs/fenwick_language_model.md
  results/                          # JSON/CSV per run; never hand-edited
  REPORT.md
```

---

## 9. Decision gates (proposed; adjust with the user)

| Gate | Condition to continue |
|---|---|
| **G−1 synthetic stress** (informational, non-blocking) | See §3.3. Results shape the report's framing and the hybrid recommendation; they never delay Tier A or Tier B. |
| **G0 causality** (blocking, before M2) | `test_causality`, `test_decode_equivalence`, and `test_fenwick_decomposition` pass. |
| **G1 quality** (blocking before Tier C) | Read early at Tier A (M3) as a signal; decided at Tier B (M4): val perplexity within **+5% relative** of the best sub-quadratic baseline (B3/B4), ≥2 seeds. |
| **G2 recall** | MQAR and passkey not dominated by B3/B4 at matched size. If recall fails entirely, report it and consider a hybrid (a few attention layers + tree layers) as follow-up. |
| **G3 efficiency** | Throughput or memory advantage over B1 (FlashAttention) at some T ≤ 128k, **or** a clear decode-memory advantage with `use_expander=False`. |

Stop and report at the first failed gate.

---

## 10. Deliverables
- [ ] `docs/fenwick_language_model.md` (filled) and a table reproducing the paper's Table 4 with deviations
- [ ] S1–S7 stress-test results with CIs
- [ ] Causal model + passing tests
- [ ] Baseline configs + training logs
- [ ] `results/` with raw JSON/CSV for every table
- [ ] `REPORT.md`: per-gate verdicts; tables (synthetic, quality, recall, long-context, efficiency, ablations); plots (loss-vs-position, throughput-vs-T, MQAR heatmap); limitations; list of what was **not** run
- [ ] Short list of open questions for the user

## 11. Open questions for the user (ask before starting)
1. GPU type/count and total GPU-hour budget? (Decides whether Tier B is feasible.)
2. Does upstream's AGPL-3.0 license constrain the intended use? (Clean-room assumed.)
3. Is an encoder/classification use case also of interest, or strictly autoregressive LLMs?
4. Data source preference and any download restrictions?
5. The LM track now proceeds regardless of the synthetic stress-test outcome (G−1 is non-blocking). Is that acceptable, or should a clearly negative stress-test result pause Tier B spending?
