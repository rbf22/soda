# SODA: A Constant-State Tree-Mixer with Delta-Rule Associative Memory for Efficient Long-Context Language Modeling

**Robert Fenwick**  
*Independent researcher*  
Code and run logs: <https://github.com/rbf22/soda>

*GenRxiv preprint draft — 28 December 2026*  
*Status: opening technical report of the SODA project — a tutorial-style introduction to the ideas, the checks completed before scale-up, and a pre-registered Stage-1 protocol. The two 1B-parameter runs are the first large-scale runs planned for this project and have not yet been launched.*

---

## Abstract

A language model that reads a long document faces two cost walls. Training self-attention scales quadratically with context length, and inference must keep a key-value (KV) cache that grows linearly with every token already seen. Both costs push larger context toward more hardware and slower token generation.

This paper starts from a simple question: **can a language model mix context with a tree and a fixed-size associative memory, instead of comparing every token with every other token?** We introduce **SODA**, a causal architecture built from a small set of ideas. First, a Fenwick-tree token mixer replaces dense attention with `O(log T)` levels of pairwise merging and prefix broadcast. A naive convex merge can route and select but cannot count; an additive gated merge restores exact summation at the same arithmetic cost. Second, a matrix-valued associative memory gives the tree content-addressable recall, with an exact additive count register that is never decayed. Third, a gated delta-rule update to the memory turns additive accumulation into overwrite semantics, which replaces old values instead of accumulating interference; a vectorized chunkwise triangular solve makes it practical on modern GPUs, and an initialization correction aligns its readout scale with the additive path. Fourth, a sliding-window attention branch supplies exact local context, and weight-tied looping with per-loop-index (per-LI) heads adds cheap draft predictions for self-speculative decoding. A persistent decoder session snapshots and restores state by reference, giving exact rollback with zero model replay.

These choices are motivated by inference as well as training. In the tree/memory arms, the decode state is constant or slowly growing in context length — for a d512/n16 model at context 2048 the entire state is about 0.64 MB fp32, compared with about 134 MB for a full-attention KV cache at the same context. That makes long-context generation memory-predictable, though at very large parameter counts per-token weight reading still dominates latency.

This is a tutorial-and-article report: the introduction develops the ideas and the reasoning that led to them, the method section explains each building block from first principles, and the results section reports initial prototype checks — capability probes, small language-model ablations, correctness tests, and T4 CUDA validations — without overstating what is already established. We finish with a pre-registered **Stage-1 evaluation protocol on Lambda** at roughly 190M parameters to choose the context pathway, followed by **two 1B-parameter training runs**: the Stage-1-selected SODA model and a parameter-matched dense Transformer++ control, each trained on a 20B-token budget.

---

## 1. Introduction: why this architecture, and how we got here

### 1.1 The context problem in plain terms

A language model predicts the next token from the tokens before it. The standard mechanism for using that context is **self-attention**: each token creates a query, a key, and a value, and compares its query with the keys of all earlier tokens. If the sequence has length $T$, forming all those comparisons costs $O(T^2)$ operations and needs a cache of $O(T)$ stored key-value vectors per layer during generation. That gives two separate pains:

- **Training cost** grows quadratically with sequence length.
- **Inference cost** grows with the KV cache: every new token must read and attend over vectors for all previous tokens, and the cache itself grows with context and batch size.

There are many alternatives — sliding windows, linear attention, state-space models, and gated recurrent memories. This project explores a less common corner of that design space: **hierarchical binary trees plus a small associative memory**.

We can state the central design tension more sharply:

> If a model stores context in a growing cache (like attention), it can look things up precisely but pays more memory and compute as context grows. If it compresses context into a fixed-size state (like a recurrent network), memory stays constant, but it risks losing exact information. Can we get exact counting and content-addressable recall from a compact state, and spend the rest of the model's capacity on local token modelling and useful context routing?

The ideas below are steps toward answering that question.

### 1.2 Step one: can a tree replace attention?

Imagine arranging the tokens so far as the leaves of a balanced binary tree. Pair adjacent leaves, merge each pair into a parent, pair parents, and continue until a root summarises the whole prefix. That takes only $\log_2 T$ levels. A second pass from the root down can hand each token a summary of everything before it. If each merge is cheap, the whole context mixer costs $O(T \log T)$ instead of $O(T^2)$.

The GTFormer/LimeTree line explores this kind of tree-mixer. The natural merge rule is a **convex combination**:

$$
  \text{parent} = a \cdot \text{left} + (1-a)\cdot \text{right}, \qquad a \in [0,1].
$$

A small learned network chooses $a$ per pair and channel. This has an appealing guarantee: the parent stays inside the range of its children, so values cannot blow up with depth. But that same guarantee hides a limitation. By induction, the root is always a weighted **average** of the leaves with weights summing to one. An average can encode *what fraction* of the leaves had a property, but it cannot encode *how many* had it. If the model is always trained with the same sequence length, it can cheat: multiply the learned proportion by the known length. Change the length and the shortcut breaks.

Our first idea is therefore small and direct: **make the merge additive instead of convex**,

$$
  \text{parent} = \text{left} + g \cdot \text{right}, \qquad g \in [0,1].
$$

This uses the same parameter count and same arithmetic shape, but the root can now carry a sum. Counting stops depending on memorised sequence length. It is a good illustration of a general theme in this work: a safety property can also be an information bottleneck, and removing it can be free.

### 1.3 Step two: a tree needs a memory that can recall and count

A tree summary is query-independent: each node is a compressed representation of its span, and the prefix summary is a weighted fold of block summaries. That is useful for routing and aggregate statistics, but it is not a lookup table. If the model needs to recall a specific earlier fact — *the value associated with this key* — a single compressed prefix vector is a poor place to put it.

So we attach a **matrix-valued associative memory**. A token writes a key into a matrix by an outer product, $M \mathrel{+}= k_t v_t^\top$, and a query reads out $M^\top q_t$. We also keep a normaliser $z \mathrel{+}= k_t$ and, importantly, an **exact additive count register** $c \mathrel{+}= c_t$. The count register is never normalised or decayed: in its simplest mode it is just the number of real tokens seen so far, a scalar that remains exact no matter how the recall readout behaves.

The memory can be organised on a Fenwick tree — the same binary-block structure used for prefix sums in data structures — so that appending a token updates at most $O(\log T)$ blocks and decoding keeps only $O(\log T)$ blocks live per layer. The global-sum layout computes the same sums faster at training time; both are supported.

Two problems quickly become visible, and they lead directly to the next ideas:

1. **The count register does not solve recall.** Reading a count helps counting, but recalling a key requires the matrix memory itself to separate keys.
2. **Additive memory accumulates interference.** If the same key is written several times with different values, additive memory stores the sum of the values rather than the most recent one.

### 1.4 Step three: a delta rule that overwrites instead of accumulating

Suppose a key $k$ is written once with value $v_1$, and later written again with $v_2$. Additive memory holds $k(v_1+v_2)$ and a query on $k$ retrieves a mixture. Many recurrent “fast weight” memories fix this with the **delta rule**: on seeing a key, estimate what the memory currently returns for that key and write only the correction. In matrix form, one version of the update is

$$
  T_t = \operatorname{diag}(w_t)\,T_{t-1}
        - k_t (a_t \odot k_t)^\top T_{t-1}
        + k_t v_t^\top .
$$

The first term decays old memory per channel by $w_t \in (0,1)$. The second subtracts the component of the current state along the writing key, scaled by an in-context update gate $a_t \in [0,1]$. The third adds the new value. When keys are unit-norm and $a_t \approx 1$, a repeated write replaces the old value rather than adding to it. This is the RWKV-7-style affine delta update.

This is a compelling match for the tree project: the tree provides the compressed prefix pathway, and the delta memory provides a content-addressable workspace that can forget and overwrite. We keep the exact additive count register alongside it because the delta rule's overwrite semantics are ideal for recall but not for counting.

There are two immediate engineering questions:

- **How do we compute the delta recurrence fast enough to train a real language model?** A naive loop over tokens is slow on GPUs. We solve this by rewriting a chunk of tokens as a unit-lower-triangular system and computing all chunk summaries in parallel. Only the short sequential carry between chunks and the readout combination remain sequential. We also discovered through capability probes that L2-normalised delta keys make the recall readout $\sqrt{\text{head\_dim}}$ smaller than the additive path at initialization, which caused the full model to ignore the memory path; scaling only the recall columns of the output projection fixes it.
- **Does delta help on the tasks we care about?** On conflict-free recall, additive and delta memory can both work. The delta advantage should appear when keys repeat and the answer must reflect the most recent value. Our probes reflect exactly that distinction, and we report both the positive and inconclusive cases.

### 1.5 Step four: exact local context, cheap decoding, and predictable memory

Three further ideas make the architecture more practical, especially at inference time.

**Sliding-window attention.** Trees and compact memory are good at long-range routing and recall, but exact local syntax benefits from direct access to nearby tokens. A causal sliding window over the last $W$ tokens gives exact local attention with a fixed $W$-token cache and $O(TW)$ work. It can be combined with the tree and memory, or used as an ablation branch.

**Weight-tied looping with per-LI heads.** Instead of making every depth unique, the same layer stack can be applied more than once. Intermediate loop indices can have their own LM heads (LI heads) trained with a small auxiliary loss. An earlier head can propose several tokens cheaply; the final head verifies them. This is the self-speculative decoding idea: if the early loop agrees with the final head often enough, verification accepts several tokens per target forward pass. A persistent decoder session turns this into a practical loop: `snapshot()` records the state by reference, draft tokens advance the state, and `restore()` rewinds without replaying any accepted token.

**Constant-state inference.** For the memory/tree arms, the decoding state does not grow like a Transformer KV cache. At d512/n16/context 2048 the delta memory state is about 0.26 MB fp32 and the Fenwick stack about 0.38 MB, for roughly **0.64 MB total per sequence**, versus ~134 MB for a full-attention transformer at the same context. A sliding window of 256 adds ~16.7 MB fp32; it does not grow with context beyond the window. This matters when context grows to thousands or hundreds of thousands of tokens. It does **not** make weight memory disappear: at inference on a small GPU, large model weights still dominate per-token bandwidth, which is why later sections carefully separate weight size from context-state size.

### 1.6 The plan: tutorial, prototype checks, and the first 1B-scale test

This paper is written as a combination of a tutorial and a research article. The introduction is intended to make the reasoning visible: each design choice follows from a concrete failure mode of the previous one. The rest of the paper:

1. Explains the building blocks in more detail (§2–§3).
2. Reports the checks we ran on the prototype before committing to large-scale compute (§4): exactness tests, capability probes, small language-model ablations, vectorization measurements, and T4 smoke validations.
3. States the first large-scale research plan (§5): a Stage-1 decomposition on Lambda at roughly 190M parameters, followed by **two 1B-parameter training runs** — the selected SODA architecture and a parameter-matched dense Transformer++ control — each on a 20B-token budget.

The 1B runs are the start of the project’s scale-up, not a retrospective claim. The prototype results are presented as diagnostics that shape the protocol; they are not yet evidence of a 1B-scale win.

---

## 2. A tutorial on the moving parts

### 2.1 Tokens, loss, and what “better” means

A language model assigns a probability to each next token given the previous tokens. Training minimises cross-entropy loss, the average negative log probability of the true next token; lower is better. Perplexity is $\exp(\text{loss})$. For comparing architectures we use:
- **validation NLL** on held-out text at a matched token budget;
- **loss by position** — average loss in buckets such as 16–64, 64–256, 256–2048 tokens — to see whether context is actually being used;
- **long-document streaming NLL** on documents much longer than the training context, where a constant-state model has a chance to differ from a full-attention model.

### 2.2 Why attention has a cache, and why trees differ

In full attention, each layer stores keys and values for every previous token. Generating token $T$ requires reading that cache and computing attention over $T$ positions. The cache size per layer is $2 \cdot T \cdot d_{\text{model}}$ values, and with $L$ layers and batch $B$ it grows as $B \cdot L \cdot 2 T d_{\text{model}}$. Double the context and the KV cache doubles; generation also reads more each step.

A recurrent state model replaces the growing cache with a fixed matrix state per layer. A tree prefix structure replaces it with $O(\log T)$ block summaries. Both reduce the context-memory growth, at the cost of needing to show that the compressed state retains the information the language model requires. That is the central evaluation question for this project.

### 2.3 Fenwick trees in one paragraph

A Fenwick tree supports prefix sums with $O(\log N)$ updates and queries. If tokens are leaves, the binary-counter update keeps blocks of sizes $1,2,4,\dots$; after $T$ appends, at most $\log_2 T$ live blocks represent the whole prefix. This is the structure behind the tree-mixer's decode stack and its associative memory. It is the reason the tree/memory decode state grows only logarithmically with context rather than linearly.

---

## 3. Method

### 3.1 Causal tree-mixer

Each `TreeMixerLayer` performs:

1. **Leaf shift.** A causal left-neighbour update produces a token representation $u_t$.
2. **Bottom-up merge.** Pair adjacent nodes level by level up to a root.
3. **Top-down prefix.** Broadcast prefix summaries back to each position.
4. **Token update.** A gated MLP combines token $u_t$ and prefix context $P_t$.
5. **Token MLP.** A SwiGLU token-wise MLP follows the mixer.

With a convex merge, the prefix summary lies in the convex hull of its leaves and cannot carry a total. With an additive gated merge (`parent = left + g * right`), the prefix can carry sums/counts. The two merges have the same arithmetic shape; the difference is information-preserving versus bounded.

### 3.2 Associative memory and exact counting

For each head, the additive memory state is

$$
  M_t = \sum_{j<t} k_j v_j^\top,\qquad
  z_t = \sum_{j<t} k_j,\qquad
  c_t = \sum_{j<t} c_j .
$$

The raw readout is $q_t^\top M_t$; a normalised variant divides by $q_t^\top z_t + \epsilon$, and a hybrid emits both. The count register $c$ is exact and never decayed; in unit mode $c_t$ is simply the number of real previous tokens. The count feature enters the output projection alongside the recall features. The key/value vectors can be RMS-normalized, and optional chunkwise per-head recency decay multiplies old contributions by $\lambda_h^{t-1-j}$ without ever decaying $c$.

Why keep raw readout? Our earlier probes showed that normalising the readout can hurt counting and recall; the raw sum plus a saturating count feature is a deliberately simple, interpretable readout. The cost is that raw sums can grow; normalisation, value norm, and initialization are the controls we study.

### 3.3 RWKV-7 delta-rule memory

For the delta rule, the state update is

$$
  T_t = P_t T_{t-1} + Q_t,\qquad
  P_t = \operatorname{diag}(w_t) - k_t (a_t \odot k_t)^\top,\qquad
  Q_t = k_t v_t^\top .
$$

Here $k_t$ is L2-normalised, $w_t = \exp(-\operatorname{softplus}(w_{\text{proj}} u_t + w_{\text{bias}}))$ is a per-channel decay, and $a_t = \sigma(a_{\text{proj}} u_t + a_{\text{bias}})$ is a per-channel update gate. The update is an affine map on the state: writing a key rotates/subtracts the current memory component along that key and adds the new value. The block composition rule $(P_L,Q_L)$ then $(P_R,Q_R)$ gives $(P_R P_L, P_R Q_L + Q_R)$ — associative and therefore usable in a scan.

**Worked example: repeated keys.** Suppose $k$ is a unit key, $w=1$, and $a=1$. Writing $v_1$ then $v_2$ gives $T_2 = (I - kk^\top)(kv_1^\top) + kv_2^\top = kv_2^\top$: the new value overwrites the old. For $a=0.5$, repeated writes converge geometrically to $kv_2^\top/(1-0.5)$, a bounded saturation rather than unbounded growth. An additive memory would instead store $k(v_1+v_2)^\top$ and grow linearly with the number of writes.

**Why an init correction was needed.** The delta update normalises keys to norm 1, while the additive path RMS-normalises keys to norm $\sqrt{\text{head\_dim}}$. At initialization the delta recall readout is therefore $\sqrt{\text{head\_dim}}$ smaller. In our small full-model MQAR probe this made the memory contribution weak enough that the model ignored it. Scaling only the recall columns of the delta output projection by $\sqrt{\text{head\_dim}}$ (leaving the count column untouched) restored learning. This is an example of why capability probes are part of method development, not decoration.

**Making the chunkwise scan fast.** A direct token loop is slow on GPUs and was the main training bottleneck in the first prototype. Within a chunk, let $W_t$ be the delta-corrected value written by token $t$. The recurrence is equivalent to the unit-lower-triangular linear system

$$
  (I + L) W = V - A_{\text{state}} T_{\text{in}},\qquad
  L_{i,j} = a'_i \cdot k'_j \quad (j<i),
$$

and each chunk's affine summary $T_{\text{out}} = P_{\text{chunk}} T_{\text{in}} + Q_{\text{chunk}}$ can be built in parallel. Only the state carry across chunks and the readout combination loop over chunks. To avoid overflow in pairwise decay factors we work with cumulative log decays:

- On CPU/CUDA, factors are computed in fp64 with fixed internal chunks (cap 64) and log decays centered at half the chunk's total decay; the factor products are cast back to fp32. A numerical floor protects extreme decays. This removes a per-layer `.item()` host sync and makes CUDA use practical.
- MPS has no float64, so it uses an fp32 adaptive-subchunk fallback (cap 256) with cumulative-log factors.

The target is always the same: mathematically exact delta recurrence, step-decode equivalence, and streaming equivalence, independent of the implementation chunk size.

### 3.4 Sliding-window attention

`SlidingWindowAttention` maintains exact causal attention over the last $W$ tokens using RoPE positions and a chunked overlap of query blocks with one look-back block. It costs $O(TW)$ attention work and keeps only $W-1$ key/value pairs per layer during decoding. It is a local-precision complement to the global tree/memory pathways and a useful ablation (tree off, memory off, sliding only).

### 3.5 Weight-tied looping, per-LI heads, and speculative decoding

Weight-tied looping applies the same layers $n_{\text{loops}}$ times. With per-LI heads, each loop index $l$ has its own linear head; training can add an auxiliary cross-entropy at each intermediate index. The final token probabilities come from the final head.

The intuition for decoding is simple. If an early intermediate head predicts the same next token as the final head most of the time, the early head can propose several tokens, and the final model can verify the block in one pass. Verification accepts the longest matching prefix; at the first mismatch the decoder discards the rejected draft. Our prototype evaluates **teacher-forced greedy acceptance rates**: for each draft length $k$, what fraction of positions have the first $k$ draft tokens all match the final greedy token, and how many tokens per block are accepted on average. These numbers estimate the potential benefit; actual wall-clock speculative speedup needs an early-exit decoder path, which is future deployment work.

### 3.6 Exact snapshot/rollback

Speculative decoding requires undoing state after a rejected draft. Rather than replaying accepted tokens or serialising checkpoints, our `GTCausalDecoder` keeps all per-layer state in functional tensors and copied containers. `snapshot()` records references; `restore()` rebinds them. This gives bit-identical continuation across tree stack, chunked/decayed memory, delta state, sliding cache, expander state, and per-`(loop, layer)` states, with no model forward during restore. We treat this exactness as a correctness baseline for any future performance-oriented decoder.

### 3.7 Numerical precision and training implementation

Training supports mixed precision with **fp32 master weights, fp32 gradients, and fp32 AdamW moments** (`--amp` / `--amp_dtype bfloat16`): autocast accelerates forward/backward while the optimizer retains full precision. The delta scan disables autocast internally because its triangular solve and exponential decays need stable arithmetic. Losses over gradient accumulation are accumulated as tensors with one host sync per optimizer step. These choices are part of the method because they determine whether the architecture can be trained at 1B scale within a realistic budget.

---

## 4. First prototype checks: what we learn before scaling

This section reports checks completed on the prototype. They are early evidence about individual building blocks and training behaviour, not a claim that SODA beats transformers at scale.

### 4.1 Counting and the convex merge

In a small sequence-classifier probe, a convex merge reaches 1.00 accuracy at the sequence length it trained on but collapses at longer lengths; an additive gated merge reaches 1.00 across lengths when width and length curriculum are appropriate, with identical arithmetic shape and parameter count. This is the first concrete design lesson: boundedness through convexity is not compatible with exact cardinality.

### 4.2 Recall/counting memory probes

In a 4-seed T4 suite, memory-augmented tree arms solve MQAR-8 and counting N=256 where a same-size transformer does not. The tree-only and no-memory ablations confirm that the memory is doing the recall work.

For the delta-rule memory, on a T4 probe at d64/n2/state32 (800 steps, gradient clipping 1.0):
- counting N=32/128/256: additive `1.000 / 0.254 / 0.252`, delta **`1.000 / 0.885 / 0.772`**;
- repeated-key overwrite MQAR (4/8 pairs): additive `0.912 / 0.625`, delta **`0.997 / 0.978`**;
- unique-key easy MQAR: additive `.983/.817`, delta `.386/.317` under clip 1.0 (an earlier local unclipped run reached `.996/.940`). Easy unique-key MQAR is clipping/lr sensitive; the repeated-key overwrite result is the robust delta advantage.

These results support the intended division of labour: the exact count register preserves counting, while the delta rule gives overwrite recall. They also show why capability probes must report training sensitivity rather than a single lucky setting.

### 4.3 Looping, draft heads, and acceptance

A small looped-model probe (d64/n2, state16, 300 steps, 2 seeds; plus a 1000-step seed-0 run) gives:

| Config | Params | Final loss (300 steps) | Final loss (1000) | Acceptance observation |
|---|---:|---:|---:|---|
| looped n2, per-LI heads, aux 0.1 | 556k | 3.577 | 2.342 | LI2 mean **2.05 accepted / 4-token block** (2.74 at 1000 steps) |
| looped n2, per-LI heads, aux 0 | 556k | 3.635 | — | LI heads random (2.3% agreement) |
| looped n2, shared heads, aux 0.1 | 548k | 3.632 | — | LI2 = final head |
| unlooped n2 additive | 548k | 3.313 | 2.319 | |
| unlooped n4 additive | 1.09M | 3.398 | 2.243 | same effective depth as looped n2 |
| looped n2 delta | 560k | 3.516 | — | delta helps looped |
| unlooped n2 delta | 552k | 3.204 | — | delta helps unlooped |

Two lessons emerge. First, per-LI auxiliary loss is necessary for useful draft heads: without it intermediate heads stay random and acceptance is near zero. Second, in this synthetic task, looping is not yet a cost-normalized win over simply using unlooped depth; the gap is larger at 300 steps and narrows by 1000 steps. The Stage-1 LM protocol therefore includes a looped arm against unlooped controls rather than assuming looping helps.

### 4.4 Small LM A/B: delta memory and vectorized speed

At d128/n4/context 256, batch 4, 300 steps on `data/smoke` (MPS, fp32; 2 seeds for the core pair; one seed for looped arms):

| Arm | Params | Best val loss | 20-batch loss-by-position | Wall time |
|---|---:|---:|---:|---:|
| additive small memory (control) | 9.13M | 7.477 | 7.514 | 71.4 s |
| delta small memory (`memv3_delta`) | 9.20M | **7.375** | **7.500** | **75.9 s** |
| looped additive (seed 0) | 20.66M* | 7.492 | 7.508 | 172.9 s |
| looped delta (seed 0) | 20.70M* | 7.372 | 7.439 | 123.8 s |

\*Looped parameters include per-LI heads at vocab 50304. Delta improves train/val loss by ~0.10 on both seeds, while the 20-batch position-bucket difference is small (~0.014). Vectorizing the delta scan reduced microbenchmark forward/backward time by roughly 8–65× and cut the 300-step delta arm wall time from 305 s to 76 s with essentially unchanged losses. This is why vectorized delta is part of the method: without it, the delta memory would be too slow to consider at scale.

An earlier 200M-parameter pilot of the *earlier* tree/memory recipe (additive memory, 1400 steps, ~46M tokens) trailed a transformer control by ~0.59 nats. That negative result is useful: it says small-scale capability probes do not guarantee language-model parity at scale, and it shapes the Stage-1 protocol below by insisting on matched dense controls and long-context evaluations before the 1B runs.

### 4.5 Decode state and inference memory

At d512/n16/context 2048, `cost_report.py` gives:

| Model / component | Params | Decode state per sequence (fp32) |
|---|---:|---:|
| `memv3_delta` (delta memory + Fenwick stack) | 192.6M | **~0.64 MB** total |
| `memv3_delta` + sliding window 256 | ~193M | + ~16.7 MB |
| GLA baseline (d512/n16) | — | ~2.1 MB |
| full transformer baseline (d512/n16, ctx 2048) | 92.9M | ~134 MB (grows with context) |

This table illustrates the design’s main inference claim: for the memory/tree arms, context state is tiny and does not grow linearly with context. It also clarifies what constant state does and does not solve. On a 10 GB inference GPU, a 4B-parameter model still needs 8 GB in bf16 (4 GB int8, 2 GB int4) for weights alone, and each generated token must read those weights; constant context state saves the KV component but weight bandwidth dominates large-model token generation. The architecture is therefore particularly interesting for **long-context generation with moderate model size**, and the 1B-scale plan is our target.

### 4.6 Correctness, precision, and hardware checks

- **Local test suite:** 357 tests pass, covering causality, decode/streaming parity across all switches, chunk-size invariance through 1024, low-precision delta forward/decode, extreme-decay subchunking, rollback edge cases, looping parity, and gradients.
- **Precision:** delta forward/decode in bf16/fp16 stays finite and close to fp32; the sync-free fp64-factor path on CPU/CUDA and the fp32 adaptive path on MPS pass the same recurrence/streaming tests.
- **Kaggle T4 validation v39:** 340 passed / 4 skipped; counting/MQAR/looping probes and vectorized delta validation complete. T4 arm smokes fit for `memv3_delta` and `looped_memv3_delta`; `mem_only_large_delta` OOMs at d512/ctx2048 with 8 heads × 64 state on a 14.6 GB T4 — a memory-capacity limit, not a correctness failure.
- **Kaggle T4 validation v40:** 337 passed / 4 skipped; CUDA AMP fp32-master smoke runs for `memv3_delta` (val 10.750, ~2006 tok/s) and `looped_memv3_delta` (val 10.688, ~1801 tok/s) pass with `FAILED_STEPS=0`.

---

## 5. Stage-1 plan on Lambda and the two 1B runs

### 5.1 The resource agreement

The scale-up plan for this work is **two 1B-parameter training runs**:

- **Model A — SODA candidate (~1B):** the configuration selected by Stage 1, expected around `d_model=1024`, `n_layers=24`, leaf/gate hidden 2048, vocab 50304, plus the chosen context pathway. With small delta memory (state 64, 1 head) this is about 0.99B parameters; Stage 1 locks any larger memory/looping choices.
- **Model B — parameter-matched dense Transformer++ control (~1B):** a full-attention transformer with dimensions tuned to match parameter count/compute (approximately `d_model≈1536`, `n_layers=24`, same vocab/tokenizer/data).

Both runs use the same pre-tokenized corpus, same context length 2048 for the primary comparison, a target budget of **20B tokens each**, the same seed policy, and the same evaluation harness. We are not attempting a 4B model in this phase.

### 5.2 Stage-1 objective

Stage 1 is a roughly **190M-parameter decomposition and selection study** at d512/n16/context 2048, using 1B tokens per arm (2 seeds for primary arms, 1 for exploratory ablations). It answers:

> Which context pathway earns its parameters and compute at matched scale, and is a SODA variant competitive with matched dense Transformer++ and linear-attention peers on language-model loss, long-context generalization, recall/counting, and efficiency — before spending the two 1B runs?

### 5.3 Stage-1 arms

| Arm | Tree | Memory | Sliding | Role | Seeds |
|---|---|---|---|---|---|
| `memv3_delta` | on | small delta (state 64, 1 head) | off | primary SODA candidate (~192.6M) | 2 |
| `looped_memv3_delta` | on | small delta, 2 loops, per-LI heads, aux 0.1 | off | weight-tying / draft-head candidate | 2 |
| `tree_only` | on | none | off | tree contribution without memory | 2 |
| `mem_only_large_delta` | off | large delta (state=d, 8 heads) | off | tree-off large-memory test | 1 |
| `tree_mem_large` | on | large decayed additive | off | large-memory reference | 1 |
| `sliding_mem_large` | off | large decayed additive | window 256 | sliding/memory without tree | 1 |
| `sliding_tree_mem_large` | on | large decayed additive | window 256 | full hybrid reference | 1 |
| `gla_512` | — | GLA state | — | linear-attention/SSM peer | 2 |
| `transformer_768` | — | — | off | parameter-matched dense control (~190M) | 2 |
| `sliding_transformer` | — | — | window 256 | sliding-window dense control | 1 |

If the probes justify large delta memory, delta versions of the tree/sliding-large hybrids will be added before the final Stage-1 comparison. The legacy additive `memv3` arm has been removed from the launcher; its archived results remain available as historical context, not as a Stage-1 arm.

### 5.4 Stage-1 test battery

Every Stage-1 run is evaluated on:

1. **Language-model validation NLL** at 1B tokens and **loss by position** in buckets (0–1, 1–4, 4–16, 16–64, 64–256, 256–512, 512–2048).
2. **Long-document streaming NLL** on Project Gutenberg books (11k–849k tokens) and code/markdown docs (25k–63k tokens), using chunked prefill and position-relative buckets, including contexts beyond `max_train_len` where feasible.
3. **Capability probes:** counting N=32/128/256, MQAR easy/hard, repeated-key overwrite, passkey/needle recall, and probe clipping sensitivity.
4. **Cost and efficiency:** training tok/s, step time, peak VRAM, parameter count, decode-state bytes, and batch-1/batch-8 decode latency and tokens/s at context 2K/8K/32K using the persistent decoder; for looped arms, per-LI greedy acceptance and snapshot/restore latency.
5. **Stability and precision:** gradient norms, no non-finite losses, AMP fp32-master vs fp32 short checks, extreme-decay/repeated-key tests, and checkpoint/resume validation.

### 5.5 Decision rules

Stage 1 selects **Model A** only if a SODA candidate satisfies all of:

- **Quality:** validation NLL within ~0.02 nats of the best matched dense Transformer++/GLA control at 1B tokens, or a clearly better cost-normalized tradeoff (NLL per FLOP and per decode byte) at matched tokens.
- **Long-context value:** better long-document streaming NLL and/or longer-position buckets than the matched dense control, without short-context regression.
- **Capabilities:** counting/MQAR/overwrite probes remain at least as good as the matched control where applicable.
- **Efficiency:** training wall time within an acceptable factor of the dense control (e.g. ≤1.3× at matched tokens), and decode state/latency compatible with the constant-state design.
- **Stability:** no divergence/NaN, reproducible seeds, and checkpoint resume verified.

If no candidate passes, we stop before the two 1B runs and diagnose at 190M rather than spending the 1B budget. The second 1B slot is reserved for the matched dense Transformer++ control; if two SODA variants are competitive after Stage 1, the second slot may instead serve as a seed replication of the selected SODA model.

### 5.6 Compute and budget

Assumptions: December 2026 Lambda on-demand prices; 30% effective MFU for this nonstandard architecture; $6ND$ training FLOPs; ~30% overhead for evaluation, restarts, and sampling.

- **Stage 1 (~190M arms, 1B tokens, ~20 runs):** $20 \times 6 \times 0.19\text{B} \times 1\text{B} \approx 2.3\times10^{19}$ FLOPs, about 20–35 GPU-hours compute at 30% MFU on H100/GH200-class hardware (~35–55 GPU-hours with overhead). Estimated **~$100–350** plus ~$50 for long-doc evals/data prep.
- **Two 1B models, 20B tokens each:** $2\times6\times1\text{B}\times20\text{B} = 2.4\times10^{20}$ FLOPs.
  - H100/GH200-class: ~224 GPU-hours compute; **~$600–$1,500** with overhead depending on GPU price (GH200 $2.59/GPU-hr vs H100 $4.89/GPU-hr).
  - B200-class: ~99 GPU-hours compute; **~$800–$1,100** with overhead.
  - A100-80GB: ~712 GPU-hours ≈ $2,270 before overhead — over budget, so H100/GH200/B200 is preferred.
- Total Stage 1 + two 1B runs + contingency fits **$2,000** on GH200/H100/B200; on H100, cap tokens near 15–20B each and monitor actual MFU.

Memory: a 1B model with fp32 master weights needs ~16 GB static (weights + grads + AdamW moments) plus activations; this fits one 80–96 GB GPU comfortably, so no distributed training code is required for the first 1B runs. The 20B-token corpus is ~40 GB as uint16 token IDs and must be prepared before the runs; Stage 1 can use a 1B-token shard.

### 5.7 Reporting

For every Stage-1 and 1B run we archive: config, seed, git SHA, `train_log.jsonl`, `summary.json`, checkpoint-resume check, validation curves, loss-by-position, long-doc streaming NLL, capability probe JSONs, throughput/VRAM/decode tables, and a short decision memo selecting Model A. Code, configs, logs, and checkpoints are public in the repository.

---

## 6. Limitations and open questions

- **No 1B results yet.** The architecture is motivated by clear mechanism-level findings, but a previous 200M pilot of an earlier tree/memory recipe trailed a transformer; the redesign is not yet proven at scale.
- **Looping is not yet a win.** In the small probe, 300-step looped models underperform unlooped models; the gap narrows at 1000 steps, but no cost-normalized advantage is established. Per-LI draft acceptance is promising, but actual speculative tokens/s needs an early-exit decoder.
- **Delta easy-unique-key MQAR is clipping/lr sensitive**; repeated-key overwrite and counting are the robust wins. Stage 1 reports both.
- **Delta speed is implementation-sensitive.** Vectorization removed the major Python-loop bottleneck, but end-to-end training speed must be measured on the actual Lambda GPU; the budget assumes 30% MFU.
- **Constant state helps long-context memory, not weight-read cost.** At 4B inference parameters on a 10 GB GPU, weight bytes dominate decode bandwidth; our architecture’s advantage is avoiding KV growth, not avoiding weight bandwidth.
- **Data preparation** for a 20B-token shard (~40 GB) must be scheduled before the 1B runs.

---

## 7. Conclusion and the road ahead

SODA starts from a simple question about long-context language models: can a tree and a small associative memory carry context without quadratic attention or a growing KV cache? The answer so far is a design with explicit mechanisms: an additive tree merge that can count, an exact count-register memory with content-addressable recall, a gated delta-rule memory that overwrites old associations and trains efficiently with a chunkwise triangular solve, exact local attention, weight-tied looping with draft heads, and exact rollback for speculative decoding. The prototype checks validate the algebra, decode equivalence, low-precision behaviour, vectorized speed, and CUDA AMP training, while also exposing where more work is needed (looping, easier recall tasks, and scale-up).

The next step is the pre-registered Stage-1 decomposition on Lambda at ~190M parameters. If a SODA candidate survives that stage, it becomes Model A for the first 1B-parameter training run, alongside a parameter-matched dense Transformer++ control as Model B, each at a 20B-token budget. Whether the result is positive or negative, the protocol is designed to tell us which context pathway deserves the parameters and whether the constant-state design survives contact with billion-parameter language modeling.

---

## References and artifacts

- GTFormer (arXiv:2610.37524) and LimeTree (arXiv:2611.30934); clean-room specification and analysis in `gtformer_causal_implementation_spec.md` and `docs/fenwick_language_model.md`.
- Public repository: <https://github.com/rbf22/soda>
- Architecture/ablation notes: `docs/long_context_redesign.md`.
- Prototype result files: `results/flm_suite_final.json`, `results/probe_delta_rule.json`, `results/probe_delta_rule_mqar.json`, `results/probe_looping.json`, `results/looping_ablations/`, `results/lm_ab/`, `results/kaggle_amp_smoke/`, `results/memv3_mh.json`.
- Tests: `tests/` (357 local tests; Kaggle T4 v39/v40 status in `results/kaggle_validation_v*_status.txt`).
