# SODA: A Constant-State Tree-Mixer with Delta-Rule Associative Memory for Efficient Long-Context Language Modeling

**Robert Fenwick**  
*Independent researcher*  
Code and run logs: <https://github.com/rbf22/soda>

*GenRxiv preprint draft — 28 December 2026*  
*Status: opening technical report of the SODA project — a tutorial-style introduction to the ideas, their synergies, and the Stage-1 evaluation plan. The two 1B-parameter runs are the first large-scale runs planned for this project and have not yet been launched.*

---

## Abstract

A long-context language model faces two cost walls. Training self-attention scales quadratically with context length, and inference must keep a key-value (KV) cache that grows linearly with every token already seen. Both push long context toward more hardware and slower token generation.

This paper starts from a simple question: **can a language model mix context with a tree and a fixed-size associative memory, instead of comparing every token with every other token?** We introduce **SODA**, a causal architecture assembled from a small set of ideas that are designed to reinforce one another:

1. **Tree mixing.** A Fenwick-tree token mixer replaces dense attention with `O(log T)` levels of pairwise merging and prefix broadcast. A naive convex merge can route and select but cannot count; an additive gated merge restores summation at the same arithmetic cost.
2. **Associative recall plus exact counting.** A matrix-valued associative memory gives the tree content-addressable recall, while a separate additive count register remains exact and is never decayed.
3. **Overwrite instead of accumulation.** An RWKV-7-style delta rule updates memory by subtracting the current key's component before writing the new value, so repeated keys overwrite instead of interfering. A vectorized chunkwise triangular solve makes this practical on modern GPUs, and an initialization correction aligns its readout scale with the additive path.
4. **Local exactness and cheap decoding.** A sliding-window attention branch supplies exact local context; weight-tied looping with per-loop-index (per-LI) heads adds draft predictions for self-speculative decoding; and a persistent decoder session snapshots/restores state by reference with zero model replay.

A central theme of the paper is **synergy**: the components are not independent tricks. Staying query-independent in the tree and query-dependent in the memory separates structure from retrieval; keeping counting additive while making recall overwrite-based separates invariants from associative content; sliding attention covers exact local syntax while the tree/memory cover long range; and constant-size decode state, weight-tied draft heads, and zero-replay rollback together address long-context generation latency.

This is a tutorial-and-article report. The introduction develops the ideas and the reasoning behind them; the method section explains each building block from first principles; a dedicated section analyses the synergies and the tensions between them; and the final section states a pre-registered **Stage-1 evaluation plan on Lambda** at roughly 190M parameters to test whether combinations of these approaches can eclipse a parameter-matched Transformer++ baseline, including a state-budget sweep that targets roughly 100× compression at 128K context. If a combination succeeds, it becomes Model A for the first 1B-parameter run, alongside a matched dense Transformer++ control as Model B, each trained on a 20B-token budget.

---

## 1. Introduction: the ideas and the thinking behind them

### 1.1 The context problem in plain terms

A language model predicts the next token from the tokens before it. The standard mechanism for using that context is **self-attention**: each token projects a query, a key, and a value, then compares its query with the keys of all earlier tokens. For a sequence of length $T$, this costs $O(T^2)$ work and requires a cache of $O(T)$ key-value vectors per layer during generation.

That creates two distinct pressures:

- **Training cost** grows quadratically with sequence length.
- **Inference memory and latency** grow with the KV cache: every new token must read accessible key-value state, and the cache grows with context and batch size.

Many alternatives exist — sliding windows, linear attention, state-space models, and gated recurrent memories. This project explores another corner of the design space: **hierarchical binary trees plus a compact associative memory**.

The central design tension can be stated simply:

> If a model stores context in a growing cache, it can retrieve precise details but pays more memory and per-token work as context grows. If it compresses context into a fixed-size state, memory stays constant, but it risks losing exact counts or specific associations. Can we keep exact counting and content-addressable recall in a compact state, and use the saved capacity for local token modelling and useful context routing?

The ideas in this paper are a sequence of answers to that question.

### 1.2 Step one: can a tree replace attention?

Arrange the tokens so far as the leaves of a balanced binary tree. Pair adjacent leaves, merge each pair into a parent, pair parents, and continue until a root summarises the prefix. That takes only $\log_2 T$ levels. A second pass from the root down can give every token a summary of everything before it.

The natural merge rule is a **convex combination**:

$$
  \text{parent} = a \cdot \text{left} + (1-a)\cdot \text{right}, \qquad a \in [0,1].
$$

A small learned network chooses $a$ per pair and channel. The appeal is stability: the parent always lies between its children, so values cannot explode up the tree. But the same property creates a limitation. By induction, the root is an average of the leaves with weights summing to one. An average can encode *what fraction* of the leaves had some property, but it cannot encode *how many* had it. If the model is always trained at the same sequence length, it can compensate by multiplying the learned proportion by the known length; change the length and the shortcut fails.

So the first design change is small: **make the merge additive**,

$$
  \text{parent} = \text{left} + g \cdot \text{right}, \qquad g \in [0,1].
$$

This has the same parameter count and arithmetic shape as the convex merge, but the root can carry a sum, so counting no longer depends on a fixed length. It illustrates a recurring theme: a boundedness guarantee can also be an information bottleneck, and removing it can be free in FLOPs.

### 1.3 Step two: a tree needs a memory that can recall and count

A tree summary is query-independent: a node is a compressed summary of a span, and the prefix is a weighted fold of block summaries. That is useful for routing and aggregate statistics, but it is not a lookup table. If a token needs *the value associated with this key*, a single compressed prefix vector is a poor place to store it.

So we attach a **matrix-valued associative memory**. A token writes a key-value outer product into a matrix,

$$
  M_t = \sum_{j<t} k_j v_j^\top,
$$

and a query reads out $q_t^\top M_t$. We also keep a normaliser $z_t = \sum_{j<t} k_j$ and an **exact additive count register** $c_t = \sum_{j<t} c_j$. The count register is never normalized or decayed; in unit mode it is simply the number of real previous tokens, exact regardless of how the recall readout behaves.

The memory can live on a Fenwick tree — the same binary-block structure used for prefix sums in data structures — so appending a token updates at most $O(\log T)$ blocks and decoding keeps only $O(\log T)$ blocks live per layer. A global-sum layout computes the same sums faster at training time; both are supported.

This immediately exposes two limitations of the simple design:

1. **The count register does not solve recall.** Counting tokens is easy with a scalar; recalling the value attached to a particular key requires the matrix memory to separate and preserve associations.
2. **Additive memory accumulates interference.** Writing the same key several times stores the sum of the values rather than the latest one.

### 1.4 Step three: a delta rule that overwrites instead of accumulating

Suppose a key $k$ is written with value $v_1$, then later with value $v_2$. Additive memory holds $k(v_1+v_2)^\top$, and a query on $k$ retrieves a mixture. A **delta rule** fixes this by computing what the memory currently predicts for a key and writing only the correction. In matrix form, one gated version (RWKV-7 style) is

$$
  T_t = \operatorname{diag}(w_t)\,T_{t-1}
        - k_t (a_t \odot k_t)^\top T_{t-1}
        + k_t v_t^\top .
$$

- The first term decays old memory per channel by $w_t \in (0,1)$.
- The second subtracts the component of the current state along the writing key, scaled by an in-context update gate $a_t \in [0,1]$.
- The third adds the new value.

With unit-norm keys and $a_t \approx 1$, a repeated key replaces its old value instead of adding to it. With $a_t < 1$, repeated writes saturate geometrically rather than growing linearly. This is exactly the kind of overwrite semantics associative recall wants. Meanwhile, the exact additive count register stays separate because counting wants accumulation, not overwriting.

Two engineering questions follow:

- **How do we compute the delta recurrence fast enough to train a real language model?** A naive per-token loop is slow. Within a chunk, the recurrence can be rewritten as a unit-lower-triangular linear system whose solve and per-chunk summaries are computed in parallel; only the short carry between chunks and the readout combination remain sequential. To keep pairwise decay factors numerically stable, the implementation uses cumulative log decays, fp64 factors on CPU/CUDA with fixed internal chunks, and an fp32 adaptive fallback on MPS.
- **Does the readout scale match the additive path?** L2-normalized delta keys have norm 1, whereas additive RMS-normalized keys have norm $\sqrt{\text{head\_dim}}$. That makes the delta recall readout smaller by $\sqrt{\text{head\_dim}}$ at initialization. Scaling only the recall columns of the delta output projection by $\sqrt{\text{head\_dim}}$ compensates; the count-register column is left untouched.

### 1.5 Step four: local attention, looping, rollback, and constant-state inference

Three further ideas make the architecture more practical at inference time and more flexible as a family of models.

**Sliding-window attention.** Trees and compact memory are well suited to long-range routing and recall, but exact local syntax benefits from direct access to nearby tokens. A causal sliding window over the last $W$ tokens gives exact local attention with a fixed $W$-token cache and $O(TW)$ work. It can complement the tree and memory, or stand alone as an ablation.

**Weight-tied looping and per-LI heads.** Instead of making every layer unique, the same layer stack can be applied more than once. Each loop index can have its own LM head trained with a small auxiliary loss. An early intermediate head can propose several tokens cheaply, while the final head verifies them. This is self-speculative decoding: if an early loop agrees with the final head often enough, the verifier accepts multiple tokens per target pass. Weight tying reduces unique parameters; per-LI heads are small and can act as free draft models alongside the shared stack.

**Exact snapshot/rollback.** A persistent decoder session can keep all per-layer state functional and copy only container references into a snapshot. `restore()` rebinds state without replaying any accepted tokens. Speculative decoding therefore has an exact, cheap way to discard rejected drafts across tree stack, chunked/decayed memory, delta state, sliding cache, expander state, and looped per-`(loop, layer)` states.

**Constant-state inference.** For the memory/tree arms, the decoding state does not grow like a Transformer KV cache. The difference becomes dramatic at long context. The table below compares per-sequence fp32 decode state (unless noted) at 2K and 128K tokens:

| State (per sequence) | 2K context | 128K context | Growth |
|---|---:|---:|---|
| SODA `memv3_delta`, d512/n16 (~190M) | 0.66 MB | **0.85 MB** | tree `O(log T)`, memory `O(1)` |
| same + sliding window 256 | 17.4 MB | 17.6 MB | window-bounded |
| SODA `memv3_delta`, d1024/n24 (~1B-class) | 1.57 MB | **2.16 MB** | tree `O(log T)`, memory `O(1)` |
| same + sliding window 256 | 51.7 MB | 52.3 MB | window-bounded |
| full-attention transformer KV, d512/n16 | 134 MB | **8.59 GB** fp32 (**4.29 GB** bf16) | linear in `T` |
| full-attention transformer KV, d1024/n24 (~1B-class) | 403 MB | **25.77 GB** fp32 (**12.88 GB** bf16) | linear in `T` |

At 128K, the d512/n16 SODA delta-memory state is about **10,000× smaller** than the matched full-attention KV cache (0.85 MB vs 8.59 GB fp32), and a 1B-class SODA model needs ~2.16 MB of context state versus ~25.8 GB fp32 / 12.9 GB bf16 for a 1B-class full-attention transformer. On a 10 GB inference GPU, the matched d512/n16 transformer's bf16 KV cache alone is 4.29 GB per sequence at 128K (about 43% of the GPU), and a 1B-class transformer's 12.9 GB bf16 KV cache does not fit before any weights or activations; the SODA memory/tree arms fit their context state in a few MB (or ~52 MB with a 256-token sliding window). Per generated token, full attention also reads the whole KV cache at each step, whereas the SODA state read is fixed. This makes long-context generation memory- and bandwidth-predictable.

These are **state-only** numbers (weights, activations, and logits are separate), and the transformer comparison assumes standard multi-head attention; grouped-query attention reduces the KV constant but keeps its linear growth in $T$.

**A state-budget target, not maximum compression.** The sub-MB figures above reflect the small `state=64` configuration; they are not a design requirement. The useful target is **enough state capacity while still retaining ~100× compression** at long context. At 128K, a matched full-attention transformer needs 4.29 GB bf16 KV for d512/n16 (~190M) and 12.88 GB bf16 for d1024/n24 (~1B-class). A ~100× reduction therefore permits roughly **20–40 MB** of state for the 190M model and **60–130 MB** for the 1B-class model. Concrete mixes inside that budget:

| Model (128K context) | Delta memory | Sliding window | Tree state | Total | vs matched Transformer KV (bf16) |
|---|---:|---:|---:|---:|---:|
| d512/n16 (~190M) | state 1024, 16×64: 4.2 MB fp32 | W=512 bf16: 16.7 MB (W=1024: 33.5 MB) | 0.6–1.5 MB | **22–39 MB** | ~110–190× smaller (4.29 GB) |
| d1024/n24 (~1B) | state 1024, 16×64: 6.3 MB fp32 (state 2048, 16×128: 25 MB) | W=512 bf16: 50 MB (W=1024: 100 MB) | 1.8–3 MB | **60–130 MB** | ~100–200× smaller (12.88 GB) |

This is a much better use of the constant-state advantage than minimizing bytes: delta state stays fp32 for stability, sliding KV can match the model's bf16 dtype, and the Fenwick stack remains a few MB. The extra state bandwidth is small relative to weight reads: for a 1B bf16 model, reading ~2 GB of weights per generated token dwarfs a ~50–130 MB state read per token. Batch inference scales state with batch (`batch × per-sequence state`), but even batch 8 stays well within a 10 GB budget for the 1B-class mix. The state budget is therefore an explicit design and evaluation axis in Stage 1.

It does not eliminate weight memory: for a large model on a small GPU, reading weights per token still dominates latency, and a 4B model on 10 GB still needs int8/int4 weights. Separating context-state growth from weight size is a central design consideration.

### 1.6 Why these pieces might compose

The components are not independent add-ons; their strengths complement each other's weaknesses:

- **Counting vs overwrite.** Additive memory can count but interferes on repeated keys; delta memory overwrites but forgets counts. Keeping an exact additive count register beside a delta memory gives both exact cardinality and clean recall.
- **Query-independent vs query-dependent context.** Tree summaries provide a shared, content-independent structured prefix; memory readout is query-dependent and can retrieve a specific association. Using both separates routing/aggregation from lookup.
- **Local exactness vs long-range state.** Sliding-window attention handles exact short-range patterns; the tree/memory state handles long-range context without a growing cache.
- **Constant state + draft heads + rollback.** Long contexts become memory-predictable; weight-tied per-LI heads supply cheap drafts; exact rollback makes verifying drafts safe and replay-free.
- **Parameter sharing + selective capacity.** Weight tying reuses the layer stack; per-LI heads add draft capability with little parameter overhead; memory projections are compact compared with token-wise MLPs.

Section 4 develops these synergies in detail, as well as the tensions that Stage 1 must test rather than assume.

### 1.7 The plan: tutorial, synergies, and the Stage-1 race against the transformer

This paper is a combination of a tutorial and a research article. The introduction makes the design reasoning visible; the method section explains the building blocks; the synergy section discusses how they reinforce each other; and the final section defines the first large-scale experiment.

**Stage 1 on Lambda tests combinations of these approaches directly against a matched Transformer++ baseline.** The question is not merely whether each component helps in isolation, but whether one or more of the combined architectures can **eclipse the transformer** at matched parameter count, token budget, compute, and evaluation protocol. Stage 1 runs at roughly 190M parameters on 1B tokens; if a SODA combination succeeds, it becomes Model A for a first 1B-parameter run, with a matched dense Transformer++ control as Model B, each trained on 20B tokens.

---

## 2. A tutorial on the moving parts

### 2.1 Tokens, loss, and what “better” means

A language model assigns probabilities to the next token given previous tokens. Training minimizes cross-entropy loss, the average negative log-probability of the true next token; lower is better. Perplexity is $\exp(\text{loss})$. We compare architectures with:

- **validation NLL** on held-out text at matched tokens;
- **loss by position** in buckets such as 16–64, 64–256, and 256–2048, to see whether context is actually being used;
- **long-document streaming NLL** on documents much longer than the training context, where constant-state inference has a chance to diverge from full attention.

### 2.2 Why attention has a cache, and why trees differ

In full attention, each layer stores keys and values for every previous token. Generating token $T$ reads that cache and attends over $T$ positions. Cache size per layer is $2Td_{\text{model}}$ values; with $L$ layers and batch $B$ it is $2BLTd_{\text{model}}$ and grows linearly with context. A recurrent state model replaces the growing cache with a fixed per-layer state. A tree prefix structure replaces it with $O(\log T)$ block summaries. Both reduce context-memory growth, at the cost of needing to retain what the language model needs.

### 2.3 Fenwick trees in one paragraph

A Fenwick tree maintains prefix sums with $O(\log N)$ update/query. With tokens as leaves, a binary-counter update keeps blocks of sizes $1,2,4,\dots$; after $T$ appends, at most $\log_2 T$ live blocks represent the prefix. This structure underlies the tree-mixer's decode stack and the Fenwick form of the associative memory. It is why tree/memory decode state grows only logarithmically (or not at all for the memory matrix) with context instead of linearly.

---

## 3. Method

### 3.1 Causal tree-mixer

Each `TreeMixerLayer` performs:

1. **Leaf shift.** A causal left-neighbour update produces token representation $u_t$.
2. **Bottom-up merge.** Pair adjacent nodes level by level to a root.
3. **Top-down prefix.** Broadcast prefix summaries back to every position.
4. **Token update.** A gated MLP combines token $u_t$ with prefix context $P_t$.
5. **Token MLP.** A SwiGLU token-wise MLP follows.

A convex merge bounds values to the convex hull of leaves but cannot sum. An additive gated merge (`parent = left + g * right`) can carry sums/counts at the same arithmetic shape. All merge forms are switchable; the model can also run with the tree context disabled to measure what the tree contributes.

### 3.2 Associative memory and exact counting

For each head, the additive memory state is

$$
  M_t = \sum_{j<t} k_j v_j^\top,\qquad
  z_t = \sum_{j<t} k_j,\qquad
  c_t = \sum_{j<t} c_j .
$$

The raw readout is $q_t^\top M_t$. A normalised variant divides by $q_t^\top z_t + \epsilon$, and a hybrid emits both. The count register $c$ is exact and never decayed; in unit mode it is the number of real previous tokens. The count feature enters the output projection alongside the recall features. Keys/values can be RMS-normalized, and optional per-head chunkwise decay multiplies old contributions by $\lambda_h^{t-1-j}$ without decaying $c$.

We keep the raw sum readout and make normalization optional: for counting, magnitude matters, and a normalised readout can remove the very scale signal that distinguishes 1 from 100. Value norm and initialization provide the stability controls instead.

### 3.3 RWKV-7 delta-rule memory

For `associative_mem_rule="delta"`, the state update is

$$
  T_t = P_t T_{t-1} + Q_t,\qquad
  P_t = \operatorname{diag}(w_t) - k_t (a_t \odot k_t)^\top,\qquad
  Q_t = k_t v_t^\top .
$$

Here $k_t$ is L2-normalized, $w_t = \exp(-\operatorname{softplus}(w_{\text{proj}} u_t + w_{\text{bias}}))$ is a per-channel decay, and $a_t = \sigma(a_{\text{proj}} u_t + a_{\text{bias}})$ is a per-channel update gate. The update is an affine map on the state: writing a key subtracts the current memory component along that key and adds the new value. The affine composition rule $(P_L,Q_L)$ then $(P_R,Q_R)$ gives $(P_R P_L, P_R Q_L+Q_R)$, which is associative and usable in a chunkwise scan.

**Worked example: repeated keys.** Suppose $k$ is a unit key, $w=1$, and $a=1$. Writing $v_1$ then $v_2$ gives $T_2=(I-kk^\top)(kv_1^\top)+kv_2^\top=kv_2^\top$: the new value overwrites the old. For $a=0.5$, repeated writes converge geometrically to $kv_2^\top/(1-0.5)$, a bounded saturation rather than unbounded growth. An additive memory would store $k(v_1+v_2)^\top$ and grow linearly with the number of writes.

**Readout-scale compensation.** Because delta keys have norm 1 while additive RMS-normalized keys have norm $\sqrt{\text{head\_dim}}$, the raw delta recall readout is smaller by $\sqrt{\text{head\_dim}}$ at initialization. Scaling only the recall columns of the delta output projection by $\sqrt{\text{head\_dim}}$ matches the additive readout scale; the exact count-register column keeps its normal scale.

**Chunkwise solver.** A per-token loop is slow on GPUs. Within a chunk, let $W_t$ be the delta-corrected value written by token $t$. The recurrence is equivalent to the unit-lower-triangular system

$$
  (I + L) W = V - A_{\text{state}} T_{\text{in}},\qquad
  L_{i,j} = a'_i \cdot k'_j \quad (j<i),
$$

and all chunk affine summaries $T_{\text{out}} = P_{\text{chunk}} T_{\text{in}} + Q_{\text{chunk}}$ can be computed in parallel. Only the short sequential carry between chunks and the readout combination loop over chunks. Pairwise decays are computed from cumulative log decays to stay bounded; CPU/CUDA uses fixed internal chunks (cap 64) with fp64 decay factors and casts products back to fp32, while MPS uses the fp32 adaptive-subchunk fallback (cap 256). The solver is exact and invariant to the requested chunk size; decode uses the same recurrence via a running state.

### 3.4 Sliding-window attention

`SlidingWindowAttention` maintains exact causal attention over the last $W$ tokens with RoPE absolute positions. Forward uses overlapping query blocks of size $W$ with one look-back block, giving $O(TW)$ work; decoding keeps only the last $W-1$ key/value pairs per layer. It supplies local precision alongside the global tree/memory pathways and is also a standalone ablation branch.

### 3.5 Weight-tied looping and per-LI heads

With $n_{\text{loops}}>1$, the same layers are applied repeatedly. With per-LI heads, each loop index has its own output head; training can add an auxiliary cross-entropy at intermediate loop indices, while final probabilities use the final head.

The decoding intuition: if an early intermediate head agrees with the final head often, it can propose a block of tokens and the final model can verify them. Verification accepts the longest matching prefix; on the first mismatch, state is restored to the pre-draft snapshot. Stage 1 measures teacher-forced greedy acceptance (the fraction of positions whose first $k$ draft tokens match the final greedy token, and mean accepted tokens per block) to estimate the potential speedup; actual wall-clock speedup requires an early-exit draft path and is left as deployment work.

### 3.6 Exact snapshot and rollback

`GTCausalDecoder` keeps all per-layer state in functional tensors and copied Python containers. `snapshot()` references that state; `restore()` rebinds it. Snapshots are therefore reference copies, and restore performs no model forward. This is exact across the tree stack, chunked/decayed memory, delta running state, sliding cache, expander state, and per-`(loop, layer)` state, making speculative verification safe by construction.

### 3.7 Numerical precision and training implementation

Training supports mixed precision with **fp32 master weights, fp32 gradients, and fp32 AdamW moments** (`--amp`, `--amp_dtype bfloat16`): autocast accelerates forward/backward while parameters and optimizer stay fp32. Delta internal math disables autocast so its stable fp32/fp64 arithmetic is preserved. Losses over gradient accumulation are accumulated as detached tensors with a single host sync per optimizer step. Streaming chunk prefill carries state across arbitrary chunks for tree-off GT arms, sliding attention, GLA, and transformer baselines, with exact parallel-vs-streaming parity tests.

Correctness is enforced by tests covering causality, decode/streaming parity across switches, chunk-size invariance, low-precision delta behaviour, extreme-decay handling, rollback edge cases, looping parity, and gradients.

---

## 4. Synergies between the approaches

The architecture is more interesting than the sum of its ablations because several pairs of mechanisms solve different halves of the same problem.

### 4.1 Additive counting vs overwrite recall

Counting and associative recall place opposite requirements on a memory update:

- Counting wants every occurrence retained as an additive total, invariant to ordering and decay.
- Recall with repeated keys wants later writes to replace earlier ones instead of mixing.

The additive `c` register is exact and never decayed, so the model can always recover the number of tokens seen. The delta-rule matrix state supplies overwrite semantics for recall. Separating the invariants lets each mechanism do what it is good at; a single additive memory would have interference, while a single delta memory would saturate counts. This is the clearest structural synergy in SODA.

### 4.2 Query-independent tree routing and query-dependent recall

The tree prefix summary is query-independent: every token receives a structured summary of its prefix folded over Fenwick blocks. This is a good substrate for aggregation, routing, and local feature construction, but it cannot select a specific earlier value on demand. The associative memory readout is query-dependent: the current token's query decides which stored associations surface. Together, the tree provides structured context and the memory provides content-addressable lookup; the model does not have to force one mechanism to do both.

### 4.3 Local exactness plus global compactness

Long-context language has both local syntax and long-range dependencies. Sliding-window attention is exact for the last $W$ tokens, with fixed $O(W)$ state. The tree/Fenwick summary covers earlier positions with $O(\log T)$ blocks, and the memory state covers them in a fixed matrix. Combining them gives exact local detail without giving up long-range context, and the sliding window can be switched off independently to measure whether the tree/memory pathways are enough on their own.

### 4.4 Constant-state context, weight-tied drafting, and zero-replay rollback

For long-context generation, three inference costs matter: how much state grows with context, how many target-model passes are needed per token, and how expensive it is to reject a draft. SODA addresses them with a common design:

- Memory/tree/sliding state is fixed or $O(\log T)$, so context growth does not inflate per-token state.
- Weight-tied looping reuses the same stack; per-LI heads provide inexpensive early-loop drafts, and auxiliary loss encourages those drafts to agree with the final head.
- Functional state plus reference snapshots make rollback zero-replay and exact, so speculative verification can reject without corrupting or recomputing state.

These pieces compound: a constant-state long-context model is a natural candidate for speculative decoding because verification stays cheap, and exact rollback makes speculative decoding practical without duplicating the model.

### 4.5 Parameter and compute sharing

The tree mixer's merge operations are a small fraction of model parameters and FLOPs; most capacity is in token-wise MLPs. Memory projections (even with 64–1024 state width) add relatively few parameters compared with those MLPs, and delta arbitration is cheap once vectorized into a chunkwise triangular solve. Weight-tied looping recovers depth from reused layers, while per-LI heads add only a small extra linear projection per loop. This suggests a parameter allocation where context machinery is compact and capacity is reinvested in depth/width rather than duplicated unproductive weights. Stage 1 tests whether this allocation actually pays off.

### 4.6 Tensions the design must respect

Synergy is a hypothesis, not a guarantee. Some tensions are real:

- **Multiple context pathways add compute and parameters.** Tree + memory + sliding attention each contribute; Stage 1 must test whether combining them beats the best single pathway at matched cost.
- **Delta rule sensitivity.** Overwrite semantics help repeated keys but can be sensitive to learning rate, gradient clipping, and initialization; the exact count register protects counting but not recall.
- **Looping is not automatically cheaper.** Reusing layers reduces unique parameters but can make optimization harder; per-LI draft acceptance must be measured, not assumed.
- **Constant state does not make weight reads free.** At large parameter counts on a small inference GPU, per-token bandwidth is dominated by model weights, not context state. The constant-state advantage grows in importance with context length and with fixed-size state models; it is not a claim that context is free.

Stage 1 is designed to put these synergies and tensions to an empirical test against a parameter-matched Transformer++.

---

## 5. Stage-1 evaluation plan on Lambda and the two 1B models

### 5.1 Resource agreement

The scale-up plan for this work is **two 1B-parameter training runs**:

- **Model A — SODA candidate (~1B):** the configuration selected by Stage 1, expected around `d_model=1024`, `n_layers=24`, leaf/gate hidden 2048, vocab 50304, plus the chosen context pathway. With small delta memory (state 64, 1 head) this is about 0.99B parameters; Stage 1 locks any larger memory/looping choices.
- **Model B — parameter-matched dense Transformer++ control (~1B):** a full-attention transformer with dimensions tuned to match parameter count/compute (approximately `d_model≈1536`, `n_layers≈24`, same vocab/tokenizer/data).

Both runs use the same pre-tokenized corpus, same context length 2048 for the primary comparison, target budget of **20B tokens each**, same seed policy, and same evaluation harness. We are not attempting a 4B model in this phase.

### 5.2 What Stage 1 is testing: can the combinations eclipse the transformer?

Stage 1 is a roughly **190M-parameter experiment at d512/n16/context 2048**, using 1B tokens per arm (2 seeds for primary arms, 1 for exploratory ablations). Its central question is:

> At matched parameter count, tokens, compute, and context, do one or more combinations of tree mixing, additive counting, delta-rule memory, sliding attention, and weight-tied looping **eclipse a parameter-matched dense Transformer++** on language-model loss, long-context generalization, recall/counting, and decode efficiency?

A combination is not carried forward merely because its components are individually sensible; the combined system must win against the transformer on the pre-registered criteria. Because constant-state arms can afford ~100× compression, Stage 1 also treats **state budget** as an axis: we test larger delta memory and longer sliding windows rather than assuming the smallest state is best.

The stage therefore serves three purposes:

1. **Direct race:** test full SODA combinations against a matched Transformer++ control and a linear-attention/SSM peer (GLA), not only against each other.
2. **Decomposition:** use component ablations (tree off, memory off, sliding off, looping off) to see which combinations produce any advantage and why.
3. **State-budget Pareto:** find the knee of quality versus 128K decode state (targeting roughly 100× smaller than the matched transformer KV) rather than maximising compression.

### 5.3 Stage-1 arms

| Arm | Tree | Memory | Sliding | Role | Seeds |
|---|---|---|---|---|---|
| `memv3_delta` | on | small delta (state 64, 1 head) | off | primary SODA candidate (~192.6M) | 2 |
| `memv3_delta_s512`† | on | delta state 512 (8×64) | off | state-budget sweep | 2 |
| `memv3_delta_s1024`† | on | delta state 1024 (16×64) | off | state-budget sweep | 2 |
| `memv3_delta_s1024_w512`† | on | delta state 1024 | window 512 | state+sliding mix | 2 |
| `memv3_delta_s1024_w1024`† | on | delta state 1024 | window 1024 | state+sliding mix | 2 |
| `looped_memv3_delta` | on | small delta, 2 loops, per-LI heads, aux 0.1 | off | weight-tying / draft-head candidate | 2 |
| `tree_only` | on | none | off | tree contribution without memory | 2 |
| `mem_only_large_delta` | off | large delta (state=d, 8 heads) | off | tree-off large-memory test | 1 |
| `tree_mem_large_delta`† | on | large delta (state=d, 8 heads) | off | tree + large delta | 1 |
| `tree_mem_large` | on | large decayed additive | off | large-memory reference | 1 |
| `sliding_mem_large` | off | large decayed additive | window 256 | sliding/memory without tree | 1 |
| `sliding_tree_mem_large` | on | large decayed additive | window 256 | full hybrid reference | 1 |
| `sliding_tree_mem_large_delta`† | on | large delta | window 512/1024 | full delta hybrid | 1 |
| `gla_512` | — | GLA state | — | linear-attention/SSM peer | 2 |
| `transformer_768` | — | — | off | parameter-matched dense control (~190M) | 2 |
| `sliding_transformer` | — | — | window 256 | sliding-window dense control | 1 |

†Arms marked with a dagger are planned launcher/config variants to add before the final Stage-1 matrix; the existing launcher already covers the unmarked arms. The state-budget sweep crosses delta state size {64, 512, 1024} with sliding window {0, 512, 1024} around the tree+delta base, targeting the 22–39 MB state mix at 128K for the ~190M scale. Delta versions of the tree/sliding-large hybrids are included for the same reason. The transformer control is the primary yardstick: Stage 1 seeks combinations that can eclipse it, not just beat a weaker ablation.

### 5.4 Stage-1 test battery

Every Stage-1 run is evaluated on:

1. **Language-model validation NLL** at 1B tokens and **loss by position** in buckets (0–1, 1–4, 4–16, 16–64, 64–256, 256–512, 512–2048).
2. **Long-document streaming NLL** on Project Gutenberg books (11k–849k tokens) and code/markdown docs (25k–63k tokens), using chunked prefill and position-relative buckets, including contexts beyond `max_train_len` where feasible.
3. **Capability probes:** counting N=32/128/256, MQAR easy/hard, repeated-key overwrite, passkey/needle recall, and probe clipping sensitivity.
4. **Cost and efficiency:** training tok/s, step time, peak VRAM, parameter count, decode-state bytes at 2K/8K/128K (with compression ratio versus matched Transformer++ KV), and batch-1/batch-8 decode latency and tokens/s at context 2K/8K/32K using the persistent decoder; for looped arms, per-LI greedy acceptance and snapshot/restore latency.
5. **Stability and precision:** gradient norms, no non-finite losses, AMP fp32-master vs fp32 short checks, extreme-decay/repeated-key tests, and checkpoint/resume validation.

### 5.5 Decision rules

Stage 1 selects **Model A** only if a SODA candidate satisfies all of:

- **Quality:** validation NLL within ~0.02 nats of the parameter-matched dense Transformer++ at 1B tokens, or a clearly better cost-normalized tradeoff (NLL per training FLOP and per decode byte) at matched tokens. Ideally, it eclipses the transformer on the primary quality/long-context metrics.
- **Long-context value:** better long-document streaming NLL and/or longer-position buckets than the transformer control, without short-context regression.
- **Capabilities:** counting/MQAR/overwrite probes remain at least as good as the matched control where applicable.
- **Efficiency:** training wall time within an acceptable factor of the dense control (e.g. ≤1.3× at matched tokens), and decode state/latency compatible with the constant-state design. The selected state mix should remain roughly 100× smaller in 128K state than the matched transformer KV (or justify a heavier state budget with a clear quality gain) and sit near the knee of the quality-vs-state curve.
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

- **The synergies are hypotheses to test.** The components have clear complementary roles, but whether their combination eclipses a matched Transformer++ at 190M and 1B parameters is the central open question.
- **Looping and speculative decoding need empirical validation.** Weight tying reduces parameters, but optimization and draft-head acceptance must be measured; actual speculative tokens/s requires an early-exit decoder path.
- **Delta-rule sensitivity.** Overwrite semantics help repeated keys, but training can be sensitive to clipping, learning rate, and initialization; the count register protects exact counting but not recall.
- **Delta speed depends on implementation.** Vectorization removes per-token Python loops, but end-to-end training speed must be measured on the target Lambda GPU; the 1B budget assumes ~30% MFU.
- **Constant state helps long-context memory, not weight-read cost.** At very large parameter counts on a small inference GPU, weight bytes dominate per-token decode bandwidth; the architecture’s advantage is avoiding KV growth, not avoiding weight reads.
- **Data preparation.** The 20B-token shard (~40 GB) must be prepared and stored before the 1B runs.

---

## 7. Conclusion

SODA asks whether a tree, a compact delta-rule memory, exact additive counting, local sliding attention, and weight-tied draft heads can compose into a long-context language model that is cheaper and more memory-predictable than attention. The introduction traced the design as a sequence of responses to failure modes: convex merging cannot count, a tree needs content-addressable recall, additive memory interferes on repeated keys, a token loop makes delta training slow, and a growing KV cache makes long-context generation expensive. The method section turns those responses into concrete mechanisms, and the synergy section explains why they may reinforce one another — while keeping the tensions visible.

The next step is not another round of speculation but a direct test. **Stage 1 on Lambda will evaluate combinations of these approaches against a parameter-matched Transformer++** at roughly 190M parameters and 1B tokens, with matched evaluations for language-model loss, long-context streaming NLL, capability probes, and decoding efficiency. If a combination eclipses the transformer and survives the decision rules, it becomes Model A for the first 1B-parameter run, alongside a matched dense Transformer++ control as Model B, each trained on 20B tokens. If no combination passes, the stage stops and diagnoses rather than spending the scale-up budget.

---

## References and artifacts

- GTFormer (arXiv:2610.37524) and LimeTree (arXiv:2611.30934); clean-room specification and analysis in `gtformer_causal_implementation_spec.md` and `docs/fenwick_language_model.md`.
- Public repository: <https://github.com/rbf22/soda>
- Architecture notes: `docs/long_context_redesign.md`.
- Correctness tests: `tests/` (causality, decode/streaming parity, chunking, low precision, rollback, looping).
