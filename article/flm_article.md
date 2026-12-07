# The Fenwick Language Model — an explained write-up

*An accessible introduction to the work in this repository. No code was changed to
write this; it only describes what is already here. Figures are hand-drawn SVG files
in [`figures/`](figures/). Every number below comes from a logged file in
[`../results/`](../results/).*

---

## The one-paragraph version

Transformer language models are brilliant but expensive, because every token has to
compare itself with every other token — a cost that grows with the *square* of the
length. This project asks a simple question: **can a binary tree, plus a small
additive "memory", do the same job more cheaply?** The work found something genuinely
interesting. The tree design it started from uses a *safe* rule for combining two
branches that provably keeps values bounded — but that same safety rule makes it
**impossible to count**. Changing one line so the rule *adds* instead of *averaging*
restores counting for free, but costs the ability to pick out a detail from far back
in a long sequence. The rest of the project builds a memory based on Peter Fenwick's
1994 data structure: it gives **exact recall and exact counting in O(log N) time**, and
appending each new token while generating costs **O(1) on average** — like carrying a
binary counter, at most `log N` blocks are ever alive. A small language model built this
way is at least *not worse* than a Transformer on a toy dataset. The memory comes in
two layouts that build the same sum: they are **mathematically equivalent**, the plain
"global" one is **measurably faster**, and the Fenwick layout — the shipped default —
is **theoretical and never tested**. It is a research prototype with
clearly stated limits, not a finished model.

---

## 1. The setting: what a language model does, and why it gets expensive

A language model reads a sequence of **tokens** (words, or pieces of words, turned
into numbers) and predicts the next one. It is scored by **loss** (cross-entropy):
a lower number means the model was less surprised by what actually came next. A
closely related score is *perplexity*; for this article, just remember **lower is
better**.

The standard way a Transformer decides what to pay attention to is called
**attention**. To work out the representation of token number 700, it compares 700
against *every* token before it. Do that for all tokens and you get roughly
N × N comparisons. Double the sequence and you quadruple the work. That is the
**quadratic** in `O(N²)`.

![How work grows with sequence length](figures/fig01-cost-growth.svg)

*Figure 1. All three curves are pinned to the same value at N = 1024 so the shapes can
be compared. This is a schematic of the mathematical growth rates, not a measurement;
the measurements are in Figure 10.*

There is a long line of attempts to avoid the quadratic: sliding windows, linear
attention, state-space models like Mamba, and others. This project explores a
different corner of that space — **trees**.

---

## 2. The idea: let a tree do the mixing

Instead of letting token 700 talk to all 699 tokens directly, arrange the tokens as
the **leaves of a balanced binary tree**. Pair them up, combine each pair into a
parent, pair up the parents, and keep going until one **root** remains. This takes
only `log₂ N` levels: for 8192 tokens, 13 levels instead of 8192 rows.

Then run a second pass back down, handing each leaf a summary of everything that
came before it. The full recipe, per layer, is:

1. **Leaf shift** — let each token glance at its left neighbour.
2. **Bottom-up merge** — combine pairs up to the root.
3. **Top-down broadcast** — give every position a summary of its own prefix.
4. **Token update** — a small gated combination of the two.

![A balanced binary tree](figures/fig02-tree-merge.svg)

*Figure 2. Eight tokens become four parents, two grandparents, one root. The whole
structure has 2N − 1 nodes, so memory also grows linearly rather than quadratically.*

Two design choices appear in Figure 2 as "Rule A" and "Rule B", and almost the whole
story of this project lives in the difference between them.

---

## 3. Rule A: the safe merge, and the paper it came from

The design comes from a paper called **GTFormer** (arXiv:2610.37524), analysed in
[`../gtformer_causal_implementation_spec.md`](../gtformer_causal_implementation_spec.md).
Its merge rule is a **convex combination**:

```
parent = a · left + (1 - a) · right        where a is between 0 and 1
```

The weight `a` is not fixed — a small learned network picks it separately for every
channel of every pair — but it is always a value between 0 and 1.

That gives a lovely guarantee, stated as *Proposition 1* in the paper: **the root
stays inside the range of its leaves**. If every leaf value lies between −3 and +3,
so does the root, no matter how many levels you stack. Numbers cannot explode up the
tree. Stability for free.

Here is the other side of that guarantee, which is this project's central finding
([`../docs/fenwick_language_model.md`](../docs/fenwick_language_model.md)).

![Why a convex merge cannot count](figures/fig03-convex-no-count.svg)

*Figure 3. Left: a convex parent always lies between its children. Right: repeat that
to the root and the root is only ever a weighted **average** of the leaves — a share,
never a total.*

If the root is a weighted average of all the leaves with weights that sum to 1, then
it can only encode a **proportion**. For a counting task, "how many marked tokens are
there?", the model can recover the number only by secretly using the sequence length:
*proportion × N = count*. Train it always at one fixed length and it learns that
shortcut perfectly. Show it a longer sequence and the same proportion means something
else entirely.

A second reading of the original papers showed the benchmark never exposed this. GTFormer's
eight tasks are all **selection** tasks — find the right item, follow a pointer, route
a value. Its language-model follow-up **LimeTree** (arXiv:2611.30934) still uses
discrete selection. **Neither paper ever asks the model to count or sum.** So the
limitation was open, not settled.

---

## 4. The counting experiment

Counting is measured with a small **sequence classifier**: it reads a whole sequence
of tokens, a mixture of "filler" and "signal" tokens, and must output how many signals
there were. There are four possible answers, so a model guessing at random scores
about **0.25**. This is *not* a language model — it is a cheap, fast probe designed to
stress one specific ability.

The probe compares:

- **convex** — Rule A as published;
- **sum** — Rule B, `parent = left + g · right` with `g` also between 0 and 1.

Rule B uses the *same* single `[2d → d]` projection and the same number of tree nodes.
**Identical parameter count, identical arithmetic cost.** The only change is that the
parent adds instead of averaging.

![Counting accuracy](figures/fig04-counting-bars.svg)

*Figure 4. From [`results/counting_ablation.json`](../results/counting_ablation.json).
Classifier, 2 layers, one random seed. "Cycled" means the training length varied during
training, so the model cannot memorise a single length.*

Three things to notice:

- The convex merge scores **1.00 at the length it trained on** and then falls to
  chance. It is not broken — it has simply learned the length shortcut, exactly as
  Figure 3 predicts.
- The additive merge scores **1.00 at every length** it was tested at.
- It only works if the model is **wide enough** (width 128, not 64) and the training
  length **varies**. Extra layers (4 instead of 2) did not help. This matters: it means
  the result is about the merge rule, not about brute-forcing with a bigger model.

Broader tests ([`../results/extended_counting.json`](../results/extended_counting.json),
three merge types, three lengths) give:

| task | convex | additive sum |
|---|---|---|
| count, multiple token types (N = 64 / 256 / 1024) | 0.38 / 0.29 / 0.28 | **1.00 / 0.97 / 0.72** |
| add up values 0–7 (N = 64 / 256 / 1024) | **0.55 / 0.52 / 0.51** | 0.40 / 0.38 / 0.36 |

So: **addition fixes counting, but not arbitrary arithmetic.** The claim in this
repository is deliberately narrow — *counting*, not "sums anything".

---

## 5. The price: you cannot have both for free

If addition were strictly better, this would be a one-line fix and a boring story. It
is not. The same probe was used to test **selection**: put one special token in a long
sequence and ask the model to identify it.

![Selection at long lengths](figures/fig05-selection-tradeoff.svg)

*Figure 5. From [`results/selection_length.json`](../results/selection_length.json),
seed 0. The convex merge holds roughly 0.75 all the way to 8192; the additive merge
falls to 0.26.*

| merge rule | N=1024 | N=2048 | N=4096 | N=8192 |
|---|---|---|---|---|
| convex (Rule A) | **1.00** | **0.76** | **0.74** | **0.76** |
| additive sum (Rule B) | 0.85 | 0.51 | 0.32 | 0.26 |
| tanh compromise (LimeTree) | 1.00 | 0.58 | 0.51 | 0.51 |

An unbounded total keeps growing and swamps the one detail you were looking for.
A bounded average never swamps anything, but never accumulates either.

The honest summary: **sum wins counting, convex wins long-range selection, tanh sits
in the middle.** A three-seed repeat of just the sum row (in
[`../results/normalized_sum_selection.json`](../results/normalized_sum_selection.json))
gave 0.85 → 0.26 (seed 0), 0.49 → 0.38 (seed 1) and 0.68 → 0.47 (seed 2): same
direction, noticeably noisier. This is why the recommended 1-billion-parameter design
in [`../docs/fenwick_language_model.md`](../docs/fenwick_language_model.md) says **compare convex, sum, tanh and a
hybrid**, rather than locking in one rule.

The proposed next step is a **hybrid**: keep a convex channel for routing and add an
additive channel for counting. That mirrors what modern efficient language models do
when they pair attention with a recurrence.

---

## 6. Fenwick trees in plain English

Everything so far used a generic tree. The project's name comes from a much more
specific structure: **Peter Fenwick's binary indexed tree**, published in 1994 to keep
track of cumulative frequency tables for data compression. Its original job was,
literally, **counting**.

The rule is `lowbit(i) = i & (−i)` — in plain words, "the size of the largest block
that ends at position i". That means every position has a block of a size that is a
power of two, and **any run from the start can be covered by a few such blocks**.

![Fenwick prefix decomposition](figures/fig06-fenwick-prefix.svg)

*Figure 6. Reading a prefix with three block lookups instead of adding thirteen numbers;
appending the next token is O(1) on average.*

Two properties this project leans on:

- **O(log N) to read a prefix, and O(1) on average to append the next token.**
  Appending is like incrementing a binary counter: a new token writes one block, and a
  block "carries" (merges with its neighbour) only when its slot is full. Most appends
  therefore touch a single block, and the rare full carry touches up to `log N` — so the
  **average cost per appended token is constant**, while the live memory never exceeds
  `log N` blocks however long the sequence gets. This decode path is **shared by both
  memory modes** from §7: the mode flag only ever changes the *training-time* forward
  pass, never how generation appends.
- **The order of combination can be fixed.** Fenwick's blocks are disjoint and aligned,
  so the partial sums can be combined in a chosen order and the result is always the
  same. That is what lets the *same* structure serve training (the whole sequence at
  once) and generation (one token at a time) — §7 explains why the two agree, and it is
  algebra rather than testing.

There is one honest caveat worth flagging early: the tree's merge rule is *not*
mathematically associative (`(a+b)+c` would differ from `(a+(b+c))` because of the
normalisation step). The project does **not** claim to have proven otherwise. It fixes
the order of combination and then tests that parallel and sequential computation agree
to within floating-point tolerance. The *memory* described next, by contrast, really is
associative.

---

## 7. The second half: a memory that is only addition

The tree handles routing. For genuine recall the project adds a second component: a
**matrix-valued associative memory**, written `mem`.

For every token the model computes three vectors: a **key** `k`, a **value** `v`, and
a **query** `q`. The memory is

```
M = (key 1 ⊗ value 1) + (key 2 ⊗ value 2) + ...      over tokens strictly before now
readout = q-transpose · M
```

where `⊗` is the *outer product*, which builds a small matrix from two vectors. You
can read `M` as a clipboard: each arriving token writes a little patch onto it, and
`q` later scrapes off exactly the patch it cares about.

![The associative memory](figures/fig07-associative-memory.svg)

*Figure 7. `src/gtcausal/associative_memory.py`. Addition of matrices is associative
and commutative, so this is the one part of the model with a genuine algebraic
guarantee — unlike the tree merge, which is tested rather than proved.*

Two layouts are available, and they compute the same sum:

| mode | how the *training* forward builds the sum | prefill work | state while decoding |
|---|---|---|---|
| `"fenwick"` (the shipped default) | hierarchical Fenwick blocks | O(N log N) | **O(log N)** |
| `"global"` | one running cumulative sum | O(N) | **O(log N)** |

Read the last column carefully: it is the **same for both modes**, because the mode
flag only chooses how the *training* forward pass (which sees the whole sequence at
once) builds its prefix sums. **Token-by-token generation uses the same Fenwick-block
decode stack either way** — O(log N) live blocks and O(1) amortised per appended token,
exactly the properties from §6. Switching modes never changes what inference costs or
what it has to store.

The two layouts are **mathematically equivalent**: the memory state after token *t* is
the exclusive sum of the leaves before *t*, and both layouts compute exactly that sum,
so they agree as matrices (up to floating-point rounding — the additions happen in a
different order). The Fenwick forward is therefore **theoretical** — sound on paper,
**never tested**.

Measured, the choice is one-sided. In a logged head-to-head run — same data, same seed,
same 600 steps, same architecture, only `associative_mem_mode` differing — the two
reached the same validation loss (6.76366 for `fenwick`, 6.76366 for `global`,
differing only beyond the sixth decimal), while `global` finished in **354.9 s** against
**422.1 s** for `fenwick`: about **1.2× faster** end to end
([`../results/smoke_gt_assoc_fenwick/summary.json`](../results/smoke_gt_assoc_fenwick/summary.json),
[`../results/smoke_gt_assoc_global/summary.json`](../results/smoke_gt_assoc_global/summary.json)).
On the MQAR probe below, `global` also scores slightly higher (0.82 versus 0.79 at
8 pairs). The repository's `REPORT.md` additionally claims ≈3.3× (CPU) and ≈11× (Apple
MPS) speedups at N = 4096, but those come from an unlogged scratch benchmark, so they
are not counted here — every other number in this article points at a file in
[`../results/`](../results/).

So why does the code ship with `fenwick` as the default? Not for inference — both modes
decode identically. It is simply the configuration the repository was written around;
the logged evidence above favours `global` for the training forward pass, and switching
is a one-line config change with no retraining, since the mode is configuration only
and is not saved in checkpoints.

Two optional extras are implemented and tested but **turned off by default because
the evidence is not there yet**:

- **`z`, the normaliser** — a second running sum of keys, so recall becomes
  `q·M / clamp(q·z, min=1e-6)`, a *fraction* rather than a total. Good for counting,
  but it hurts recall when keys are signed.
- **`c`, the count register** — a separate accumulator. In its simplest form it adds
  `1` for every real token and `0` for padding, so after `t` tokens it holds **exactly
  `t`**: an integer count, provable by construction. It can also be fed through
  `log1p` or a saturating `c/(1+c)` so the readout stays bounded. It is *not* an
  inverse-count.

### The one clear capability win

**MQAR** ("multi-query associative recall") scatters key/value pairs through a
sequence and asks the model to retrieve them later. It is the sharpest test here of
"can you remember something specific?"

![MQAR recall](figures/fig08-mqar-bars.svg)

*Figure 8. From [`results/associative_memory_probe.json`](../results/associative_memory_probe.json),
seed 0, single run each.*

The tree alone collapses on 8 pairs (0.45), as does the plain Transformer in this
setup (0.43). Adding the memory lifts it to **0.79** (Fenwick layout) and **0.82**
(global layout). Repeating over three seeds for the harder case gave:

- Fenwick memory: **0.898 ± 0.095**
- Global memory: **0.937 ± 0.089**
- tree control: 0.454, Transformer control: 0.434 (seed 0)

Both layouts compute the same sum (§7), so the difference between them is layout noise
rather than a different capability — and if anything the global layout edges ahead,
which is the same direction as the speed result in §7.

A larger benchmark points the same way: a 4-seed suite on two NVIDIA T4 GPUs (5000
steps, context 1024, width 128, four layers, global layout), logged in
[`../results/flm_suite.json`](../results/flm_suite.json), gives MQAR-8 recall of
**0.976** for the memory model (**0.996** with local attention attached) against
**0.566** for the tree alone and **0.271** for the Transformer — with counting at
1.00 / 1.00 / 0.99 for the memory model. Still a small model, but four seeds and 5000
steps rather than one seed and a few hundred.

This is the strongest single result in the repository. Its limits are stated plainly:
the controls are single-seed, one related selection probe stayed inconclusive because
the Transformer failed its own sanity ceiling, and a separate reduced multi-seed
rerun of the memory model came out much weaker (0.63 ± 0.32), which is logged rather
than hidden in [`../results/product_memory_mem_mqar_multiseed_reduced.json`](../results/product_memory_mem_mqar_multiseed_reduced.json).

---

## 8. Does it work as an actual language model?

Yes — at small scale, and with no measurable gain yet. The comparison trains three
models on the same data for the same number of steps, differing mainly in architecture:

![Language modelling loss](figures/fig09-lm-loss.svg)

*Figure 9. From [`results/seed_sweep_summary.json`](../results/seed_sweep_summary.json):
3 seeds, 600 steps, context 256, width 96, 2 layers, on an Apple M2.*

Two things to be careful about when reading that figure:

- The tree model here has **5.92M parameters** versus **5.12M** for both baselines
  (~16% more), and it uses the *convex* merge (the `A` configuration), not the additive
  one. So this is a "does the tree survive contact with real text" check, not a
  head-to-head of the final design.
- The gap (0.044) is **smaller than the tree model's own standard deviation (0.048)**.
  Calling this "better than a Transformer" would be reading noise as signal.

Separately, single-seed runs of the configuration used in that head-to-head (additive `sum_rmsnorm`
merge + the Fenwick memory) scored **6.764** (the `fenwick` arm of the head-to-head in
§7) versus **6.792** for the same tree
without memory — a small improvement in the right direction, but one seed, so not a
claim.

On speed, the picture is much clearer:

![Measured scaling slope](figures/fig10-efficiency-slope.svg)

*Figure 10. From [`results/efficiency_largeT_slopes.json`](../results/efficiency_largeT_slopes.json),
slopes fitted at T ≥ 1024, Apple M2, 3 timed repeats.*

A slope of 2.0 means doubling the length quadruples the time; a slope of 1.0 means it
merely doubles it. The tree model measures **1.02 ± 0.04**, essentially linear;
full attention measures **1.73 ± 0.35**, heading toward quadratic. An earlier,
all-range version of this measurement gave 0.93 versus 1.62 and was explicitly
superseded because fixed overhead distorted it — the correction is recorded in
[`../docs/fenwick_language_model.md`](../docs/fenwick_language_model.md).

### Correctness

The most solid result is unglamorous: **222 tests pass** (`PYTHONPATH=src python3 -m
pytest -q`, re-run while writing this — 222 passed in 20.65 s). They cover, among
other things:

- **causality** — no output may depend on future tokens;
- **decode equivalence** — generating one token at a time agrees with processing the
  whole sequence at once, to within 1e-4;
- the Fenwick block decomposition that makes the decode stack O(log N) — exhaustively
  for every position up to 4096 (and to 65536 in the slow suite), plus padding
  invariance at lengths like 2^k ± 1;
- the convex-hull property for Rule A, and a test that Rule B **violates** it (locking
  in the intended semantics);
- gradients (`gradcheck` in float64), fp16/bf16, batch independence, determinism,
  24-layer activation norms, checkpoint/optimizer/RNG resume.

---

## 9. The whole model

![Architecture](figures/fig11-architecture.svg)

*Figure 11. The configuration run in the smokes/suite, from [`../docs/fenwick_language_model.md`](../docs/fenwick_language_model.md). Note: the merge form was not selected for scale-up — it is the inherited run default; the scaling decision taken was the `mem` arm, and the merge choice for the 1B design remains an open comparison (see [`../docs/fenwick_language_model.md`](../docs/fenwick_language_model.md)).*

Assembled, the **Fenwick Language Model (FLM)** is:

> a `sum_rmsnorm` causal Fenwick tree (routing + counting)
> + a matrix-valued Fenwick associative memory (exact recall)
> + optional count register `c`
> + optional 64-token local attention

with defaults `gate_form="sum_rmsnorm"`, `associative_mem_mode="fenwick"` (the shipped
default — though §7 shows `global` computes the same sums faster), memory
state width 16, memory normalisation and count register **off**, and a proposed
billion-parameter scale-up (`d = 1024`, 24 layers, ~983M parameters) described in
[`../docs/fenwick_language_model.md`](../docs/fenwick_language_model.md) that has **not been run** — the laptop
cannot do it, and the logged GPU runs so far are small (the 4-seed suite in §7). A
staged first step, a ~150–200M model that fits the available GPUs, is proposed in
[**`scaling_proposal.md`**](scaling_proposal.md).

---

## 10. What is claimed, and what is not

**Supported by proof or by tests**

- The Fenwick **decode** stack — O(log N) live blocks, O(1) amortised append — plus the
  block decomposition behind it, tested exhaustively for every position up to 4096
  (65536 in the slow suite).
- The memory's state is a genuine commutative monoid: order of addition does not
  matter, so the training forward and token-by-token decoding are *guaranteed* to
  compute the same sum — this one follows from the algebra, not from testing.
- In "unit" mode the count register returns the exact integer token count.
- The convex merge stays in the hull; the additive merge does not.

**Deliberately not claimed about the memory layouts**

- The Fenwick **forward** path — the layout used by the training-time pass — is
  **theoretical**: its equivalence to the `global` layout is a mathematical argument
  (§7), and it has **never been tested**. The one logged comparison has
  `global` faster at the same validation loss (§7). What *is* tested and O(log N) is
  the decode stack, which both modes share.

**Supported by measurement (small scale, mostly one machine)**

- Convex cannot count beyond a fixed length; additive can, at equal cost.
- Additive loses long-range selection; convex keeps it; tanh is between them.
- MQAR recall improves substantially with the memory attached (4-seed T4 suite: 0.976
  versus 0.566 for the tree at 8 pairs — `results/flm_suite.json`).
- Scaling slope near-linear versus near-quadratic, on an Apple M2.
- A tiny language model ties its baselines.

**Explicitly not claimed** (from [`../REPORT.md`](../REPORT.md) §7 and
[`../docs/fenwick_language_model.md`](../docs/fenwick_language_model.md) §6)

- No billion-parameter run, no GPU run, no state-of-the-art perplexity.
- No demonstrated long-context *language modelling* advantage — the loss-by-position
  curve is flat, and a window-128 control is just as flat and slightly better.
- The count register `c` is provable but **not** robustly shown to help after training.
- "Arbitrary summation" is not restored — only counting.
- The memory's matrix grows like O(N) in magnitude; only the *readout* is bounded.
- Scratch runs by the author are labelled **underpowered** and, where they conflict
  with the logged runs, the logged runs win.

---

## 11. Reproducing this

```bash
cd <this repo>
PYTHONPATH=src python3 -m pytest -q      # expect: 222 passed in ~21s
```

Useful entry points:

| I want to… | look at |
|---|---|
| understand the merge rules | `src/gtcausal/tree.py` (`MergeA`, `MergeSumRMSNorm`) |
| understand the memory | `src/gtcausal/associative_memory.py` |
| see all the settings | `src/gtcausal/config.py` |
| rerun a probe | `scripts/probe_*.py`, `scripts/bench_efficiency.py` |
| find a raw number | `results/*.json` (every figure here points at one) |
| read the project's own summary | `REPORT.md`, `docs/fenwick_language_model.md` |

Provenance worth knowing: this is a **clean-room** implementation. The upstream
GTFormer code is AGPL-3.0 with a separate commercial licence and was deliberately not
copied; the design was reconstructed from
[`../gtformer_causal_implementation_spec.md`](../gtformer_causal_implementation_spec.md).
The original paper's code and manuscript were partly machine-generated and contain
internal inconsistencies, which are listed in §1.3 of that spec — every number taken
from it is treated as a claim to verify.

---

## 12. Glossary for first-time readers

| term | meaning |
|---|---|
| **token** | a word or word-piece, represented as an integer id |
| **loss** | how surprised the model was; lower is better |
| **accuracy** | fraction of test examples answered correctly; compare with *chance* |
| **causal** | may only look at tokens to the left; needed to write text left-to-right |
| **O(N²)** | work grows with N squared (attention); **O(log N)** grows with the number of bits in N (reading a prefix, the live decode stack) |
| **O(1) amortised** | most steps cost one unit of work and the rare step costs more, but the *average* per step is constant — how the memory appends a new token |
| **convex combination** | a weighted average whose weights are all positive and add up to 1 |
| **convex hull** | the range between the smallest and largest leaf — the parent can never escape it |
| **monoid** | a set with an associative `+` and an identity element (like ordinary addition) |
| **associative** | grouping does not matter: `(a+b)+c = a+(b+c)` |
| **outer product** `k ⊗ v` | building a matrix from two vectors; the "patch" a token writes to memory |
| **perplexity** | exponent of loss; same ordering, easier to compare with older papers |
| **seed** | the starting randomness; repeating with several seeds shows whether a result is luck |
| **chance level** | the score a model gets by guessing randomly (0.25 in the 4-class counting probe) |

---

*Figures: [`figures/`](figures/) — SVG, hand-drawn, no chart library required.
Article written 2026-12-01, revised 2026-12-02; the code was not modified.*
