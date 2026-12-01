# The convex merge is a bug, not a feature — and the fix is free

**SODA technical note · 2026-11-29**  
Code, tests, and run logs: https://github.com/rbf22/soda

## TL;DR

GTFormer's Proposition 1 proves that a convex tree merge keeps the root inside the
convex hull of its leaves. The paper presents this as an unalloyed virtue (norm stability
across arbitrary depth). We show the other side: **the same constraint makes the tree a
selection/mean primitive, not a counting/summation primitive.**

An **additive merge** (`parent = left + g·right`, `g ∈ (0,1)`) restores counting at
**zero extra FLOPs or parameters** relative to the convex merge. But it is not a free
lunch: the additive merge loses length-robust selection at 2k–8k. The honest result is a
**trade-off**, not a single winner — and it motivates a hybrid.

## 1. What Proposition 1 actually buys

For a convex merge, every parent coordinate is a convex combination of its children.
By induction, the root is

`h_root = Σ_i w_i · u_i`, with `w_i > 0` and `Σ_i w_i = 1`.

This bounds the root by the leaf min/max (the paper's Prop. 1) and prevents norm
explosion at depth. It also means the root can only represent a **normalized aggregate**
— a mean/distribution, not an unnormalized sum.

A count `K` is encoded only through its proportion `K/N`. At a fixed training length
`N`, a model can learn `K/N → K`; at a new length, the same proportion maps to a different
count. This is exactly the failure we observe.

## 2. Evidence that the benchmark never tested it

We read the full text of GTFormer (arXiv:2610.37524) and its LM follow-up LimeTree
(arXiv:2611.30934):

- GTFormer's eight tasks are discrete-state selection/routing tasks (override,
  KV, pointer, FSM, scope, RAG, XML, decoys). **None counts or sums.**
- LimeTree's KV task uses three keys × four values — still discrete selection, not
  cardinality.
- Both papers frame the convex hull as a stability virtue and never acknowledge the
  cardinality limitation.

So the question was open, not resolved.

## 3. The experiment

We built a clean-room causal tree-mixer and a sequence-classifier stress harness
(`src/synthetic_stress/`), then tested selection, counting, multi-type counting, and
varied-range summation.

**Counting (classifier, d_model=128 / 2L, seeded):**

| training | N32 | N128 | N256 |
|---|---|---|---|
| convex, fixed-N | 1.00 | 0.25 | 0.26 |
| **sum, cycled-N** | **1.00** | **1.00** | **1.00** |

The factor ablation matters: at d_model=64, cycled-N is insufficient (0.72 at N32,
~0.28 at N128/256). At d_model=128, **width + curriculum** suffice and 2 layers are
enough in this probe; 4 layers did not improve the result. A d=256/4L point under the
same seeded protocol is pending. Fixed-N lets every model learn the K/N shortcut.
**Replication note:** these are seed-0 runs; multi-seed replication is in progress.

**Multi-type counting (sum vs convex, N=64/256/1024):**

| merge | N64 | N256 | N1024 |
|---|---|---|---|
| convex | 0.38 | 0.29 | 0.28 |
| **sum** | **0.999** | **0.972** | **0.715** |

The additive merge restores counting for multiple token types, not just one marker.

## 4. The fix is free — but it has a cost

The additive merge is `parent = left + g·right` instead of `α·left + (1−α)·right`.
It uses the **same single `[2d→d]` projection** and the same number of tree nodes:
**identical FLOPs and parameters.** It is also stable at depth in our tests (24-layer
activation norms, fp16/bf16, finite gradients).

But selection at long context exposes the trade-off:

| merge | N1024 | N2048 | N4096 | N8192 |
|---|---|---|---|---|
| convex | 1.00 | 0.76 | 0.74 | **0.76** |
| sum | 0.85 | 0.51 | 0.32 | **0.26** |
| tanh (LimeTree) | 0.999 | 0.58 | 0.51 | 0.51 |

**Sum wins counting; convex wins long-range selection.** Tanh is the compromise.
The unbounded additive aggregate is exactly what hurts routing at long N.

## 5. What we do *not* claim

- **Not arbitrary summation.** On varied-range sums (values 0–7), convex (0.55/0.52/0.51)
  beats sum (0.40/0.38/0.36). The defensible claim is *counting*, not all aggregation.
- **Not a demonstrated long-context LM advantage.** At ctx=512, GT's loss-by-position is
  flat, but the local-only window-128 control is equally flat and slightly better at
  long positions. At loss ~6.8 this probe lacks sensitivity; it cannot discriminate
  until the model is better trained or a synthetic long-range task is used.
- **Not SOTA perplexity.** The small-scale LM ties Transformer++ in a single-seed smoke;
  a multi-seed sweep is in progress, and a real quality claim needs the GPU run.

## 6. The principled next step

A **hybrid**: keep a convex channel for length-robust routing and add an additive channel
for counting. This is the same "hybrid attention + recurrence" pattern used by modern
sub-quadratic LMs, but with the tree providing the routing substrate. The 1B run should
compare convex, sum, tanh, and hybrid — not lock the backbone to pure sum.

## 7. MQAR training-length finding (new)

A subtle but important finding: **MQAR fails when trained at longer lengths without
a curriculum.** Training at L=10 (4 pairs) gives 0.999 at L=10 and 0.801–0.942 at
L=18 (length generalization). Training at L=16 (7 pairs) gives ~0.26 (chance)
at both L=10 and L=18.

This is a **training difficulty**, not an architecture bug. The model needs to learn
the basic memory mechanism (key matching, value retrieval) at short lengths first,
then generalize. With more pairs (L=16), the interference between non-orthogonal
keys makes the training signal too weak to learn from scratch.

**Fix:** train at L=10 (4 pairs) first, evaluate at L=10 and L=18. This matches
the repo's own `probe_associative_memory.py` protocol.

**Implication for FLM:** the memory *can* do exact recall (proven by tests and
short-length training), but scaling to long contexts requires curriculum learning
(short→long) and possibly larger `d_state`. The `c=1` count register is unaffected
(counting is a simpler task).

## Reproducibility

- **152/152 tests pass**, parametrized over convex/sum/tanh: causality, decode equivalence,
  bf16/fp16, long-T decode, gradcheck, activation norms, checkpoint/optimizer/RNG resume.
- Every number above is in `results/` with a corresponding script.
- Public repo: https://github.com/rbf22/soda
