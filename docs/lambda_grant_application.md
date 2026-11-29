# Lambda Research Grant application — SODA

**How to use this:** the Typeform fields are unnamed from the outside, but map to the
sections below. The §1 "Project summary" is the long-answer field; the rest are
supporting text for the other fields (plan, budget, impact, prior work, links).

---

## 0. Applicant

- **Name / email:** [your name] / [your email]
- **Affiliation:** Independent researcher (unaffiliated)
- **Project status:** personal research program, results to be published online and shared publicly
- **Link to work:** [github.com/<you>/soda] — clean-room code + all run logs already public

---

## 1. Project summary (the long-answer field)

I am testing whether **tree message passing can replace attention** in a language
model, and I have already found — and fixed — a flaw in the idea that the literature
has missed.

Most efficient-attention alternatives (SSMs, linear attention, GNNs) trade away exact
recall or length generalization. A recent line of work (GTFormer, arXiv:2610.37524, and
its LM follow-up LimeTree, arXiv:2611.30934) proposes a hierarchical binary-tree
"tree-mixer" with a convex merge, claimed to extrapolate 8192× and scale in O(N). I built
the architecture clean-room, proved it correct (15/15 causality and decode-equivalence
tests), and — running everything so far on a **single M2 laptop with no GPU** — showed it
matches Transformer++ perplexity at small scale and scales O(T·log T) vs O(T²).

The novel part: the convex merge that the papers present as a *virtue* (Proposition 1,
"root lies in the convex hull") is actually a **hidden flaw** — a convex combination can
route and select tokens length-robustly, but it **cannot count or sum**, because it
normalizes everything into a proportion. Neither paper ever tests this; I did, and it
fails. I then found the fix — make the merge **additive instead of convex**, which is
**free** (same FLOPs) — and confirmed it restores full counting with no perplexity cost
and no stability loss.

Everything up to this point is done and reproducible on a laptop. The one experiment I
cannot run there is the decisive one: **does the fix hold at 1B parameters?** That is
what this grant funds.

This is a personal project; I will publish the full results, code, configs, and run logs
openly (the repository is already public), with no institutional gate.

---

## 2. Background & why it matters

- Self-attention's O(N²) cost is the dominant barrier to long-context and compute-efficient
  language modeling. Sub-quadratic alternatives exist but are known to fail on exact recall
  (KV retrieval) and length extrapolation.
- The tree-mixer is a promising candidate: O(N·log N) compute, O(N) memory, and — per the
  papers — exceptional length extrapolation. But its central design choice (a *convex*
  merge) was never stress-tested for computation, only for stability.
- I established that the convex merge is a **selection-only** primitive (it can't count/sum),
  and that the **additive merge** fixes this at zero extra cost. This is a concrete,
  falsifiable, and — so far — novel finding about a published architecture.

## 3. What's already done (proof this is a real, de-risked project)

All on a single M2 Mac (MPS), no GPU, already in the public repo:

1. **Correct causal model** — clean-room tree-mixer, 15/15 unit tests (causality, decode
   equivalence, Fenwick decomposition).
2. **Small-scale LM parity** — ties Transformer++ perplexity at 6M params (6.463 vs 6.470).
3. **Efficiency scaling** — O(T·log T) vs O(T²); 2.9× faster at T=2048, ~45× at T=4096;
   the only model that doesn't OOM at T=8192.
4. **The novel finding** — the convex merge can't count; validated against the full text of
   both papers (neither tests cardinality).
5. **The fix** — the additive merge restores counting for free; stable at depth; perplexity-neutral.
6. **The 1B design** — config + launch script ready, verified to build and train at 983M
   params with finite gradients (depth 24).

## 4. The hypothesis this grant tests

**At 1B parameters and matched baselines, the additive-merge tree-mixer matches
Transformer++ perplexity while retaining its counting ability and O(N·log N) scaling.**
If true, it's a viable, cheaper long-context backbone. If the perplexity-parity breaks at
scale, that's an equally valuable negative result, and I'll report it as such.

## 5. Research plan

1. **Tier A/B scaling curve** (20M → 125M params, 3 seeds): confirm the additive merge
   keeps perplexity-parity with matched Transformer++/sliding-window baselines.
2. **1B run** (~983M params, ~20B tokens, ctx 2048, bf16): the decisive test.
3. **Ablations** (the §7.5 set narrowed to the real lever): merge type (convex/sum/tanh),
   readout width, depth-vs-width.
4. **Capability evals**: MQAR/passkey recall, long-context loss-by-position — the tree's
   actual value proposition.

## 6. Compute budget ($5,000 → Lambda H100/A100 credits)

| Item | GPU-hours (H100) | Cost (~$3.99/hr) |
|---|---|---|
| Tier A + B scaling (3 seeds) + baselines | ~60 | ~$240 |
| **1B run (~20B tokens)** | ~130–220 | ~$520–880 |
| Ablations (merge/readout/depth) | ~100 | ~$400 |
| Recall + long-context evals | ~40 | ~$160 |
| Iteration / debugging / contingency | ~150 | ~$600 |
| **Total** | ~480–570 | **~$2,000–2,300** |

(Estimates assume bf16 at ~30–50% MFU; H100 ~$3.99/GPU-hr. The $5,000 headroom covers
extra seeds, a longer 1B run, or a 2–3B checkpoint if the scaling curve looks clean.)

## 7. Expected impact & open-science commitment

- **A concrete, falsifiable result about a published architecture** — whether the
  "convex merge" flaw and its free additive fix hold at scale — useful to anyone working on
  sub-quadratic or graph-based sequence models.
- **Open release**: full code (already public), configs, run logs, and trained checkpoints
  will be published; the final write-up will be posted online and shared publicly, with no
  paywall or institutional gate.
- **Reproducibility**: every number will come from a logged run; the project is organized
  so the whole pipeline (data → train → eval) can be re-run by anyone with the credits.

---

## Short answers (for individual Typeform fields)

- **Project title:** SODA — testing a tree-mixer as an attention replacement, and fixing its
  hidden "convex merge can't count" flaw at 1B scale.
- **Research area:** efficient / sub-quadratic sequence modeling; architecture evaluation.
- **GPU type needed:** H100 (or A100 80GB); bf16, single-node.
- **Timeline:** 4–8 weeks from credit activation.
- **Will results be public?** Yes — code, configs, logs, and checkpoints published openly;
  a written report posted online.
