# Upstream audit (clean-room note)

**Decision (§11.2):** clean-room implementation only. The upstream repo
(`github.com/emfink/GTFormer`) was **not** vendored or read — the URL returned
HTTP 404 at the time of this work, and the spec's rule 3 requires that the causal
model be implemented from the spec document, not copied from AGPL-3.0 code. Phase 0
is therefore a clean-room *re-implementation of the paper's described architecture*
rather than a byte-for-byte reproduction.

Because the upstream `GTFormer_full_test_suite.py` was not read, the §3.2 audit
checklist items (which contraction gate the code uses, whether the expander gate
stays closed, how `π_d` is generated, where the auxiliary labels come from, the
4 GB cap, non-power-of-two padding, baseline convergence) **cannot be answered
from source**. They are marked OPEN below and would require reading/vendoring the
upstream repo (which needs the correct URL from the user).

## Paper inconsistencies to treat as claims, not facts (§1.3)

| # | Inconsistency |
|---|---|
| 1 | Two different contraction gates (Eqs. 5–6 vs 7–8); Eqs. 9–10 repeat 5–6. |
| 2 | Intro says 98.1% ± 0.2%; Results say 98.1 ± 3%; per-task tables show stds up to ±40%. |
| 3 | Table 2 lists top-down ✓ for NoExpander; the Discussion says it is "strictly bottom-up". |
| 4 | Section 3 says GPU memory "explicitly capped at 4 GB", but results report 22.1 GB. |
| 5 | Text says NoExpander 0.88 ms/seq at N=4,096 (RoPE 5.58 ms); the latency table lists 1.12 ms (RoPE 2.59 ms). The latency table is captioned "training times". |
| 6 | Memory table non-monotonic around N=65,536/131,072 (1.4 GB → 725 MB → 1.4 GB). |
| 7 | Accuracy values at large N are multiples of 1.25% → only ~80 eval examples per point (inferred). |
| 8 | Wrong arXiv ID `2610.37624` in some auto-generated digests; correct ID `2610.37524`. |

## OPEN audit items (need upstream source)

- [ ] Which contraction gate (Form A vs B) does the shipped code actually use?
- [ ] Is the expander gate still ≈closed after training?
- [ ] Does the NoExpander model use the top-down readout? (Table 2 vs Discussion conflict.)
- [ ] How is the random permutation `π_d` generated for N never seen in training?
- [ ] Where do auxiliary variable/pointer/slot labels come from; used for every task?
- [ ] Number of test examples per (task, N, seed)? Latency/memory per sequence or batch?
- [ ] Is the 4 GB memory cap actually applied?
- [ ] How are non-power-of-two lengths padded?
- [ ] Are the Transformer baselines trained to convergence?

## What Phase 0 actually tested (clean-room)

A clean-room GTFormer-style **sequence classifier** (binary tree contraction with a
convex merge, root → MLP readout) vs a non-convex (`concat_mlp`) tree and a
2-layer bidirectional Transformer, on four synthetic tasks (`select`, `select_d`,
`count`, `sum`, `majority`). Results in `results/synthetic_stress.json` and
`REPORT.md` §2.
