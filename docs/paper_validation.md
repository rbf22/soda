# Paper validation (GTFormer + LimeTree)

Fetched and read the full text of both papers on 2026-11-28. Claims are validated
against arXiv full-text HTML, not the user's summary.

## GTFormer (arXiv:2610.37524v1, Fink, 27 Oct 2026) — VALIDATED

- **Prop. 1 (Eq. 11)** confirmed: with the expander gate closed, the root lies
  strictly in the channel-wise convex hull of the leaves (`min_i u_i,c ≤ h_root,c ≤
  max_i u_i,c`), by induction since each `g ∈ (0,1)`. The paper frames this **only** as
  a virtue ("preventing norm explosion or out-of-manifold drift at arbitrary depth").
  It never mentions that convex-hull invariance destroys cardinality/sums. **Our
  finding (C3) is genuinely novel.**
- **Eight tasks** confirmed, all discrete-state selection/routing — `override_qa`,
  `unaligned_kv`, `pointer_hop`, `intrusion_fsm`, `code_scope_shadow`,
  `multi_needle_rag`, `xml_bracket_check`, `adversarial_decoys`. Label is always
  `y = 16·s0 + 4·s1 + s2` over three slots `(s0,s1,s2) ∈ {0,1,2,3}³` (64-class).
  **None test counting or summation.** (→ confirms §1.2 / user's point.)
- **Architecture equations match our clean-room implementation exactly:**
  - leaf shift (Eq. 3): `W2 φ(W1 LN([e(x_i)‖e(x_{i+1})]))` (RIGHT neighbor, zero-padded).
  - expander (Eq. 4): `h + σ(W_exp[h‖h_π] + b_exp) ⊙ V_exp h_π`, `b_exp = -4` (σ≈0.018).
  - convex merge **Form A** (Eqs. 5–6, repeated 9–10) and **Form B** (Eqs. 7–8,
    `b_override = +0.2`). The paper presents both without saying which is used —
    the §1.3 inconsistency stands.
  - top-down readout (Eqs. 12–13): our `TokenOutput` is the causal analog, with the
    global softmax replaced by the Fenwick prefix broadcast.
  - loss (Eq. 14): `L_joint + λ1·L_slots + λ2·(L_vars + L_ptrs)` — internal supervision.
- **Hyperparameters** confirmed: `d_model=128`, vocab 320, `T=2200` steps,
  `N_train ∈ {16,32,64,128,256,512}` (six lengths, cycled), AdamW wd 1e-4, cosine to 5%.

## LimeTree (arXiv:2611.30934v2, Fink, 24 Nov 2026) — VALIDATED (minor corrections)

- **Bounded non-convex residual FFN in every merge**: confirmed. PG-19 variant
  (Eq. 24): `ĥ = RMSNorm_lvl(h_merged + tanh(β_merge)·MLP_merge(h_merged))`,
  `β_merge = 0.15`. **Correction:** the WikiText variant (Eq. 14) uses `γ_merge` and
  **no RMSNorm**; only the PG-19 version has the RMSNorm. Also note `b_override` is
  `+0.15` in LimeTree (vs `+0.2` in GTFormer).
- **2-hop quad-tree shortcuts (mean ‖ max)**: confirmed (Eqs. 15–16 Wikitext,
  25–26 PG-19). `μ = ¼Σ`, `ν = channel-wise max`, tanh-gated projection.
- **Multi-scale memory bank (193 slots)**: confirmed (§2.3.3). `M ≤ 1 + 128 + 64 = 193`
  = global root + ≤128 mid-level subtree slots + ≤64 Fenwick tail slots, then an
  all-to-all refinement block.
- **Co-training on synthetic KV retrieval**: confirmed (§2.1, §2.7). 3 keys {k0,k1,k2},
  4 values {v0–v3}, 200 filler tokens, odd-aligned bindings to force cross-branch
  routing, joint Exact-3 accuracy. **The KV task is still discrete-state selection,
  not counting.**
- LimeTree Eq. 24 text again frames convexity as a virtue (norm-preserving), but the
  authors *add* the tanh-residual FFN + RMSNorm to break the pure bottleneck — an
  implicit admission that the pure convex tree is insufficient for LM.

## Meta-finding

**Neither paper ever tests cardinality/counting/summing.** Both treat Prop. 1's convex
hull as an unalloyed positive. Our "count/sum collapse" is novel, and — per our
`merge_comparison` run — LimeTree's tanh-residual merge does **not** restore exact
counting (count@N256 ≈ chance) *and* degrades length-robust selection (select@N1024 →
chance). The two-register (convex direction + additive `log(1+m)` mass) is the cleaner
fix that preserves both properties.

## Still to verify
- GTFormer §5 Discussion (the "orthogonal subspace channels across slots + bilinear
  readout `bmm(softmax(P), softmax(V))`" claim) — full text truncated before §5; not
  yet read.
