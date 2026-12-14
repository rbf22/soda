# Escaping the LM ↔ recall frontier: normalize the memory, not the merge

**Status: draft — pending empirical confirmation (MQAR screen + counting + LM smoke).**

## 1. The frontier, restated

The Dec 2026 campaign (`docs/scaling_ablation_review.md` §7) found a hard trade-off in the
merge form:

| merge | LM val @1000 | count N256 | MQAR8 |
|---|---:|---:|---:|
| `sum_rmsnorm` (v1) | 6.83 | 0.990 | 0.976 |
| plain `pna` | **5.65** | **0.9997** | 0.42 ✗ |
| `pna_rms` (adopted) | 6.62 | 0.986 | 0.994 |
| `pna_sum` | 6.60* | 0.976 | 0.56 |

The adopted `pna_rms` keeps recall only by bounding the merge, which surrenders ~0.96 of
plain-PNA's LM gain. Selective bounding (`pna_sumnorm`) and fraction tuning (`pna_sum`) both
fail to escape the frontier. The review's own verdict: *"The plain-PNA MQAR collapse was
unbounded-scale/optimization, not the channel split."*

## 2. Mechanism

Plain PNA's sum (and max) channels are **unbounded**: the prefix summary's sum slice grows
~O(prefix length), and after each layer this magnitude flows back into the residual stream `x`.
Two consequences:

1. **LM/counting benefit** — the token-output MLP (`tok_out(u, P)`) and the LM head can read
   the raw sum *magnitude* (this is exactly what makes counting robust and the LM better).
2. **Recall corruption** — the next layer's leaf `u = leaf(norm1(x))` inherits a huge,
   position-dependent sum-channel magnitude; the associative memory projects `u → k,q,v`, so the
   keys' magnitudes are dominated by *position* rather than *content*. `M = Σ k_i v_i^T` is then
   swamped by the most-recent keys, and the raw readout `qᵀM` grows ~O(N) (the 0.3–143 grad-norm
   spikes in v1).

`pna_rms` fixes (2) by RMSNorm-ing every merge, which *also* removes the magnitude the LM wants
(1). The two requirements are coupled only because they share one representation.

## 3. The fix: bound the memory, keep the merge unbounded

The associative memory is a **separate branch** that only needs *content*, not *magnitude*, in its
keys. So we keep `gate_form=pna` (unbounded → LM + counting) and apply unit-norm RMSNorm **only
inside the memory** to its queries/keys (and optionally values):

```
k = k_norm(W_k u)      # unit-norm key
q = q_norm(W_q u)      # unit-norm query
v = v_norm(W_v u)      # (optional) unit-norm value
M = Σ k_i v_i^T        # bounded terms → bounded M → bounded qᵀM
```

This is the standard QK-norm pattern from linear-attention/SSM practice, applied to the FLM's
matrix memory. It:

- **leaves the tree merge and token-output path untouched** → LM ≈ plain PNA (expected 5.65).
- **bounds `qᵀM`** → restores recall and kills the grad-norm spikes (the same root cause).
- **does not touch the raw additive readout or the `c` register** → counting preserved
  (the tree sum slice is the counting mechanism; linear-attention counting `Σ(qᵀk_i)v_i` is also
  unchanged in *form* under unit-norm QK — count is still carried by the sum, not the key norm).

Three knobs, all default-off / backward-compatible:
`associative_mem_qk_norm`, `associative_mem_value_norm`, `associative_mem_input_norm`.

## 4. Evidence

### 4.1 MQAR screen (suite protocol, 1500 steps, seed 0; `results/probe_qk_norm_mqar_screen.json`)

| variant | MQAR8 | note |
|---|---:|---|
| `pna` (baseline) | 0.417 | reproduces the suite collapse (0.419 @5000) |
| `pna` + qk_norm | 0.427 | ✗ normalizing Q/K alone does NOT help |
| `pna` + qk+value_norm | **0.998** | ✓ full restoration (beats `pna_rms` control) |
| `pna` + input_norm | 0.414 | ✗ input-only bound insufficient |
| `pna` + input+QK norm | 0.968 | ✓ (bounded input bounds v indirectly) |
| `pna_rms` (control) | 0.987 | matches suite 0.994 (slightly lower @1500) |

**Key correction to the hypothesis:** the collapse is driven by the **value** magnitude,
not the key magnitude. `M = Σ kᵢvᵢᵀ` with bounded keys but *unbounded* values is still
dominated by the most-recent (largest-‖v‖) terms — so normalizing Q/K alone leaves recall
broken (0.43). Bounding the values (directly via `value_norm`, or indirectly via `input_norm`)
is what makes `M` a content-weighted sum and restores recall to 0.998.

### 4.2 LM

Small-scale LM smokes (300-step cosine, `data/smoke`, fp32 MPS):

| config | plain `pna` | `pna` + qkv_norm | Δ |
|---|---:|---:|---:|
| d128 / n4 / ctx256 / state16 | 6.986 | 7.313 | +0.33 (worse) |
| d512 / n16 / ctx256 / state16 | 7.268 | **6.946** | **−0.32 (better)** |

The d128 regression is a small-scale artifact: at d128 the rank-16 memory is 1/8 of the width
and its unbounded readout carries real signal, so bounding it costs a little; at d512 (the scaling
width) the memory is 1/32 of the width and its unbounded `qᵀM` is mostly *noise* — bounding it
**improves** LM (stabilizes the readout) while the tree merge still carries the unbounded sum
signal. Consistent with the review's diagnosis that the readout instability is the problem, and
with the memory being "not the binding constraint at this scale."

### 4.3 Counting

**Preliminary (2000 steps, 2 seeds) — undertrained, do not use as the gate number:**

| variant | count N256 @2000 | seeds |
|---|---:|---|
| `pna` (baseline) | 0.884 | [0.775, 0.993] |
| `pna` + qkv_norm | 0.699 | [0.408, 0.990] |

The baseline itself is far below the suite's 0.9997 @5000 — 2000 steps is undertrained for
counting and the seed variance is high, so this is **not a fair comparison**. The definitive
5000-step suite-protocol gate is being run **on Kaggle** (2×T4, seeds 0/1 on GPU0 + 2/3 on GPU1)
with arms `mem` and `mem_count_unit` under `gate_form=pna` + qkv_norm + value_norm
(`scripts/flm_kaggle_config.json`).

**Risk & mitigation:** bounding the memory's values may make the memory's linear-attention
counting harder to learn (the raw `Σ(qᵀkᵢ)vᵢ` readout is one of two counting pathways). The
tree's PNA sum slice (the *other*, raw additive pathway) is untouched by qkv_norm, and the
exact count register `c` (never normalized inside) is the documented robust fallback
(`mem_count_unit` counts 1.0000 in the suite). If plain qkv_norm under-converges, adopt
`pna` + qkv_norm + `associative_mem_count` (learned count register).

## 5. Claim bar

Beat `pna_rms` (6.62 @1000, MQAR 0.994, count 0.986) on the LM axis with both gates intact:
**LM < 6.62 (target ≈ 5.65), MQAR8 ≥ 0.9, count N256 ≥ 0.98.**

## 6. Code changes

- `src/gtcausal/config.py` — 3 new flags.
- `src/gtcausal/associative_memory.py` — `_project()` helper + norm modules.
- `src/gtcausal/model.py` — pass flags through.
- `src/gtcausal/decode.py` — mirror normalization in the decode path (equivalence preserved).
- `scripts/train.py`, `scripts/run_scaling_kaggle.py` — expose flags / env knobs.
- `scripts/probe_qk_norm.py` — suite-protocol MQAR/counting screen.

## 7. Confirmation run (Kaggle)

`scaling_pilot` like-for-like against the mem-v2 (`pna_rms`) run, with the merge switched to
plain `pna` and the memory bounded instead:

```json
{
  "job": "scaling_pilot",
  "scaling_pilot": {
    "DATA_DIR": "/kaggle/input/datasets/rfenwick/soda-1b-finewebedu",
    "OUT_DIR": "/kaggle/working/results/memv3_pna_qkv",
    "MAX_STEPS": "2000",
    "BATCH_SIZE": "1",
    "GRAD_ACCUM": "16",
    "DTYPE": "float32",
    "RESUME": "0",
    "GATE_FORM": "pna",
    "ASSOC_QK_NORM": "1",
    "ASSOC_VALUE_NORM": "1",
    "MAX_GRAD_NORM_SKIP": "50"
  }
}
```

(If the 5000-step counting run shows plain qkv_norm under-converging, add `"ASSOC_COUNT": "1"`.)

Expect LM ≈ plain PNA (5.65, vs `pna_rms` 6.62) with MQAR/counting gates passing, at ~identical
FLOPs/params (the norm layers add 3×`d_state` params/layer ≈ 96/layer at s=16 — negligible).
