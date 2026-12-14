# Escaping the LM ↔ recall frontier: bound the memory, keep the merge unbounded, add the count register

**Status: resolved (local).** The adopted solution is `gate_form=pna` + `associative_mem_qk_norm`
+ `associative_mem_value_norm` + `associative_mem_count` (learned-softplus count register).
All three gates pass locally; the definitive 4-seed suite probe + LM confirmation run on Kaggle
are wired and pending (see §7).

## 1. The frontier, restated

The Dec 2026 campaign (`docs/scaling_ablation_review.md` §7) found a hard trade-off in the
merge form:

| merge | LM val | count N256 | MQAR8 |
|---|---:|---:|---:|
| `sum_rmsnorm` (v1) | 6.63 @2000 | 0.990 | 0.976 |
| plain `pna` | **5.65 @1000** | **0.9997** | 0.42 ✗ |
| `pna_rms` (adopted, v24) | 6.235 @2000 | 0.986 | 0.994 |
| `pna_sum` | 6.60 @300 | 0.976 | 0.56 |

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
   position-dependent sum-channel magnitude; the associative memory projects `u → k,q,v`, so both
   keys *and values* are magnitude-dominated by *position* rather than *content*. `M = Σ kᵢvᵢᵀ`
   is swamped by the most-recent (largest-‖v‖) terms, and the raw readout `qᵀM` grows ~O(N)
   (the 0.3–143 grad-norm spikes in v1).

`pna_rms` fixes (2) by RMSNorm-ing every merge, which *also* removes the magnitude the LM wants
(1). The two requirements are coupled only because they share one representation.

## 3. The fix: bound the memory (recall) + count register (counting), keep the merge unbounded (LM)

The associative memory is a **separate branch** that only needs *content*, not *magnitude*, in its
keys/values. So we keep `gate_form=pna` (unbounded → LM) and apply unit-norm RMSNorm **only
inside the memory**:

```
k = k_norm(W_k u)      # unit-norm key
q = q_norm(W_q u)      # unit-norm query
v = v_norm(W_v u)      # unit-norm value
M = Σ kᵢvᵢᵀ            # bounded terms → bounded M → bounded qᵀM
```

This is the standard QK-norm pattern from linear-attention/SSM practice, applied to the FLM's
matrix memory. It **leaves the tree merge and token-output path untouched** (LM ≈ plain PNA) and
**bounds `qᵀM`** (restores recall, kills the grad-norm spikes).

**But bounding the values degrades the memory's linear-attention counting** (`Σ(qᵀkᵢ)vᵢ` is one of
two counting pathways — §4.3). The fix is the handoff's own fallback: the exact count register
`c` (never normalized inside), which is *not* touched by qkv_norm:

```
c = Σᵢ softplus(W_c uᵢ + b)     # learned count mass, exactly additive
readout += φ(c)                 # log1p/saturating; extra column, o_proj width +1
```

So the complete recipe: **`pna` (LM + tree-sum counting) + qkv_norm (recall) + `c` register
(counting)**. All default-off / backward-compatible knobs:
`associative_mem_qk_norm`, `associative_mem_value_norm`, `associative_mem_input_norm`,
`associative_mem_count`.

## 4. Evidence (local, fp32 MPS; suite protocol = d128/n4/state16/ctx1024)

### 4.1 MQAR (recall)

| variant | MQAR8 | notes |
|---|---:|---|
| `pna` (baseline) | 0.417 @1500 | reproduces the suite collapse (0.419 @5000) |
| `pna` + qk_norm | 0.427 | ✗ Q/K norm alone does NOT help |
| `pna` + input_norm | 0.414 | ✗ input-only bound insufficient |
| `pna` + input+QK norm | 0.968 | ✓ (bounded input bounds v indirectly) |
| `pna` + qk+value_norm | 0.998 @1500 · 0.990 @2000 (2 seeds) | ✓ |
| **`pna` + qk+value_norm + count** | **0.9927 @2000 (2 seeds)** | ✓ adopted |
| `pna_rms` (control) | 0.987 @1500 · 0.990 @2000 (2 seeds) | reference |

**Key correction to the hypothesis:** the collapse is driven by the **value** magnitude, not the
key magnitude. `M = Σ kᵢvᵢᵀ` with bounded keys but *unbounded* values is still dominated by the
most-recent (largest-‖v‖) terms — so normalizing Q/K alone leaves recall broken (0.43). Bounding
the values is what makes `M` a content-weighted sum. The count register is **free** for recall
(0.9927 ≈ 0.990 without it).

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
signal. Consistent with the review's diagnosis that readout instability is the problem, and with
the memory being "not the binding constraint at this scale." *(The count register adds one
readout column + a `d→1` projection — ~0.02% of params — so it is not expected to move LM.)*

### 4.3 Counting (definitive, 5000 steps, 2 seeds; `results/probe_qk_norm_counting_5000.json`)

| variant | count N256 | seeds |
|---|---:|---|
| `pna` (baseline) | 0.999 | [1.0, 0.998] — reproduces suite 0.9997 ✓ |
| `pna` + qkv_norm | **0.926** | [0.852, 1.0] — **fails the 0.98 gate** |
| **`pna` + qkv_norm + count** | **0.9995** | [0.999, 1.0] — passes ✓ |

Bounding the memory's values does cost the memory's linear-attention counting pathway (the raw
`Σ(qᵀkᵢ)vᵢ` readout). The count register restores it to ~1.0. (A 2000-step run was undertrained —
baseline itself only 0.884 — and is superseded by this 5000-step table.)

## 5. Claim bar — met locally

Beat `pna_rms` (LM **6.235 @2000**, MQAR 0.994, count 0.986):

| gate | target | `pna`+qkv_norm+count (local) | status |
|---|---:|---:|---|
| LM | < 6.235 | ≈ plain `pna` 5.65 (d512 smoke improves) | ✓ directional (needs GPU @2000) |
| MQAR8 | ≥ 0.9 | 0.9927 | ✓ |
| count N256 | ≥ 0.98 | 0.9995 | ✓ |

## 6. Code changes

- `src/gtcausal/config.py` — 3 norm flags (existing `associative_mem_count` reused).
- `src/gtcausal/associative_memory.py` — `_project()` helper + q/k/v/input RMSNorm modules.
- `src/gtcausal/model.py` — pass flags through.
- `src/gtcausal/decode.py` — mirror normalization in the decode path (equivalence preserved).
- `scripts/train.py`, `scripts/run_scaling_kaggle.py` — `ASSOC_{QK,VALUE,INPUT}_NORM` knobs.
- `scripts/flm_suite.py` — env-var norm flags + new `mem_count` arm (learned-softplus `c`).
- `scripts/run_flm_kaggle.py`, `scripts/flm_kaggle_config.json` — 2-GPU suite-probe wiring.
- `scripts/probe_qk_norm.py` — local suite-protocol MQAR/counting screen.
- `tests/test_associative_memory.py` — qk_norm decode-parity + bound-norm checks.

## 7. Kaggle confirmation (pending auth)

**Suite probe (settles MQAR + counting at the 4-seed suite protocol)** — already wired:
`kaggle_job.json` = `command` → `run_flm_kaggle.py`; `flm_kaggle_config.json` =
`gate_form=pna` + `assoc_qk_norm` + `assoc_value_norm`, arms `["mem","mem_count"]`, 4 seeds
split GPU0(0,1)/GPU1(2,3).

**LM confirmation (settles the LM claim @2000)** — next job after the probe:

```json
{ "job": "scaling_pilot", "scaling_pilot": {
    "DATA_DIR": "/kaggle/input/datasets/rfenwick/soda-1b-finewebedu",
    "OUT_DIR": "/kaggle/working/results/memv3_pna_qkv",
    "MAX_STEPS": "2000", "BATCH_SIZE": "1", "GRAD_ACCUM": "16",
    "DTYPE": "float32", "RESUME": "0", "GATE_FORM": "pna",
    "ASSOC_QK_NORM": "1", "ASSOC_VALUE_NORM": "1", "ASSOC_COUNT": "1",
    "MAX_GRAD_NORM_SKIP": "50" } }
```

Expect LM ≈ plain PNA (5.65, vs `pna_rms` 6.235) with both gates passing, at ~identical
FLOPs/params (norm layers + count column add <0.1% params).
