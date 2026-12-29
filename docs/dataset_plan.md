# Pretokenized dataset plan for Lambda Stage 1 and the two 1B runs

**Status:** published Dec 29 2026 — official-source 60/25/15 mix live at
`rbkiwi/soda-pretrain-v1` (revision `c08cf367b0e4ca5532c86ea92b7f0489183375aa`,
public, gated `auto` under StarCoderData terms).  
**Token budget:** one shared mixed corpus for Stage 1 and the 1B models.

---

## 0. Official-source public pretokenized mixture (v1, active)

Built with `scripts/prepare_pretokenized_mix.py` on a short-lived Lambda A6000 prep
instance and uploaded to `rbkiwi/soda-pretrain-v1`:

- **Mixture:** 60% English / 25% code / 15% math — exact quotas:
  - English 12.0B train + 60M val from `HuggingFaceFW/fineweb-edu` `sample-100BT`;
  - Code 5.0B train + 25M val from `bigcode/starcoderdata`, 13 languages
    (python 30%, javascript 12%, typescript 6%, java 10%, c 6%, cpp 6%, c-sharp 4%,
    go 4%, rust 4%, shell 5%, sql 4%, html 5%, css 4% of code tokens);
  - Math 3.0B train + 15M val from `open-web-math/open-web-math`.
- **Format:** GPT-2 BPE (`GPT2TokenizerFast`, vocab 50,257 padded to 50,304), uint16
  little-endian, headerless; EOS 50,256 after every document; 1B-token (2 GB) train
  shards (`train/train_000000.bin` … `train/train_000019.bin`); `val/val_000000.bin`
  (100M tokens, 200 MB); `manifest.json` with source revisions, exact counts,
  SHA-256 checksums, seed; dataset card with gating/terms metadata.
- **Mixing:** 8,192-token blocks shuffled within each source stream and globally
  with seed 1337; prefixes of the mixed stream preserve the 60/25/15 mixture
  approximately.
- **Source sampling:** parquet files of each source are seeded-shuffled before
  streaming so validation and train draw from files across each corpus, not only
  the first dump; val uses held-out leading documents from each stream and train
  continues from the same iterator without reusing them.
- **Published:** https://huggingface.co/datasets/rbkiwi/soda-pretrain-v1 at
  revision **`c08cf367b0e4ca5532c86ea92b7f0489183375aa`** (public, `gated: auto`;
  users need an HF account and must accept the StarCoderData Terms of Use to
  download). 25 files: 20 train shards, 1 val shard, `manifest.json`,
  `verification.json`, `README.md`, `.gitattributes`.
- **Verification:** local checks passed for all 21 shards (exact token counts,
  bytes, SHA-256, max token ID ≤ 50,256, EOS present; 20,000,000,000 train and
  100,000,000 val tokens), and remote sizes + LFS SHA-256 match `manifest.json`.
  `verification.json` is committed in the repo.
- **Build cost:** ~3 h 43 min tokenization/mixing + ~3 min publish on one Lambda
  A6000 (~4 h total instance lifetime, ~$4.4 at $1.09/hr). Pin the repo revision
  SHA above in run manifests.
- **Loader:** `gtcausal.data.TokenStore` / `load_token_store` supports legacy
  single-file `train.bin`/`val.bin`, manifest-ordered `train/*.bin`/`val/*.bin`,
  and sorted shard directories; wired into `train.py`, `eval_loss_by_position.py`,
  and `eval_long_context.py`.

---

## 0b. Fallback: reuse existing Crisp-128B shards (evaluated, not used)

We checked Hugging Face and found a ready-made corpus matching our format and
tokenizer requirements:

**`juliannunezb/crisp-128b`** (dataset revision `03c2532f0ca90e7a908447d11e521181d2ac49a0`)
- **Tokenization:** GPT-2 BPE (`tiktoken` `gpt2`, vocab 50,257; padded 50,304),
  `uint16` little-endian, headerless.
- **Document boundaries:** real `<|endoftext|>` (50256) terminates every document.
- **Format:** 129 train shards (`train_0000.bin` … `train_0128.bin`), each ~1B tokens
  (2.0 GB), plus `val.bin` (~129M held-out tokens), `blocks_index.json`,
  `manifest.json`.
- **Nested sampling:** blocks of 10M tokens round-robin across sources; **any prefix
  preserves the corpus mixture**. First 1 shard ≈ 1B tokens (Stage 1); first 20
  shards ≈ 20B tokens (both 1B runs).
- **Achieved mixture (~66% English/text/science, 19% code, 15% math):**
  FineWeb-Edu 34.4%, StarCoderData (9 code languages) 19.0%, FineWeb 10.3%,
  peS2o v2 9.9%, Open-Web-Math 8.3%, Cosmopedia v2 7.0%, FineMath-3plus 6.9%,
  PG19 2.3%, Wikipedia 1.9%. It includes the sources we wanted (English/code/math),
  is deduplicated and 13-gram decontaminated, and is ODC-BY (upstream component
  licenses, including StarCoderData terms, apply).
- **Storage advantage:** the 40 GB of token shards stay on the public Hub; we do not
  need to re-tokenize them or duplicate them in our private 100 GB HF quota. Pin the
  revision SHA above in run manifests; download only the selected shards to Lambda's
  local SSD for each run.
- **Token/quality preflight before training:**
  - verify `train_0000.bin` length == 1,000,000,000 tokens (2,000,000,000 bytes);
  - verify max token ID < 50,257 and presence of EOS 50,256;
  - compare `tiktoken gpt2` encoding with `GPT2TokenizerFast` on sample English/code/math
    and long-doc eval texts (both should produce identical IDs; if not, use tiktoken
    for long-doc eval tokenization);
  - record `blocks_index.json` per-block source counts and confirm per-shard source mix.

**Fallback pre-tokenized sources** if we need a different mixture:
- `alexkstern/fineweb-gpt2bpe-20B` — 20B English FineWeb-Edu GPT-2 tokens, 40 GB
  single `train.bin` + 54.8M val (no code/math).
- `karpathy/fineweb-edu-100B-gpt2-token-shards` — 100B English FineWeb-Edu tokens,
  1000×200MB shards (200 GB), GPT-2/llm.c format.
- `naixxxx7/fineweb-edu_10b_gpt2tokenizer` — 9.95B English tokens single 19.9GB bin.
- `juliannunezb/mixed-pretrain-10b-gpt2` — 10B mixed GPT-2 BPE with English/code/math,
  100M-token llm.c shards with a 1024-byte int32 header (loader must skip header).

**Implication:** we can skip building `prepare_pretokenized_mix.py` for the base
corpus. The remaining data engineering is:
1. a shard-aware `np.memmap` loader in `train.py` (accept a shard list/manifest and
   keep single-file `data/smoke` compatibility);
2. a small preflight/download helper for the selected Crisp shards + `val.bin` on
   Lambda; Stage 1 can use `train_0000.bin` directly as a 1B-token `train.bin`.
3. Optionally, if we insist on exactly 60/25/15 weights, tokenize only additional
   code/math shards with GPT-2 BPE and combine with Crisp prefixes; default
   recommendation is to accept Crisp's ~66/19/15 mix and document it in the paper.

---

## 1. Recommendation in one line

Use a **three-domain mixture: 60% English web/text, 25% code, 15% math**,
tokenized once with the **GPT-2 BPE tokenizer** (vocab 50,257 padded to 50,304,
EOS 50,256), stored as **uint16 little-endian shards** with a versioned manifest.

For a 20B-token corpus that is:

| Domain | Share | Tokens | Primary source |
|---|---:|---:|---|
| English | 60% | 12.0B | `HuggingFaceFW/fineweb-edu` (`sample-100BT` or streamed subset) |
| Code | 25% | 5.0B | `bigcode/starcoderdata` (permissive-license subset, selected languages) |
| Math | 15% | 3.0B | `open-web-math/open-web-math` (fallback/supplement: math subset of Proof-Pile-2) |

If the goal shifts toward math/code benchmark performance, 50/30/20 is the next
option to test; for the architecture paper, keep English at ≥55–60% so general
language modeling and long-document evaluation remain well represented.

Why not pure FineWeb-Edu?
- English-only gives the cleanest historical comparison, but a model intended for
  code/math/English work should see code and math during pretraining.
- Code/math at 40% of tokens is enough to give the model substantial exposure
  without sacrificing general English long-context behaviour.
- All arms and both 1B models must use the **same token stream, tokenizer, and
  mixture**, so architecture differences are not confounded by data.

---

## 2. Tokenizer and file format

- **Tokenizer:** GPT-2 BPE (`GPT2TokenizerFast`, vocab size 50,257).
  - Pad vocab to **50,304** to keep embedding/head sizes aligned with current code.
  - EOS token ID = **50,256**, appended once after every document.
  - No BOS token; no special domain tags in the token stream.
  - Use the same tokenizer for English, code, and math; this keeps Model A/Model B
    and all Stage-1 arms exactly matched.
- **Dtype:** `uint16`, little-endian (token IDs fit in 16 bits; max ID 50,256 < 65,535).
- **Storage layout:** sharded flat token arrays, not one monolithic 40 GB file:
  - `train/shard_000000.bin`, `train/shard_000001.bin`, … (~1B tokens = 2 GB each)
  - `val/shard_000000.bin` (~100M tokens = 200 MB total)
  - Shards are flat concatenations of tokens in the mixed stream; EOS separates
    documents.
- **Document boundaries:** append `50256` after every document (and after code/math
  documents); do not truncate long documents silently. Very long documents may be
  split into chunks with an EOS at each stored chunk boundary, and the split rule
  recorded in the manifest.
- **Manifest:** `manifest.json` beside the shards, containing:
  - tokenizer name/version/source hash, vocab size, EOS ID, dtype, endianness;
  - mixture weights and exact token counts per domain;
  - source dataset/config/split/revision (Hugging Face revision SHA), license;
  - shard filenames, token counts, SHA-256 checksums;
  - validation split rule and held-out document IDs (or hash sample);
  - mixing seed and block size;
  - creation date and git commit SHA of the preparation script.

---

## 3. Source details and quality rules

### English: FineWeb-Edu
- Dataset: `HuggingFaceFW/fineweb-edu`.
- Use the educational filtered split (`sample-100BT` if 12B tokens are needed;
  `sample-10BT` is ~10B and insufficient for a 12B target at 60%).
- Keep the upstream quality filtering; reject empty/very short documents (<50 chars),
  apply length limits only via the documented chunking rule, and keep EOS after docs.
- Hold out validation documents from the same source (e.g. 60M tokens).

### Code: StarCoderData / The Stack (permissive subset)
- Dataset: `bigcode/starcoderdata` (or `bigcode/the-stack-v2-dedup` if StarCoderData
  streaming is unavailable), filtered to permissive licenses upstream.
- Suggested 5B-token language mix (target; final counts recorded in manifest):

| Language | Share of code | Tokens at 5B |
|---|---:|---:|
| Python | 30% | 1.50B |
| JavaScript/TypeScript | 18% | 0.90B |
| Java | 10% | 0.50B |
| C/C++ | 12% | 0.60B |
| C#/Go/Rust | 10% | 0.50B |
| Shell/SQL/HTML/CSS/other | 20% | 1.00B |

- Filter obvious junk: minified lines, generated/vendor files if upstream metadata
  flags them, line-length/stock-file heuristics; keep upstream license metadata out
  of the token stream (no metadata tokens).
- Hold out validation code documents (~25M tokens), with the same language mix.

### Math: OpenWebMath
- Dataset: `open-web-math/open-web-math` (OpenWebMath); fallback/supplement: math
  subset of `EleutherAI/proof-pile-2` (OpenWebMath / Algebraic Stack / arXiv math).
- Use upstream mathematical-quality filtering; remove extremely short pages and
  boilerplate; append EOS after each document.
- Hold out validation math documents (~15M tokens).

### Validation split and contamination
- Build `val.bin` from **held-out documents** (not random token slices) from each
  source before building train shards.
- Target validation size: **100M tokens** with the same 60/25/15 mixture
  (60M English, 25M code, 15M math).
- Report validation loss both on the full mixture and separately per domain; do not
  let the mixture ratio hide code/math regressions.
- Avoid downstream benchmark contamination: exclude known evaluation sets (HumanEval,
  MBPP, GSM8K, MATH, etc.) from the training source stream if they appear; record the
  exclusion procedure in the manifest.
- Long-document evaluation remains separate (`data/long_docs/`: Gutenberg books and
  repo code/markdown docs) so streaming long-context NLL is measured on documents
  much longer than the 2K training context.

---

## 4. Mixing and ordering

- Tokenize each source independently into per-domain token shards, then build the
  mixed train stream at **8,192-token block granularity**:
  1. shuffle blocks within each domain with a fixed seed;
  2. draw blocks according to the 60/25/15 weights to reach the exact target counts;
  3. concatenate into mixed shards (~1B tokens each).
- Block-level mixing keeps local document coherence inside each block while ensuring
  every training window sees the target domain mixture over a few steps.
- Use one fixed mixed stream for Stage 1 and the 1B runs; Stage 1 uses the **first
  1B tokens** of the same stream (or a dedicated 1B-token prefix recorded in the
  manifest) so Stage-1 conclusions transfer to the 1B training data.
- Training code samples sequences at random offsets inside shards (seed-dependent)
  for stochastic batches; the underlying token stream is fixed and reproducible.

---

## 5. Sizes, storage, and preparation time

| Artifact | Tokens | uint16 size |
|---|---:|---:|
| Train mixture (20B) | 20.0B | ~40 GB |
| Validation mixture | 100M | ~200 MB |
| Stage-1 subset | first 1B of train | ~2 GB (slice of train shards) |
| Manifest/checksums | — | <1 MB |

Raw text is larger than token storage; plan disk/transfer for the raw stream plus
40 GB of token shards. Example raw text is roughly 3–4 bytes/token depending on
domain, so 20B tokens corresponds to ~60–90 GB streamed raw text.

Implemented in `scripts/prepare_pretokenized_mix.py`:
- Stream parquet source shards directly from Hugging Face via `datasets` streaming
  (seeded-shuffled file order per source), tokenize with the Rust
  `tokenizers`/`GPT2TokenizerFast` batch encoder, append EOS, write per-source temp
  files, then block-shuffle/mix into 1B-token shards with SHA-256 checksums.
- The v1 build ran single-process on a 14-vCPU Lambda A6000 prep instance at
  ~1.2–1.8M tokens/s (~3 h 43 min total), then verified and uploaded 40.2 GB with
  `scripts/publish_pretokenized_dataset.py` (`upload_large_folder`, ~2 min at
  ~2.4 GB/s). Upstream dataset revisions and mixing seed are pinned in the manifest.

---

## 6. Loader changes (implemented)

`src/gtcausal/data.py::TokenStore` memory-maps one or more uint16 files and
`load_token_store(data_dir, split)` resolves:
- `<data_dir>/<split>.bin` (legacy `data/smoke` compatibility);
- `<data_dir>/manifest.json` shard order for `train/*.bin` / `val/*.bin`;
- sorted `<data_dir>/<split>/*.bin` when no manifest is present.

`scripts/train.py` uses `TokenStore` for train and val batches (single-copy
`ctx+1` slices), and `eval_loss_by_position.py` / `eval_long_context.py` load val
shards the same way. Tests: `tests/test_token_data.py`.

---

## 7. Locked choices (v1)

1. **Mixture:** **60% English / 25% code / 15% math**.
2. **Total tokens:** **20B** train + **100M** val; first **1B** tokens usable for
   Stage 1.
3. **Code source/language mix:** StarCoderData, 13 languages as listed in §0;
   gated access accepted for `rbkiwi`.
4. **Math source:** OpenWebMath only.
5. **Validation reporting:** full mixture loss plus per-domain English/code/math
   losses; long-doc eval remains separate.
6. **Sharing:** public HF dataset repo `rbkiwi/soda-pretrain-v1`, gated `auto`
   under StarCoderData Terms of Use; ODC-BY attribution for FineWeb-Edu/OpenWebMath.
