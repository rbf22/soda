# Lambda run infrastructure, storage, and verification checklist

_Last updated: 29 December 2026._

## 1. Hardware and billing choices

- **No Lambda spot/preemptible tier**; on-demand instances are billed per minute with no
  pause/stop. Terminate from the console/API when done.
- Primary workhorse: **1× GH200 96 GB at $2.59/GPU-hr** (64 vCPU, 432 GiB RAM, 4 TiB
  local SSD). It fits 1B fp32-master AMP training comfortably and is the best value
  for our workload. Fallbacks: H100 PCIe ($3.79), H100 SXM ($4.59–$4.89), B200
  ($7.69–$7.99). Avoid 1-Click Clusters (16+ GPUs, weekly commitments, higher
  $/GPU-hr than on-demand 8×) and sales-led reserved capacity.
- **Local instance SSD is ephemeral**; it disappears on termination. Keep only active
  working data/checkpoints there; sync artifacts off-instance regularly.
- **Persistent Lambda filesystems** are billed per GiB-month in hourly increments
  (docs give an illustrative $0.20/GiB-month; confirm live console price) and keep
  billing while unmounted. Use only a small active working filesystem if needed;
  delete it when finished. Lambda has no egress fees.
- Do **not** leave instances running while idle or while tokenizing. Do not run
  `shutdown` inside an instance (billing continues); terminate from console/API.

## 2. Canonical off-Lambda storage (free tier)

Use **Hugging Face Hub private repos** as canonical storage (free account private
quota: currently 100 GB; confirm in account settings):

| Repo | Type | Contents | Approx size |
|---|---|---|---:|
| `rbkiwi/soda-pretrain-v1` ✅ | dataset | mixed uint16 shards + `manifest.json` + checksums (public, gated `auto`) | 40.2 GB |
| `<user>/soda-stage1-v1` | dataset | Stage-1 model-only `best.pt`s, configs, logs, eval JSONs | ~10–15 GB |
| `<user>/soda-1b-v1` | model | final 1B model-only weights (Model A/B), configs, logs, evals | ~8 GB fp32 (or 4 GB bf16 exports) |

Total ~60 GB, leaving headroom under the 100 GB free private quota. Only upload
**model-only `best.pt`/final weights**; do **not** upload full optimizer `ckpt.pt`
files (a 1B full checkpoint is ~12 GB each). HF counts repository history too, so
avoid overwriting huge files repeatedly; upload completed artifacts once and prune
stale revisions if needed. R2/B2 free tiers (10 GB each) are useful for final
weight/log mirrors; local workstation backup for selected final weights is
recommended.

Credentials:
- Read token for dataset downloads (public sources often need none).
- Write token for uploading to private repos; stored via `hf auth login` /
  `~/.cache/huggingface/token` or `HF_TOKEN`; never commit or log it.
- Lambda cloud-init `user_data` can pass a read-only token/bootstrap script at launch
  (plain text; write-only in API; not a secrets vault). Keep the Lambda API key local
  unless an instance truly needs to self-terminate.

## 3. Checkpoint policy and code changes

`scripts/train.py` now behaves as follows:
- `best.pt` is **model-only** (no optimizer state): enough for evaluation, generation,
  and release. Size: ~4 bytes/param (~0.77 GB at 190M, ~4 GB at 1B) instead of
  ~12 bytes/param (~2.3 GB / ~12 GB) when optimizer state was included.
- `ckpt.pt` is the full resumable checkpoint (model + optimizer + step + RNG).
- `--ckpt_interval N` controls how often full `ckpt.pt` is written (`0` = every
  eval interval, legacy behavior). Effective condition: save at eval steps where
  `step % ckpt_interval == 0` or at the final step; `ckpt_interval` should be a
  multiple of `eval_interval`.
- Loss accumulation now uses one `.item()`/finiteness sync per optimizer step.

Suggested run settings (updated after the 29 Dec GH200 Wave-0 pilot; see
`docs/stage1_plan.md`):
- **GH200 throughput:** `bs1×ga16` is kernel-launch bound on the tree pathway
  (~2.7k tok/s). Use `--batch_size 16 --grad_accum 1 --compile --target_tokens
  1000000000` (~32,768 tokens/step, identical effective batch) with
  `--eval_interval 1000 --ckpt_interval 5000 --eval_iters 20`; measured steady
  throughput 104k tok/s (`memv3_delta`), 160k (`transformer_768`), 218k
  (`gla_512`), 46k (`sliding_tree_mem_large_delta`), all ≤55 GB VRAM.
- **Stage 1 (190M, 1B tokens):** `--eval_interval 1000 --ckpt_interval 5000`;
  archive model-only `best.pt`, config, logs, eval JSONs externally after each arm.
- **1B runs (20B tokens):** `--eval_interval 200 --ckpt_interval 1000` (full 12 GB
  ckpt every 1000 steps rather than every eval; best model-only saved on improvement);
  sync `best.pt`/logs to HF periodically (e.g., hourly/after eval), keep full
  `ckpt.pt` on Lambda only for resume, archive/delete after completion unless
  continuation is planned.

## 4. `scripts/hf_sync.py`

Local tool for off-Lambda sync:
```bash
# Write/verify local checksums
python scripts/hf_sync.py checksum --local-dir results/arms/memv3_delta
python scripts/hf_sync.py checksum --local-dir results/arms/memv3_delta --verify

# Dry-run upload (shows files; excludes ckpt.pt by default)
python scripts/hf_sync.py upload --repo-id <user>/soda-stage1-v1 --repo-type dataset \
  --local-dir results/arms/memv3_delta --path-in-repo memv3_delta/seed0 --dry-run
# Real upload (auto-creates private repo; uses HF_TOKEN/cached login)
python scripts/hf_sync.py upload --repo-id <user>/soda-stage1-v1 --repo-type dataset \
  --local-dir results/arms/memv3_delta --path-in-repo memv3_delta/seed0

# Download a repo/subdir or list contents
python scripts/hf_sync.py download --repo-id <user>/soda-pretrain-v1 --repo-type dataset \
  --local-dir data/pretokenized/v1 --path-in-repo v1
python scripts/hf_sync.py list --repo-id <user>/soda-stage1-v1 --repo-type dataset
```
Default ignore list: `ckpt.pt`, `**/ckpt.pt`, `__pycache__`, `*.pyc`, `.git`, `*.tmp`,
`.DS_Store`. Use `--include-full-ckpt` only when deliberately archiving an optimizer
checkpoint. `--public` makes a repo public (for the final open release).

## 5. Verification checklist

Done locally (no token needed):
- [x] `best.pt` is model-only and loads for eval/generate;
- [x] full `ckpt.pt` saves/resumes; `--ckpt_interval` behavior tested;
- [x] `hf_sync.py` dry-run excludes `ckpt.pt` and includes `best.pt`/logs/manifest;
- [x] `hf_sync.py checksum` writes and verifies SHA256SUMS;
- [x] public Hugging Face download/list (`hf-internal-testing/tiny-random-gpt2`) works;
- [x] full test suite passes.

Verified Dec 29 2026:
- [x] HF token (`rbkiwi`) and Lambda API key auth both work; secrets live outside
      the repo in `~/.config/soda/secrets.env` (chmod 600).
- [x] `hf_sync.py` upload/list/download tested against a disposable private repo
      and deleted; `bigcode/starcoderdata` gated access accepted and verified.
- [x] Official 60/25/15 pretokenized dataset built, verified, uploaded, and
      published: https://huggingface.co/datasets/rbkiwi/soda-pretrain-v1
      (revision `c08cf367b0e4ca5532c86ea92b7f0489183375aa`, public, gated `auto`,
      20B train + 100M val tokens, 40.2 GB; local + remote SHA-256 verified).
      Prep A6000 instance terminated.
- [x] Shard-aware `TokenStore` loader wired into train/eval; full test suite passes.

Next infrastructure task: download the published dataset shards to a Lambda GH200
for the short Stage-1 throughput/VRAM pilot, then run Stage-1 arms. Read-only HF
token is sufficient for training instances (accept StarCoderData terms once on the
account that owns the token).
