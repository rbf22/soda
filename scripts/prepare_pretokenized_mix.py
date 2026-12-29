#!/usr/bin/env python3
"""Build the SODA pretraining mixture: official FineWeb-Edu / StarCoderData / OpenWebMath.

Produces GPT-2 BPE token IDs as headerless uint16 little-endian shards with EOS
(50256) after every document, plus val shards, manifest.json (checksums, source
revisions, token counts, mixture weights), and a dataset card README.

Default mixture: 60% English (FineWeb-Edu sample-100BT), 25% code
(StarCoderData selected languages), 15% math (OpenWebMath). Default target:
20B train tokens (~40 GB) + 100M val tokens (~200 MB), sharded at 1B tokens (2 GB).

Requirements on the prep machine:
    pip install datasets pyarrow transformers tokenizers huggingface_hub numpy
For code (bigcode/starcoderdata), accept its Terms on Hugging Face and set HF_TOKEN
(or hf auth login).

Example smoke:
    python scripts/prepare_pretokenized_mix.py --out_dir /tmp/soda_mix_smoke \
      --train_tokens 200000 --val_tokens 20000 --shard_tokens 100000 --block_tokens 1024 \
      --weights english=0.6,math=0.4 --code_langs ""

Full build + upload to a Hugging Face dataset repo:
    python scripts/prepare_pretokenized_mix.py --out_dir /data/pretokenized/v1 \
      --hf_repo_id <user>/soda-pretrain-v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

PAD_VOCAB = 50304
EOS_ID = 50256

DEFAULT_REVISIONS = {
    "HuggingFaceFW/fineweb-edu": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    "bigcode/starcoderdata": "9fc30b578cedaec69e47302df72cf00feed7c8c4",
    "open-web-math/open-web-math": "fde8ef8de2300f5e778f56261843dab89f230815",
}

DEFAULT_CODE_LANGS = (
    "python=0.30,javascript=0.12,typescript=0.06,java=0.10,c=0.06,cpp=0.06,"
    "c-sharp=0.04,go=0.04,rust=0.04,shell=0.05,sql=0.04,html=0.05,css=0.04"
)

SOURCES = {
    "english": dict(repo="HuggingFaceFW/fineweb-edu", config="sample-100BT",
                    split="train", data_dir=None, text_fields=("text",),
                    license="ODC-BY 1.0 (FineWeb-Edu)"),
    "math": dict(repo="open-web-math/open-web-math", config=None,
                 split="train", data_dir=None, text_fields=("text",),
                 license="ODC-BY 1.0 (OpenWebMath)"),
    "code": dict(repo="bigcode/starcoderdata", config=None,
                 split="train", data_dir="", text_fields=("content", "text"),
                 license="BigCode/StarCoderData Terms of Use (see dataset card)"),
}


def _parse_kv_list(s: str, kind: str):
    out = []
    for item in [x.strip() for x in s.split(",") if x.strip()]:
        k, _, v = item.partition("=")
        out.append((k.strip(), float(v)))
    if not out:
        raise ValueError(f"empty {kind} list")
    return out


def _allocate(total: int, weights: list[float]) -> list[int]:
    raw = [total * w for w in weights]
    vals = [int(x) for x in raw]
    rem = total - sum(vals)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - vals[i], reverse=True)
    for i in range(rem):
        vals[order[i % len(order)]] += 1
    return vals


def _list_source_files(repo: str, revision: str, config: str | None,
                       data_dir: str | None) -> list[str]:
    from huggingface_hub import HfApi
    if repo == "HuggingFaceFW/fineweb-edu":
        path = "sample/100BT" if config == "sample-100BT" else ""
    elif repo == "open-web-math/open-web-math":
        path = "data"
    elif repo == "bigcode/starcoderdata":
        path = data_dir or ""
    else:
        path = ""
    tree = HfApi().list_repo_tree(repo, repo_type="dataset", revision=revision,
                                  path_in_repo=path or None, recursive=False)
    files = [x.path for x in tree if getattr(x, "path", "").endswith(".parquet")]
    return sorted(files)


def _load_iter(spec: dict, revision: str, data_dir: str | None, *,
               seed: int | None = None, shuffle_files: bool = True,
               label: str = ""):
    from datasets import load_dataset
    kwargs = dict(split=spec["split"], streaming=True, revision=revision)
    if spec.get("config"):
        kwargs["name"] = spec["config"]
    if data_dir:
        kwargs["data_dir"] = data_dir
    if shuffle_files:
        files = _list_source_files(spec["repo"], revision, spec.get("config"), data_dir)
        if not files:
            raise RuntimeError(f"no parquet files found for {spec['repo']} ({label})")
        random.Random(seed).shuffle(files)
        kwargs["data_files"] = files
        # data_files are repo-relative full paths; data_dir would double-prefix.
        kwargs.pop("data_dir", None)
        print(f"  [{label}] using {len(files)} parquet files in seeded shuffled order",
              flush=True)
    ds = load_dataset(spec["repo"], **kwargs)
    return iter(ds)


def _get_text(rec, fields):
    for f in fields:
        if f in rec:
            t = rec[f]
            if isinstance(t, bytes):
                try:
                    t = t.decode("utf-8", errors="ignore")
                except Exception:
                    t = ""
            if isinstance(t, str) and t:
                return t
    return ""


def _fill_stream(it, text_fields, out_path: Path, target_tokens: int, tokenizer,
                 min_chars: int, batch_docs: int, label: str):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    docs = 0
    buf = []
    t0 = time.time()
    last_log = t0
    with open(out_path, "wb") as f:
        def flush():
            nonlocal n
            if not buf:
                return
            if hasattr(tokenizer, "backend_tokenizer"):
                encs = tokenizer.backend_tokenizer.encode_batch(buf, add_special_tokens=False)
                flat = []
                for enc in encs:
                    flat.extend(enc.ids)
                    flat.append(EOS_ID)
            else:
                encs = tokenizer(buf, add_special_tokens=False)["input_ids"]
                flat = []
                for ids in encs:
                    flat.extend(ids)
                    flat.append(EOS_ID)
            arr = np.asarray(flat, dtype=np.uint16)
            remaining = target_tokens - n
            if len(arr) > remaining:
                arr = arr[:remaining]
            if len(arr):
                arr.tofile(f)
                n += len(arr)
            buf.clear()

        for rec in it:
            if n >= target_tokens:
                break
            text = _get_text(rec, text_fields)
            if len(text) < min_chars:
                continue
            buf.append(text)
            docs += 1
            if len(buf) >= batch_docs:
                flush()
                if time.time() - last_log > 30:
                    dt = max(1e-6, time.time() - t0)
                    print(f"  [{label}] docs={docs:,} tokens={n:,}/{target_tokens:,} "
                          f"({n/dt:,.0f} tok/s)", flush=True)
                    last_log = time.time()
        flush()
    if n < target_tokens:
        raise RuntimeError(f"{label}: stream ended after {n:,} tokens, needed {target_tokens:,}")
    print(f"  [{label}] wrote {n:,} tokens in {time.time()-t0:.1f}s", flush=True)
    return n


def _parse_weights(weights_s: str):
    kv = _parse_kv_list(weights_s, "weights")
    weights = {k: v for k, v in kv}
    if not weights or any(v < 0 for v in weights.values()):
        raise ValueError("weights must be non-negative")
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def _mix_streams(sources, attr: str, target_tokens: int, out_dir: Path, subdir: str,
                 shard_tokens: int, block_tokens: int, seed: int, uploader,
                 delete_after_upload: bool):
    rng = random.Random(seed)
    memmaps = []
    seq = []
    for si, s in enumerate(sources):
        p = Path(s[attr])
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        memmaps.append(arr)
        nb = (len(arr) + block_tokens - 1) // block_tokens
        order = list(range(nb))
        rng.shuffle(order)
        for bi in order:
            seq.append((si, bi))
    rng.shuffle(seq)
    assert sum(len(m) for m in memmaps) == target_tokens, (
        sum(len(m) for m in memmaps), target_tokens)
    out_dir_sub = out_dir / subdir
    out_dir_sub.mkdir(parents=True, exist_ok=True)
    shards = []
    shard_idx = 0
    cur_path = None
    cur_f = None
    cur_count = 0
    cur_hash = None

    def close_shard():
        nonlocal cur_f, cur_path, cur_count, cur_hash, shard_idx
        if cur_f is None:
            return
        cur_f.flush()
        os.fsync(cur_f.fileno())
        cur_f.close()
        rec = {"file": cur_path.relative_to(out_dir).as_posix(),
               "tokens": int(cur_count), "bytes": int(cur_path.stat().st_size),
               "sha256": cur_hash.hexdigest()}
        cur_hash = None
        if uploader is not None:
            uploader(cur_path, rec["file"])
            print(f"  uploaded {rec['file']} ({cur_count:,} tokens)", flush=True)
            if delete_after_upload:
                cur_path.unlink()
        shards.append(rec)
        cur_f = None
        cur_path = None
        cur_count = 0
        shard_idx += 1
    for si, bi in seq:
        arr = memmaps[si]
        start = bi * block_tokens
        block = arr[start:min(start + block_tokens, len(arr))]
        pos = 0
        while pos < len(block):
            if cur_f is None:
                cur_path = out_dir_sub / f"{subdir}_{shard_idx:06d}.bin"
                cur_f = open(cur_path, "wb")
                cur_count = 0
                cur_hash = hashlib.sha256()
            take = min(len(block) - pos, shard_tokens - cur_count)
            chunk = np.asarray(block[pos:pos + take], dtype=np.uint16)
            cur_f.write(chunk.tobytes())
            cur_hash.update(chunk.tobytes())
            cur_count += take
            pos += take
            if cur_count == shard_tokens:
                close_shard()
    if cur_f is not None:
        close_shard()
    return shards


def _dataset_card(manifest: dict) -> str:
    mix_lines = []
    for name, info in manifest["sources"].items():
        mix_lines.append(
            f"| {name} | {info['repo']} `{info['revision'][:12]}` | "
            f"{info['train_tokens']:,} | {info['val_tokens']:,} | {info['weight']:.4f} |")
    mix_table = "\n".join(mix_lines)
    train_shards = "\n".join(
        f"- `train/{s['file'].split('/')[-1]}` — {s['tokens']:,} tokens, sha256 `{s['sha256'][:16]}…`"
        for s in manifest["train"]["shards"])
    return f"""---
license: other
license_name: odc-by-1.0-and-starcoderdata-terms
license_link: https://huggingface.co/datasets/bigcode/starcoderdata/blob/main/README.md
pretty_name: SODA pretraining mixture (v1)
task_categories:
- text-generation
language:
- en
size_categories:
- 10B<n<100B
tags:
- pretraining
- gpt2-tokenizer
- soda
extra_gated_prompt: >-
  This dataset is a mixture that includes StarCoderData code. By requesting access,
  you agree to the BigCode/StarCoderData Terms of Use, including using the code only
  in compliance with upstream repository licenses and attribution/opt-out terms.
extra_gated_fields:
  Email: text
  I have read and agree to the StarCoderData Terms of Use: checkbox
---

# SODA pretraining mixture (v1)

A 60/25/15 GPT-2-BPE pretokenized mixture of English, code, and math for the SODA
architecture experiments. Built with `scripts/prepare_pretokenized_mix.py`.

## Composition

| Source | Hugging Face dataset / revision | Train tokens | Val tokens | Weight |
|---|---|---:|---:|---:|
{mix_table}

Total: **{manifest['targets']['train_tokens']:,} train tokens** and
**{manifest['targets']['val_tokens']:,} validation tokens**.

## Format

- Tokenizer: GPT-2 BPE (`GPT2TokenizerFast`, vocab 50,257 padded to 50,304).
- `uint16` little-endian, headerless flat token streams.
- EOS token `50256` appended after every document; no BOS or domain tags.
- Train shards: `train/train_*.bin` (~{manifest['shard_tokens']:,} tokens each).
- Validation: `val/val_*.bin` (held-out documents; target {manifest['targets']['val_tokens']:,} tokens).
- `manifest.json` contains token counts, SHA-256 checksums, mixture weights, source
  revisions, and the mixing seed.

## Usage

```python
import numpy as np
from huggingface_hub import snapshot_download
p = snapshot_download("{manifest.get('hf_repo_id') or '<repo-id>'}", repo_type="dataset")
train0 = np.memmap(f"{{p}}/train/train_000000.bin", dtype=np.uint16, mode="r")
```

## Train shards

{train_shards}

## License / terms

- FineWeb-Edu (`HuggingFaceFW/fineweb-edu`) and OpenWebMath
  (`open-web-math/open-web-math`): ODC-BY 1.0 (attribution).
- StarCoderData (`bigcode/starcoderdata`): BigCode/StarCoderData Terms of Use apply.
  Users must comply with upstream repository licenses and opt-out/removal requests.
  This repository is gated and access requires agreeing to those terms.

## Citation

Cite the upstream datasets when using this mixture:

- Penedo et al., *The FineWeb Datasets: Decanting the Web for the Finest Text Data* (2024).
- Paster et al., *OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text* (2023).
- Li et al., *StarCoder: may the source be with you!* (2023).
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--train_tokens", type=int, default=20_000_000_000)
    ap.add_argument("--val_tokens", type=int, default=100_000_000)
    ap.add_argument("--shard_tokens", type=int, default=1_000_000_000)
    ap.add_argument("--block_tokens", type=int, default=8192)
    ap.add_argument("--weights", default="english=0.60,code=0.25,math=0.15")
    ap.add_argument("--code_langs", default=DEFAULT_CODE_LANGS)
    ap.add_argument("--min_chars", type=int, default=50)
    ap.add_argument("--batch_docs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--no_shuffle_files", action="store_true",
                    help="iterate source parquet files in repo order instead of seeded shuffle")
    ap.add_argument("--hf_repo_id", default=None,
                    help="if set, create a dataset repo and upload shards as they close")
    ap.add_argument("--public", action="store_true",
                    help="publish repo at the end (default private while uploading)")
    ap.add_argument("--gated", choices=["auto", "manual", "none"], default="auto",
                    help="HF gating when --public (default auto for StarCoderData terms)")
    ap.add_argument("--delete_uploaded_shards", action="store_true",
                    help="delete local shard after successful upload")
    ap.add_argument("--keep_tmp", action="store_true",
                    help="keep per-source temporary token files after mixing")
    ap.add_argument("--dry_run", action="store_true",
                    help="print plan and exit (no downloads/tokenization)")
    args = ap.parse_args()

    from transformers import GPT2TokenizerFast
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.model_max_length = 10 ** 9
    tokenizer.truncation = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = _parse_weights(args.weights)
    code_langs = _parse_kv_list(args.code_langs, "code_langs") if args.code_langs else []
    if "code" in weights and weights["code"] > 0 and not code_langs:
        raise SystemExit("--weights includes code but --code_langs is empty")
    lang_sum = sum(w for _, w in code_langs) if code_langs else 0.0

    # Build flat stream list with normalized weights and quotas.
    streams = []  # dict name, repo, revision, config, data_dir, text_fields, weight
    for domain, w in weights.items():
        if w <= 0:
            continue
        if domain == "code":
            if not code_langs or lang_sum <= 0:
                raise SystemExit("code weight > 0 requires code_langs weights")
            for lang, lw in code_langs:
                spec = SOURCES["code"]
                streams.append(dict(
                    name=f"code:{lang}", repo=spec["repo"],
                    revision=DEFAULT_REVISIONS[spec["repo"]],
                    config=spec["config"], split=spec["split"], data_dir=lang,
                    text_fields=spec["text_fields"], license=spec["license"],
                    weight=w * lw / lang_sum))
        elif domain in ("english", "math"):
            spec = SOURCES[domain]
            streams.append(dict(
                name=domain, repo=spec["repo"], revision=DEFAULT_REVISIONS[spec["repo"]],
                config=spec["config"], split=spec["split"], data_dir=None,
                text_fields=spec["text_fields"], license=spec["license"], weight=w))
        else:
            raise SystemExit(f"unknown domain: {domain} (use english, code, math)")

    total_w = sum(s["weight"] for s in streams)
    for s in streams:
        s["weight"] /= total_w
    train_quota = _allocate(args.train_tokens, [s["weight"] for s in streams])
    val_quota = _allocate(args.val_tokens, [s["weight"] for s in streams])

    print(f"plan: {len(streams)} streams, train={args.train_tokens:,} val={args.val_tokens:,} "
          f"shard={args.shard_tokens:,} block={args.block_tokens:,}", flush=True)
    for s, tr, va in zip(streams, train_quota, val_quota):
        print(f"  {s['name']:16s} weight={s['weight']:.4f} train={tr:,} val={va:,} "
              f"repo={s['repo']} rev={s['revision'][:12]}", flush=True)
    if args.dry_run:
        return

    uploader = None
    if args.hf_repo_id:
        from huggingface_hub import HfApi, get_token
        token = get_token()
        if not token:
            raise SystemExit("HF upload requested but no HF token found (hf auth login / HF_TOKEN)")
        api = HfApi(token=token)
        # Upload privately first; publish/gate at the end if requested.
        api.create_repo(args.hf_repo_id, repo_type="dataset", private=True, exist_ok=True)
        def uploader(local_path: Path, repo_path: str):
            api.upload_file(path_or_fileobj=str(local_path), path_in_repo=repo_path,
                            repo_id=args.hf_repo_id, repo_type="dataset")
        uploader = uploader
    else:
        api = None

    tmp = out_dir / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    manifest_sources = {}
    for stream_idx, (s, tr, va) in enumerate(zip(streams, train_quota, val_quota)):
        print(f"\n=== tokenizing {s['name']} (train={tr:,}, val={va:,}) ===", flush=True)
        try:
            it = _load_iter(s, s["revision"], s["data_dir"],
                            seed=args.seed + 1009 * stream_idx,
                            shuffle_files=not args.no_shuffle_files,
                            label=s["name"])
        except Exception as e:
            raise SystemExit(f"failed to open streaming dataset {s['repo']} ({s['name']}): {e}\n"
                             "For StarCoderData, accept its Terms on Hugging Face and set HF_TOKEN.")
        val_path = tmp / f"{s['name'].replace(':','_')}_val.bin"
        train_path = tmp / f"{s['name'].replace(':','_')}_train.bin"
        try:
            v_actual = _fill_stream(it, s["text_fields"], val_path, va, tokenizer,
                                    args.min_chars, args.batch_docs, s["name"] + ":val")
            t_actual = _fill_stream(it, s["text_fields"], train_path, tr, tokenizer,
                                    args.min_chars, args.batch_docs, s["name"] + ":train")
        except Exception as e:
            raise SystemExit(f"tokenization failed for {s['name']}: {e}")
        s["val_path"] = str(val_path)
        s["train_path"] = str(train_path)
        s["val_tokens"] = int(v_actual)
        s["train_tokens"] = int(t_actual)
        manifest_sources[s["name"]] = {k: s[k] for k in (
            "repo", "revision", "config", "data_dir", "license", "weight",
            "train_tokens", "val_tokens")}

    print("\n=== mixing train shards ===", flush=True)
    train_sources = [{"train_path": s["train_path"]} for s in streams]
    # _mix_streams expects attr key; use train_path
    train_shards = _mix_streams(streams, "train_path", args.train_tokens,
                                out_dir, "train", args.shard_tokens, args.block_tokens,
                                args.seed, uploader, args.delete_uploaded_shards)
    print("\n=== mixing val shard(s) ===", flush=True)
    val_shards = _mix_streams(streams, "val_path", args.val_tokens,
                              out_dir, "val", args.val_tokens, args.block_tokens,
                              args.seed + 1, uploader, args.delete_uploaded_shards)

    manifest = {
        "version": "v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer": {"name": "gpt2", "library": "transformers.GPT2TokenizerFast",
                      "vocab_size": 50257, "padded_vocab_size": PAD_VOCAB,
                      "eos_id": EOS_ID},
        "format": {"dtype": "uint16", "endianness": "little", "header_bytes": 0,
                   "eos_after_every_doc": True},
        "targets": {"train_tokens": args.train_tokens, "val_tokens": args.val_tokens},
        "shard_tokens": args.shard_tokens,
        "block_tokens": args.block_tokens,
        "seed": args.seed,
        "hf_repo_id": args.hf_repo_id,
        "sources": manifest_sources,
        "train": {"shards": train_shards, "tokens": sum(x["tokens"] for x in train_shards)},
        "val": {"shards": val_shards, "tokens": sum(x["tokens"] for x in val_shards)},
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")
    card = out_dir / "README.md"
    card.write_text(_dataset_card(manifest))
    print(f"\nwrote {man_path} and {card} in {time.time()-t_all:.1f}s", flush=True)
    if uploader is not None:
        uploader(man_path, "manifest.json")
        uploader(card, "README.md")
        print(f"uploaded manifest and README to {args.hf_repo_id}", flush=True)
        if args.public:
            gate = None if args.gated == "none" else args.gated
            api.update_repo_settings(args.hf_repo_id, repo_type="dataset",
                                     private=False, gated=gate)
            print(f"published {args.hf_repo_id} (gated={args.gated})", flush=True)
    if not args.keep_tmp:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"removed temporary files {tmp}", flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
    # Some datasets/pyarrow streaming threads crash noisily during interpreter
    # teardown on Linux; all outputs are flushed before this point.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
