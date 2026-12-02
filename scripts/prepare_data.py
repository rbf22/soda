#!/usr/bin/env python3
"""Prepare a tokenized FineWeb-Edu slice for the SODA smoke LM.

Streams documents from the Hugging Face datasets-server (no `datasets` library
needed), tokenizes with the GPT-2 BPE (50,257 vocab, padded to 50,304), and writes
two uint16 shards: `train.bin` and `val.bin`.

Usage:
    python scripts/prepare_data.py --out_dir data/smoke --max_tokens 5000000 --val_tokens 100000
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np

PAD_VOCAB = 50304  # GPT-2 50,257 padded to a round value
ROWS_ENDPOINT = (
    "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW%2Ffineweb-edu"
    "&config=sample-10BT&split=train&offset={offset}&length={length}"
)


def load_tokenizer():
    from transformers import GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.model_max_length = 10 ** 9  # silence "longer than max length" warning; we do not truncate
    return tok


def _fetch(url, attempts=12):
    backoff = 2.0
    for i in range(attempts):
        req = urllib.request.Request(url, headers={"User-Agent": "soda/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and i < attempts - 1:
                retry_after = e.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait = float(retry_after)
                    except Exception:
                        wait = backoff * (2 ** i)
                else:
                    wait = backoff * (2 ** i)
                wait = min(wait, 120.0)
                print(f"  HTTP {e.code}; retrying in {wait:.1f}s (attempt {i+1}/{attempts})", flush=True)
                time.sleep(wait)
                continue
            raise
        except Exception:
            if i < attempts - 1:
                wait = min(backoff * (2 ** i), 60.0)
                print(f"  fetch error; retrying in {wait:.1f}s (attempt {i+1}/{attempts})", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("fetch failed")


def stream_rows(offset_start=0, length=100, max_rows=None, delay=1.0):
    offset = offset_start
    n = 0
    while max_rows is None or n < max_rows:
        url = ROWS_ENDPOINT.format(offset=offset, length=length)
        data = _fetch(url)
        rows = data.get("rows", [])
        if not rows:
            break
        for row in rows:
            yield row["row"]["text"]
        n += len(rows)
        offset += len(rows)
        if n % 1000 < length:
            print(f"  streamed {n} docs ...", flush=True)
        time.sleep(delay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/smoke")
    ap.add_argument("--max_tokens", type=int, default=5_000_000)
    ap.add_argument("--val_tokens", type=int, default=100_000)
    ap.add_argument("--rows_per_request", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("loading GPT-2 tokenizer ...", flush=True)
    tok = load_tokenizer()
    eos = tok.eos_token_id  # 50256

    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")

    train_buf = []
    val_buf = []
    n_train = 0
    n_val = 0
    n_train_target = args.max_tokens - args.val_tokens

    t0 = time.time()
    for text in stream_rows(length=args.rows_per_request):
        if not text or len(text.strip()) < 50:
            continue
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            continue
        if n_val < args.val_tokens:
            val_buf.extend(ids)
            val_buf.append(eos)
            n_val += len(ids) + 1
        elif n_train < n_train_target:
            train_buf.extend(ids)
            train_buf.append(eos)
            n_train += len(ids) + 1
        else:
            break

    train_arr = np.array(train_buf, dtype=np.uint16)
    val_arr = np.array(val_buf, dtype=np.uint16)
    train_arr.tofile(train_path)
    val_arr.tofile(val_path)

    dt = time.time() - t0
    print(f"done in {dt:.1f}s: train={n_train} tokens -> {train_path}")
    print(f"                 val={n_val} tokens -> {val_path}")
    print(f"vocab size to use: {PAD_VOCAB} (GPT-2 50257 + pad)")
    # sanity: all token ids < 50257 (fit in uint16, < 50304)
    print(f"max token id: train={train_arr.max()}, val={val_arr.max()}")


if __name__ == "__main__":
    main()
