"""Token-stream loading for single-file and sharded uint16 datasets.

Supports:
- legacy ``<data_dir>/train.bin`` / ``val.bin``;
- mix-builder output ``<data_dir>/train/train_*.bin`` / ``val/val_*.bin``
  (ordered by ``manifest.json`` when present, otherwise sorted by filename).
"""
from __future__ import annotations

import bisect
import glob
import json
import os
from typing import Iterable

import numpy as np


class TokenStore:
    """Read-only random access over one or more headerless uint16 token files."""

    def __init__(self, paths: Iterable[str]):
        self.paths = [str(p) for p in paths]
        if not self.paths:
            raise FileNotFoundError("TokenStore requires at least one .bin file")
        self.mmaps = []
        self.lengths = []
        for p in self.paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            size = os.path.getsize(p)
            if size % 2 != 0:
                raise ValueError(f"{p}: size {size} is not a multiple of 2 bytes (uint16)")
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            self.mmaps.append(mm)
            self.lengths.append(len(mm))
        self.offsets = []
        total = 0
        for n in self.lengths:
            self.offsets.append(total)
            total += n
        self.total = int(total)

    def __len__(self) -> int:
        return self.total

    def _locate(self, pos: int) -> tuple[int, int]:
        si = bisect.bisect_right(self.offsets, pos) - 1
        return si, pos - self.offsets[si]

    def slice_np(self, start: int, length: int) -> np.ndarray:
        if start < 0 or length < 0 or start + length > self.total:
            raise IndexError(f"slice [{start}, {start + length}) out of range {self.total}")
        out = np.empty(length, dtype=np.uint16)
        filled = 0
        pos = start
        while filled < length:
            si, local = self._locate(pos)
            take = min(length - filled, self.lengths[si] - local)
            out[filled : filled + take] = self.mmaps[si][local : local + take]
            filled += take
            pos += take
        return out

    def get_batch(self, ctx: int, batch_size: int, generator=None):
        import torch

        if len(self) <= ctx + 1:
            raise ValueError(f"dataset has {len(self)} tokens, need > {ctx + 1}")
        ix = torch.randint(0, len(self) - ctx - 1, (batch_size,), generator=generator)
        seqs = []
        for i in ix.tolist():
            # One copy of ctx+1 tokens gives both x and the shifted target y.
            seqs.append(torch.from_numpy(self.slice_np(i, ctx + 1).astype(np.int64)))
        seq = torch.stack(seqs)
        return seq[:, :-1], seq[:, 1:]


def load_token_store(data_dir: str, split: str = "train",
                     max_shards: int | None = None) -> TokenStore:
    """Load ``split`` (``train`` or ``val``) from a single file or sharded directory.

    ``max_shards`` limits how many leading shards are used (e.g. Stage 1 uses only
    the first 1B-token shard). With a manifest, only those shards need to exist
    locally; the rest of the manifest is ignored.
    """
    if max_shards is not None and max_shards <= 0:
        max_shards = None
    manifest_path = os.path.join(data_dir, "manifest.json")
    if os.path.isfile(manifest_path):
        try:
            manifest = json.load(open(manifest_path))
        except Exception:
            manifest = {}
        entry = manifest.get(split)
        shards = entry.get("shards") if isinstance(entry, dict) else None
        if shards:
            if max_shards is not None:
                shards = shards[:max_shards]
            paths = []
            for s in shards:
                rel = s.get("file", s) if isinstance(s, dict) else s
                p = os.path.join(data_dir, rel)
                if not os.path.isfile(p):
                    raise FileNotFoundError(f"manifest {split} shard missing: {p}")
                paths.append(p)
            return TokenStore(paths)

    single = os.path.join(data_dir, f"{split}.bin")
    if os.path.isfile(single):
        return TokenStore([single])
    shard_dir = os.path.join(data_dir, split)
    if os.path.isdir(shard_dir):
        files = sorted(glob.glob(os.path.join(shard_dir, "*.bin")))
        if max_shards is not None:
            files = files[:max_shards]
        if files:
            return TokenStore(files)
    raise FileNotFoundError(
        f"could not find {split} tokens: tried {manifest_path}, {single}, "
        f"and {shard_dir}/*.bin"
    )
