"""Tests for shard-aware TokenStore / load_token_store."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gtcausal.data import TokenStore, load_token_store


def test_single_file_legacy_compat(tmp_path):
    arr = np.arange(100, dtype=np.uint16)
    arr.tofile(tmp_path / "train.bin")
    arr.tofile(tmp_path / "val.bin")
    tr = load_token_store(str(tmp_path), "train")
    va = load_token_store(str(tmp_path), "val")
    assert len(tr) == len(va) == 100
    np.testing.assert_array_equal(tr.slice_np(10, 20), arr[10:30])


def test_sharded_dir_manifest_and_boundary(tmp_path):
    a = np.arange(0, 50, dtype=np.uint16)
    b = np.arange(50, 120, dtype=np.uint16)
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    a.tofile(tmp_path / "train" / "train_000000.bin")
    b.tofile(tmp_path / "train" / "train_000001.bin")
    a[:30].tofile(tmp_path / "val" / "val_000000.bin")
    # Manifest order is authoritative (reverse here to prove it is used).
    manifest = {
        "train": {"shards": [{"file": "train/train_000001.bin"},
                             {"file": "train/train_000000.bin"}]},
        "val": {"shards": [{"file": "val/val_000000.bin"}]},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    tr = load_token_store(str(tmp_path), "train")
    va = load_token_store(str(tmp_path), "val")
    expected = np.concatenate([b, a])
    assert len(tr) == 120
    np.testing.assert_array_equal(tr.slice_np(0, 120), expected)
    # Slice crossing the shard boundary (b ends at 70, then a begins at 0).
    np.testing.assert_array_equal(tr.slice_np(60, 20), expected[60:80])
    assert len(va) == 30


def test_sharded_dir_fallback_sorted(tmp_path):
    (tmp_path / "train").mkdir()
    for i, vals in enumerate([np.arange(0, 10), np.arange(10, 25)]):
        vals.astype(np.uint16).tofile(tmp_path / "train" / f"train_{i:06d}.bin")
    tr = load_token_store(str(tmp_path), "train")
    np.testing.assert_array_equal(tr.slice_np(5, 15), np.arange(5, 20))


def test_get_batch_matches_single_array(tmp_path):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 500, size=200, dtype=np.uint16)
    arr.tofile(tmp_path / "train.bin")
    store = TokenStore([str(tmp_path / "train.bin")])
    g = torch.Generator().manual_seed(42)
    x, y = store.get_batch(ctx=16, batch_size=4, generator=g)
    g2 = torch.Generator().manual_seed(42)
    ix = torch.randint(0, len(arr) - 16 - 1, (4,), generator=g2)
    xs = torch.stack([torch.from_numpy(arr[i:i + 16].astype(np.int64)) for i in ix])
    ys = torch.stack([torch.from_numpy(arr[i + 1:i + 17].astype(np.int64)) for i in ix])
    assert torch.equal(x, xs) and torch.equal(y, ys)


def test_max_shards_allows_partial_download(tmp_path):
    (tmp_path / "train").mkdir()
    a = np.arange(0, 20, dtype=np.uint16)
    a.tofile(tmp_path / "train" / "train_000000.bin")
    manifest = {
        "train": {"shards": [
            {"file": "train/train_000000.bin"},
            {"file": "train/train_000001.bin"},  # not downloaded yet
        ]},
        "val": {"shards": []},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    tr = load_token_store(str(tmp_path), "train", max_shards=1)
    assert len(tr) == 20
    np.testing.assert_array_equal(tr.slice_np(0, 20), a)
    with pytest.raises(FileNotFoundError):
        load_token_store(str(tmp_path), "train")


def test_missing_split_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_token_store(str(tmp_path), "train")
