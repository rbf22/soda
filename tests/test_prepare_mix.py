"""Unit tests for scripts/prepare_pretokenized_mix.py (no network)."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_pretokenized_mix",
                                              ROOT / "scripts" / "prepare_pretokenized_mix.py")
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)


def test_allocate_exact_and_weighted():
    vals = pm._allocate(1000, [0.6, 0.25, 0.15])
    assert sum(vals) == 1000
    assert vals == [600, 250, 150]


def test_mix_streams_exact_tokens_and_shards(tmp_path):
    out = tmp_path / "out"
    src1 = tmp_path / "a.bin"
    src2 = tmp_path / "b.bin"
    a = np.arange(100, dtype=np.uint16)
    b = np.arange(1000, 1200, dtype=np.uint16)
    a.tofile(src1)
    b.tofile(src2)
    sources = [{"train_path": str(src1)}, {"train_path": str(src2)}]
    shards = pm._mix_streams(sources, "train_path", 300, out, "train",
                             shard_tokens=128, block_tokens=32, seed=1,
                             uploader=None, delete_after_upload=False)
    assert sum(s["tokens"] for s in shards) == 300
    assert all(s["tokens"] == 128 for s in shards[:-1])
    # All source tokens must be present exactly once across the mixed shards.
    got = []
    for s in shards:
        got.append(np.fromfile(out / s["file"], dtype=np.uint16))
    got = np.concatenate(got)
    assert sorted(got.tolist()) == sorted(a.tolist() + b.tolist())
    assert all(len(s["sha256"]) == 64 for s in shards)
