"""Local tests for scripts/hf_sync.py (no network/token needed)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hf_sync", ROOT / "scripts" / "hf_sync.py")
hf_sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf_sync)


def test_gather_files_excludes_ckpt_by_default(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"best")
    (tmp_path / "ckpt.pt").write_bytes(b"full")
    (tmp_path / "summary.json").write_text("{}")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    files = [rel for _, rel in hf_sync._gather_files(tmp_path, None, hf_sync.DEFAULT_IGNORES)]
    assert files == ["best.pt", "summary.json"]
    allow = ["best.pt", "*.json"]
    files = [rel for _, rel in hf_sync._gather_files(tmp_path, allow, hf_sync.DEFAULT_IGNORES)]
    assert files == ["best.pt", "summary.json"]
    ignore_no_ckpt = [x for x in hf_sync.DEFAULT_IGNORES if x not in ("ckpt.pt", "**/ckpt.pt")]
    files = [rel for _, rel in hf_sync._gather_files(tmp_path, None, ignore_no_ckpt)]
    assert "ckpt.pt" in files


def test_checksum_write_and_verify(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"hello")
    (tmp_path / "best.pt").write_bytes(b"weights")

    class A:
        local_dir = str(tmp_path)
        verify = False

    hf_sync.cmd_checksum(A)
    assert (tmp_path / "SHA256SUMS").exists()
    A.verify = True
    hf_sync.cmd_checksum(A)  # raises SystemExit only on mismatch
    (tmp_path / "a.bin").write_bytes(b"changed")
    try:
        hf_sync.cmd_checksum(A)
    except SystemExit:
        pass
    else:
        raise AssertionError("checksum verify should fail after a file change")
