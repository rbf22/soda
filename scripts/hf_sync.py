#!/usr/bin/env python3
"""Sync datasets/artifacts to and from Hugging Face Hub private repositories.

Intended layout (see docs/dataset_plan.md / docs/infrastructure_plan.md):
  dataset repo: pretokenized token shards + manifest
  dataset/model repo: Stage-1 model-only best.pt + configs/logs/eval JSONs
  model repo: final 1B model-only weights + configs/logs

Credentials are read by huggingface_hub from HF_TOKEN or the local HF login cache;
tokens are never printed or written by this script. Full optimizer checkpoints
(`ckpt.pt`) are excluded by default so large resumable checkpoints stay on Lambda
while only model-only artifacts are archived.

Examples:
  python scripts/hf_sync.py checksum --local-dir results/arms/memv3_delta
  python scripts/hf_sync.py upload --repo-id user/soda-stage1-v1 --repo-type dataset \
      --local-dir results/arms/memv3_delta --path-in-repo memv3_delta/seed0 --dry-run
  python scripts/hf_sync.py upload --repo-id user/soda-stage1-v1 --repo-type dataset \
      --local-dir results/arms/memv3_delta --path-in-repo memv3_delta/seed0
  python scripts/hf_sync.py download --repo-id user/soda-pretrain-v1 --repo-type dataset \
      --local-dir data/pretokenized/v1 --path-in-repo v1
  python scripts/hf_sync.py list --repo-id user/soda-stage1-v1 --repo-type dataset
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
import sys
from pathlib import Path


DEFAULT_IGNORES = ["ckpt.pt", "**/ckpt.pt", "__pycache__", "**/__pycache__", "*.pyc",
                   ".git", "**/.git", "*.tmp", ".DS_Store"]


def _gather_files(root: Path, allow: list[str] | None, ignore: list[str]):
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        name = p.name
        if allow and not (any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat)
                              for pat in allow)):
            continue
        if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat) for pat in ignore):
            continue
        files.append((p, rel))
    return files


def _human(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TB"


def _require_api():
    try:
        from huggingface_hub import HfApi, get_token  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"huggingface_hub is required: {e}")
    return HfApi, get_token


def cmd_checksum(a):
    root = Path(a.local_dir)
    if not root.exists():
        raise SystemExit(f"local dir not found: {root}")
    manifest = root / "SHA256SUMS"
    files = _gather_files(root, None, DEFAULT_IGNORES + ["SHA256SUMS"])
    if a.verify:
        if not manifest.exists():
            raise SystemExit(f"missing {manifest}")
        expected = {}
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            digest, rel = line.split("  ", 1)
            expected[rel] = digest
        bad = 0
        for p, rel in files:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if expected.get(rel) != h:
                print(f"MISMATCH {rel}: expected {expected.get(rel)} got {h}")
                bad += 1
        if len(expected) != len(files):
            print(f"WARNING: manifest has {len(expected)} entries, found {len(files)} files")
            bad += 1
        print(f"verified {len(files)} files, mismatches={bad}")
        if bad:
            raise SystemExit(1)
        return
    lines = []
    for p, rel in files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {rel}")
    manifest.write_text("\n".join(lines) + "\n")
    print(f"wrote {manifest} ({len(files)} files, {_human(sum(p.stat().st_size for p, _ in files))})")


def cmd_upload(a):
    root = Path(a.local_dir)
    if not root.exists():
        raise SystemExit(f"local dir not found: {root}")
    allow = [x.strip() for x in a.allow.split(",") if x.strip()] if a.allow else None
    ignore = list(DEFAULT_IGNORES)
    if a.include_full_ckpt:
        ignore = [x for x in ignore if x not in ("ckpt.pt", "**/ckpt.pt")]
    ignore += [x.strip() for x in a.ignore.split(",") if x.strip()] if a.ignore else []
    files = _gather_files(root, allow, ignore)
    total = sum(p.stat().st_size for p, _ in files)
    print(f"{root}: {len(files)} files, {_human(total)} -> {a.repo_id}"
          + (f"/{a.path_in_repo.strip('/')}" if a.path_in_repo else ""))
    if a.dry_run:
        for p, rel in files:
            print(f"  {rel}  ({p.stat().st_size} bytes)")
        print("dry-run: no upload performed")
        return
    HfApi, get_token = _require_api()
    token = get_token()
    if not token:
        raise SystemExit("No Hugging Face token found. Run `hf auth login` or set HF_TOKEN.")
    api = HfApi(token=token)
    api.create_repo(a.repo_id, repo_type=a.repo_type, private=not a.public, exist_ok=True)
    api.upload_folder(
        repo_id=a.repo_id,
        repo_type=a.repo_type,
        folder_path=str(root),
        path_in_repo=a.path_in_repo or None,
        allow_patterns=allow,
        ignore_patterns=ignore,
        commit_message=a.message,
        revision=a.revision,
    )
    print(f"uploaded to {a.repo_id} ({a.repo_type})")


def cmd_download(a):
    HfApi, get_token = _require_api()
    token = get_token()  # None is fine for public repos; gated repos will report auth errors
    api = HfApi(token=token)
    files = api.list_repo_files(a.repo_id, repo_type=a.repo_type, revision=a.revision)
    prefix = a.path_in_repo.strip("/") if a.path_in_repo else ""
    if prefix:
        files = [f for f in files if f == prefix or f.startswith(prefix + "/")]
    print(f"{a.repo_id} ({a.repo_type}) -> {a.local_dir}: {len(files)} matching files")
    if a.dry_run:
        for f in files:
            print(" ", f)
        print("dry-run: no download performed")
        return
    from huggingface_hub import snapshot_download
    allow_patterns = None
    if prefix:
        allow_patterns = [prefix, f"{prefix}/**"]
    snapshot_download(
        repo_id=a.repo_id,
        repo_type=a.repo_type,
        revision=a.revision,
        token=token,
        local_dir=str(a.local_dir),
        allow_patterns=allow_patterns,
    )
    print(f"downloaded to {a.local_dir}")


def cmd_list(a):
    HfApi, get_token = _require_api()
    api = HfApi(token=get_token())
    files = api.list_repo_files(a.repo_id, repo_type=a.repo_type, revision=a.revision)
    sizes = {}
    try:
        info = api.repo_info(a.repo_id, repo_type=a.repo_type, revision=a.revision,
                             files_metadata=True)
        for s in getattr(info, "siblings", []) or []:
            if getattr(s, "rfilename", None):
                sizes[s.rfilename] = getattr(s, "size", None)
    except Exception:
        pass
    total = sum(v for v in sizes.values() if isinstance(v, int))
    print(f"{a.repo_id} ({a.repo_type}): {len(files)} files"
          + (f", {_human(total)}" if total else ""))
    for f in files:
        sz = sizes.get(f)
        print(f"  {f}" + (f"  ({_human(sz)})" if sz is not None else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_hub(p):
        p.add_argument("--repo-id", required=True)
        p.add_argument("--repo-type", default="dataset", choices=["dataset", "model", "space"])
        p.add_argument("--revision", default="main")

    p = sub.add_parser("upload", help="upload a local directory to a Hub repo")
    common_hub(p)
    p.add_argument("--local-dir", required=True)
    p.add_argument("--path-in-repo", default="")
    p.add_argument("--allow", default=None, help="comma-separated allow globs (default all)")
    p.add_argument("--ignore", default=None, help="extra comma-separated ignore globs")
    p.add_argument("--include-full-ckpt", action="store_true",
                   help="also upload ckpt.pt (optimizer checkpoint; normally excluded)")
    p.add_argument("--public", action="store_true", help="create public repo (default private)")
    p.add_argument("--message", default="Upload SODA artifacts")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_upload)

    p = sub.add_parser("download", help="download a Hub repo or subdirectory")
    common_hub(p)
    p.add_argument("--local-dir", required=True)
    p.add_argument("--path-in-repo", default="")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("list", help="list files in a Hub repo")
    common_hub(p)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("checksum", help="write or verify a local SHA256SUMS manifest")
    p.add_argument("--local-dir", required=True)
    p.add_argument("--verify", action="store_true")
    p.set_defaults(func=cmd_checksum)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
