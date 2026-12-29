#!/usr/bin/env python3
"""Verify and publish a pretokenized mixture directory to Hugging Face.

Checks every shard against manifest.json (size, token count, SHA-256, max token
ID, EOS presence), optionally verifies without uploading, then uploads with
``HfApi.upload_large_folder`` (resumable) and verifies remote sizes/LFS SHA-256.

Example:
    python scripts/publish_pretokenized_dataset.py \
      --out_dir /home/ubuntu/soda_pretrain_v1 \
      --hf_repo_id rbkiwi/soda-pretrain-v1 --public --gated auto
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

EOS_ID = 50256
MAX_TOKEN_ID = 50256  # GPT-2 vocab 50,257 -> IDs 0..50256


def sha256_stats(path: Path, chunk_bytes: int = 64 * 1024 * 1024):
    h = hashlib.sha256()
    size = tokens = eos = 0
    max_id = -1
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
            arr = np.frombuffer(chunk, dtype="<u2")
            if arr.size:
                tokens += int(arr.size)
                max_id = max(max_id, int(arr.max()))
                eos += int((arr == EOS_ID).sum())
    return {"bytes": size, "tokens": tokens, "sha256": h.hexdigest(),
            "max_token_id": max_id, "eos_count": eos}


def verify_local(out_dir: Path, manifest: dict) -> dict:
    report = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "splits": {}, "ok": True, "errors": []}
    for split, target_key in (("train", "train_tokens"), ("val", "val_tokens")):
        recs = manifest.get(split, {}).get("shards", [])
        target = int(manifest["targets"][target_key])
        seen = {}
        total_tokens = total_bytes = total_eos = 0
        for rec in recs:
            rel = rec["file"]
            p = out_dir / rel
            if not p.is_file():
                report["ok"] = False
                report["errors"].append(f"missing shard {rel}")
                continue
            st = sha256_stats(p)
            seen[rel] = {"bytes": st["bytes"], "tokens": st["tokens"],
                         "sha256": st["sha256"], "max_token_id": st["max_token_id"],
                         "eos_count": st["eos_count"]}
            if st["bytes"] != rec["bytes"]:
                report["ok"] = False
                report["errors"].append(f"{rel}: bytes {st['bytes']} != manifest {rec['bytes']}")
            if st["tokens"] != rec["tokens"]:
                report["ok"] = False
                report["errors"].append(f"{rel}: tokens {st['tokens']} != manifest {rec['tokens']}")
            if st["sha256"] != rec["sha256"]:
                report["ok"] = False
                report["errors"].append(f"{rel}: sha256 mismatch")
            if st["max_token_id"] > MAX_TOKEN_ID or st["max_token_id"] < 0:
                report["ok"] = False
                report["errors"].append(f"{rel}: max token id {st['max_token_id']} out of range")
            if st["eos_count"] == 0:
                report["ok"] = False
                report["errors"].append(f"{rel}: no EOS tokens")
            total_tokens += st["tokens"]
            total_bytes += st["bytes"]
            total_eos += st["eos_count"]
            print(f"  [{split}] {rel}: {st['tokens']:,} tokens, {st['eos_count']:,} EOS, "
                  f"max_id={st['max_token_id']}, sha256={st['sha256'][:16]}… OK", flush=True)
        if total_tokens != target:
            report["ok"] = False
            report["errors"].append(f"{split}: total tokens {total_tokens} != target {target}")
        # Ensure no unlisted .bin shards exist.
        shard_dir = out_dir / split
        if shard_dir.is_dir():
            disk = sorted(f"{split}/{p.name}" for p in shard_dir.glob("*.bin"))
            listed = sorted(seen)
            extra = sorted(set(disk) - set(listed))
            if extra:
                report["ok"] = False
                report["errors"].append(f"{split}: unlisted shard files {extra}")
        report["splits"][split] = {
            "shards": len(recs), "tokens": total_tokens, "bytes": total_bytes,
            "eos_count": total_eos, "files": seen,
        }
    # Check the remaining expected files.
    for name in ("manifest.json", "README.md"):
        if not (out_dir / name).is_file():
            report["ok"] = False
            report["errors"].append(f"missing {name}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--hf_repo_id", required=True)
    ap.add_argument("--public", action="store_true",
                    help="make repo public after upload (default stays private)")
    ap.add_argument("--gated", choices=["auto", "manual", "none"], default="auto")
    ap.add_argument("--verify_only", action="store_true")
    ap.add_argument("--skip_verify", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    man_path = out_dir / "manifest.json"
    manifest = json.loads(man_path.read_text())

    # Patch repo id into manifest/card if the build ran without --hf_repo_id.
    if manifest.get("hf_repo_id") != args.hf_repo_id:
        manifest["hf_repo_id"] = args.hf_repo_id
        man_path.write_text(json.dumps(manifest, indent=2) + "\n")
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import prepare_pretokenized_mix as pm
            (out_dir / "README.md").write_text(pm._dataset_card(manifest))
            print(f"patched hf_repo_id into manifest.json and README.md", flush=True)
        except Exception as e:
            print(f"warning: could not regenerate README.md: {e}", flush=True)

    t0 = time.time()
    if args.skip_verify:
        report = {"ok": True, "skipped": True}
    else:
        print(f"verifying local shards in {out_dir}…", flush=True)
        report = verify_local(out_dir, manifest)
        (out_dir / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"local verification {'PASSED' if report['ok'] else 'FAILED'} "
              f"in {time.time() - t0:.1f}s", flush=True)
        if not report["ok"]:
            for e in report["errors"]:
                print("  ERROR:", e, flush=True)
            raise SystemExit(1)
    if args.verify_only:
        print("verify_only: not uploading", flush=True)
        return

    from huggingface_hub import HfApi, get_token
    token = get_token()
    if not token:
        raise SystemExit("No HF token found (hf auth login / HF_TOKEN)")
    api = HfApi(token=token)
    api.create_repo(args.hf_repo_id, repo_type="dataset", private=True, exist_ok=True)
    print(f"uploading {out_dir} -> {args.hf_repo_id} (private during upload)…", flush=True)
    t1 = time.time()
    api.upload_large_folder(
        repo_id=args.hf_repo_id,
        folder_path=str(out_dir),
        repo_type="dataset",
        private=True,
        num_workers=args.num_workers,
        print_report=True,
        print_report_every=30,
    )
    print(f"upload finished in {(time.time() - t1) / 60:.1f} min", flush=True)

    # Verify remote files against local manifest/checksums.
    info = api.repo_info(args.hf_repo_id, repo_type="dataset", files_metadata=True)
    remote = {s.rfilename: s for s in (info.siblings or [])}
    expected_sha = {}
    for split in ("train", "val"):
        for rec in manifest[split]["shards"]:
            expected_sha[rec["file"]] = rec["sha256"]
    errors = []
    for rel, sha in expected_sha.items():
        r = remote.get(rel)
        if r is None:
            errors.append(f"remote missing {rel}")
            continue
        local_size = (out_dir / rel).stat().st_size
        if r.size != local_size:
            errors.append(f"remote {rel} size {r.size} != local {local_size}")
        lfs = getattr(r, "lfs", None)
        remote_sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if remote_sha != sha:
            errors.append(f"remote {rel} lfs sha256 {remote_sha} != manifest {sha}")
    for required in ("manifest.json", "README.md", "verification.json"):
        if required not in remote:
            errors.append(f"remote missing {required}")
    if errors:
        for e in errors:
            print("  REMOTE ERROR:", e, flush=True)
        raise SystemExit(1)
    print(f"remote verification PASSED for {len(expected_sha)} shards "
          f"(sizes + LFS sha256 match manifest)", flush=True)

    if args.public:
        gate = None if args.gated == "none" else args.gated
        api.update_repo_settings(args.hf_repo_id, repo_type="dataset",
                                 private=False, gated=gate)
        print(f"published https://huggingface.co/datasets/{args.hf_repo_id} "
              f"(gated={args.gated})", flush=True)
    info2 = api.repo_info(args.hf_repo_id, repo_type="dataset")
    report_out = {
        "repo_id": args.hf_repo_id,
        "url": f"https://huggingface.co/datasets/{args.hf_repo_id}",
        "revision": getattr(info2, "sha", None),
        "private": getattr(info2, "private", None),
        "gated": getattr(info2, "gated", None),
        "published_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "local_verification_ok": report.get("ok", False),
        "shards": len(expected_sha),
        "train_tokens": manifest["train"]["tokens"],
        "val_tokens": manifest["val"]["tokens"],
    }
    (out_dir / "publish_report.json").write_text(json.dumps(report_out, indent=2) + "\n")
    print("PUBLISH_REPORT " + json.dumps(report_out), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
