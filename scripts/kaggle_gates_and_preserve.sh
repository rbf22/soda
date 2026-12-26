#!/usr/bin/env bash
# v29 job: run block_readout capability gates (suite MQAR+counting) on both GPUs,
# then preserve the previous version's memv3_br checkpoints in this version's
# /kaggle/working output so the next version can RESUME_FROM them (sodacan keeps
# only the latest version's output mounted via kernel_sources).
set -u
python3 scripts/run_flm_kaggle.py
echo "GATES_RC=$?"

python3 - <<'PY'
import os, shutil
srcs = []
for root, dirs, _files in os.walk("/kaggle/input"):
    if os.path.basename(root) == "memv3_br" and {"mem", "transformer"} <= set(dirs):
        srcs.append(root)
print("memv3_br src candidates:", srcs, flush=True)
if not srcs:
    print("WARNING: memv3_br checkpoints not found in /kaggle/input", flush=True)
for src in srcs:
    for arm in ("mem", "transformer"):
        dst = os.path.join("/kaggle/working/results/memv3_br", arm)
        os.makedirs(dst, exist_ok=True)
        for fn in ("ckpt.pt", "best.pt", "train_log.jsonl", "summary.json"):
            s = os.path.join(src, arm, fn)
            d = os.path.join(dst, fn)
            if os.path.exists(s) and not os.path.exists(d):
                shutil.copy2(s, d)
                print("copied", d, flush=True)
PY

echo "PRESERVE_DONE"
ls -laR /kaggle/working/results/memv3_br 2>&1 | head -40
