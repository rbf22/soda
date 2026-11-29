#!/usr/bin/env python3
"""Loss by position bucket beyond train context (spec §7.3).

Loads a smoke checkpoint and reports mean next-token loss in position buckets at
ctx=512 (train ctx was 256), to test whether long-range context is actually used.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gtcausal import GTCausalConfig, GTCausalLM  # noqa: E402
from baselines import SlidingWindowLM, TransformerLM  # noqa: E402

VOCAB = 50304


def build(kind):
    if kind == "gt":
        return GTCausalLM(GTCausalConfig(vocab_size=VOCAB, d_model=96, n_layers=2, max_train_len=512))
    if kind == "b1":
        return TransformerLM(VOCAB, 96, 2, 6, 512)
    return SlidingWindowLM(VOCAB, 96, 2, 6, 512, 128)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gt", "b1", "b2"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_dir", default="data/smoke")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = build(args.model).to(device).eval()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt))
    data = np.fromfile(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16)

    buckets = [0, 128, 256, 384, args.ctx]
    sums = [0.0] * (len(buckets) - 1)
    counts = [0] * (len(buckets) - 1)
    for _ in range(args.iters):
        ix = torch.randint(0, len(data) - args.ctx - 1, (args.batch,))
        x = torch.stack([torch.from_numpy(data[i : i + args.ctx].astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + args.ctx].astype(np.int64)) for i in ix]).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1), reduction="none").view(args.batch, args.ctx)
        for b in range(len(buckets) - 1):
            sums[b] += loss[:, buckets[b] : buckets[b + 1]].sum().item()
            counts[b] += args.batch * (buckets[b + 1] - buckets[b])

    result = {"model": args.model, "ctx": args.ctx,
              "buckets": [{"start": buckets[i], "end": buckets[i + 1], "loss": sums[i] / counts[i]}
                          for i in range(len(sums))]}
    json.dump(result, open(args.out, "w"), indent=2)
    print(result)


if __name__ == "__main__":
    main()
