"""Evaluate a checkpoint on a fixed shared set of validation windows (same across arms)."""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/ubuntu/soda/scripts")
sys.path.insert(0, "/home/ubuntu/soda/src")
import run_arm
import train
from gtcausal.data import load_token_store

VOCAB = 50304

p = argparse.ArgumentParser()
p.add_argument("--arm", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--data_dir", default="/home/ubuntu/data/soda-pretrain-v1")
p.add_argument("--ctx", type=int, default=2048)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--iters", type=int, default=100)
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--out", required=True)
a = p.parse_args()

ra = run_arm.parse_args(["--arm", a.arm, "--data_dir", a.data_dir, "--ctx", str(a.ctx)])
args = train.build_parser().parse_args(run_arm.build_arm_args(a.arm, ra))
torch.manual_seed(0)
model = train.build_model(args).cuda().eval()
ckpt = torch.load(a.checkpoint, map_location="cuda", weights_only=False)
state = ckpt.get("model", ckpt)
state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
model.load_state_dict(state)
val = load_token_store(a.data_dir, "val")
gen = torch.Generator().manual_seed(a.seed)
losses = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for _ in range(a.iters):
        x, y = val.get_batch(a.ctx, a.batch, generator=gen)
        x, y = x.cuda(), y.cuda()
        logits = model(x)
        losses.append(F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1)).item())
res = {"arm": a.arm, "checkpoint": a.checkpoint, "ctx": a.ctx, "batch": a.batch,
       "iters": a.iters, "seed": a.seed,
       "tokens": a.iters * a.batch * a.ctx,
       "loss_mean": float(np.mean(losses)), "loss_std": float(np.std(losses))}
json.dump(res, open(a.out, "w"), indent=2)
print(json.dumps(res), flush=True)
