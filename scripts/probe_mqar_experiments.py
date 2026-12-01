#!/usr/bin/env python3
"""MQAR experiments: curriculum, d_state sweep, nonneg key feature.

Runs a single arm (--arm) for a given experiment (--exp), writing results to --out.
Designed for multi-GPU pairing via the launcher script.

Experiments:
  1  MQAR curriculum: train L=10 (4 pairs), then L=16 (7 pairs); eval L=10/18/32.
     Arms: mem, mem_norm, mem_norm_pos, transformer.
  2  d_state sweep: mem at d_state ∈ {8,16,32,64}; train L=10; eval L=10/18.
  3  Nonneg key feature: mem_norm with raw/relu/softplus; train L=10; eval L=10/18.

Usage:
  python scripts/probe_mqar_experiments.py --exp 1 --arm mem --d_state 16 --gpu 0 --out results/mqar_exp1_mem_gpu0.json
"""
import argparse, os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch, torch.nn.functional as F
from gtcausal import GTCausalConfig, GTCausalLM
from baselines import TransformerLM
from probe_recall_count import make_mqar

N_KEYS, N_VALUES = 8, 4
VOCAB = N_KEYS + N_VALUES
MQAR_TRAIN_L = 10   # 4 pairs
MQAR_EVAL_LS = (10, 18)  # 4 pairs, 8 pairs (n_pairs <= n_keys=8)

def make_model(arm, d_model, n_layers, d_state, key_feature, normalize, ctx=64):
    if arm == "transformer":
        return TransformerLM(VOCAB, d_model, n_layers, 4, ctx)
    cfg = GTCausalConfig(
        vocab_size=VOCAB, d_model=d_model, n_layers=n_layers, gate_form="sum_rmsnorm",
        swiglu_mlp=True, merge_mlp=False, associative_mem_state=d_state,
        associative_mem_mode="fenwick", associative_mem_normalize=normalize,
        associative_mem_key_feature=key_feature, max_train_len=ctx,
    )
    return GTCausalLM(cfg)

def train(model, mqar_fn, L, steps, batch, lr, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    for s in range(steps):
        x = mqar_fn(batch, L, seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

@torch.no_grad()
def mqar_acc(model, mqar_fn, L, batch, device, n_batches=100):
    model.eval(); c = t = 0
    for i in range(n_batches):
        x = mqar_fn(batch, L, 10_000 + i).to(device)
        pred = model(x)[:, -2].argmax(-1); c += (pred == x[:, -1]).sum().item(); t += batch
    return c / t

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--d_state", type=int, default=16)
    ap.add_argument("--key_feature", default="raw", choices=["raw", "relu", "softplus"])
    args = ap.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = "cuda" if torch.cuda.is_available() else "cpu"

    STEPS = int(os.environ.get("STEPS", "2000"))
    SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
    NB = int(os.environ.get("NB", "20"))
    D_MODEL = int(os.environ.get("D_MODEL", "128"))
    N_LAYERS = int(os.environ.get("N_LAYERS", "4"))
    BATCH = 64; LR = 1e-3
    CTX = 64

    # Determine normalize based on arm name
    normalize = args.arm in ("mem_norm", "mem_norm_pos", "mem_norm_count_unit")
    if args.arm in ("mem_norm_pos", "mem_norm_relu", "mem_norm_softplus"):
        normalize = True

    # Map arm name to key_feature
    kf = args.key_feature
    if args.arm == "mem_norm_pos":
        kf = "relu"

    mqar_fn = make_mqar(N_KEYS, N_VALUES)
    accs_list = []
    t0 = time.time()
    t = t0
    for seed in SEEDS:
        model = make_model(args.arm, D_MODEL, N_LAYERS, args.d_state, kf, normalize, CTX).to(device)
        # Phase 1: train at L=10 (4 pairs)
        train(model, mqar_fn, MQAR_TRAIN_L, STEPS, BATCH, LR, seed, device)
        # Phase 2: curriculum at L=16 (7 pairs) for exp 1
        if args.exp == 1:
            opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.1, weight_decay=0.0)
            model.train()
            for s in range(STEPS):
                x = mqar_fn(BATCH, 16, seed + STEPS + s).to(device)
                logits = model(x)
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        # Eval
        accs = {}
        for L in (10, 18):
            accs[f"acc_L{L}"] = round(mqar_acc(model, mqar_fn, L, BATCH, device, n_batches=NB), 4)
        accs["chance"] = round(1.0 / N_VALUES, 4)
        accs_list.append(accs)
        print(f"  {args.arm} kf={kf} ds={args.d_state} seed={seed} L10={accs['acc_L10']} L18={accs['acc_L18']}", flush=True)

    # Average across seeds
    avg = {}
    for k in ("acc_L10", "acc_L18", "chance"):
        vals = [a[k] for a in accs_list if k in a]
        avg[k] = round(sum(vals) / len(vals), 4) if vals else None

    row = {
        "arm": args.arm, "exp": args.exp, "key_feature": kf, "d_state": args.d_state,
        "d_model": D_MODEL, "n_layers": N_LAYERS, "steps": STEPS, "seeds": SEEDS,
        "curriculum": args.exp == 1, "avg": avg,
    }
    out_path = args.out or f"results/mqar_exp{args.exp}_{args.arm}.json"
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else "results", exist_ok=True)
    json.dump(row, open(out_path, "w"), indent=2)
    print(f"\n{args.arm:18s} kf={kf:8s} ds={args.d_state:3d}  L10={avg['acc_L10']} L18={avg['acc_L18']} ({time.time()-t0:.1f}s)", flush=True)
    print(f"wrote {out_path}")

if __name__ == "__main__":
    main()