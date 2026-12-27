"""FLM experiment suite — ONE script, runs arms IN ORDER, writes partial
results after every arm so nothing is lost if we hit a bug.

Arms (all sum_rmsnorm unless noted):
  tree              GTCausalLM sum_rmsnorm, no mem            (convex-like baseline)
  mem               GTCausalLM sum_rmsnorm + mem fenwick      (FLM core)
  mem_global        GTCausalLM sum_rmsnorm + mem global       (FLM, cumsum speed mode)
  mem_norm          GTCausalLM + mem_norm (z register)
  mem_hybrid        GTCausalLM + mem_hybrid (raw+normed recall)
  mem_count_unit    mem + exact count register c_t=1, saturating readout
  mem_norm_count_unit   mem_norm + exact count register
  mem_hybrid_count      mem_hybrid + exact count register
  mem+local64       mem + local attention block 64
  transformer       B1 Transformer++ baseline

Metrics: counting (cycled-N causal) acc@N32/128/256 ; MQAR acc@8pairs.
Seed-light (STEPS/SEEDS env) — provisional, not full protocol.
"""
import sys, os, json, time, argparse
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import torch, torch.nn.functional as F
from gtcausal import GTCausalConfig, GTCausalLM
from baselines import TransformerLM
from probe_merge_in_lm import counting_batch
from probe_recall_count import make_mqar

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/flm_suite.json", help="results JSON path")
ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES for this process (e.g. 0 or 1)")
args = ap.parse_args()
if args.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

device = "cuda" if torch.cuda.is_available() else "cpu"
STEPS = int(os.environ.get("STEPS", "5000"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
NB = int(os.environ.get("NB", "20"))
D_MODEL = int(os.environ.get("D_MODEL", "128"))
N_LAYERS = int(os.environ.get("N_LAYERS", "4"))
MEM_STATE = int(os.environ.get("MEM_STATE", "16"))
CTX = int(os.environ.get("CTX", "1024"))
NODE_CHANNELS = int(os.environ.get("NODE_CHANNELS", "1"))
torch.set_num_threads(4)

# (arm-name, kwargs for GTCausalLM; None => TransformerLM)
ARM_KWARGS = {
    "tree": {"associative_mem_state": 0},
    "mem": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global")},
    "mem_count": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "associative_mem_count": True},
    "mem_norm": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "associative_mem_normalize": True},
    "mem_hybrid": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "associative_mem_hybrid": True},
    "mem_count_unit": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "associative_mem_count": True,
                       "associative_mem_count_mode": "unit", "associative_mem_count_readout": "saturating"},
    "mem_count_unit_h4": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "associative_mem_count": True,
                          "associative_mem_count_mode": "unit", "associative_mem_count_readout": "saturating",
                          "associative_mem_heads": 4},
    "mem_count_unit_h4_k2": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "associative_mem_count": True,
                             "associative_mem_count_mode": "unit", "associative_mem_count_readout": "saturating",
                             "associative_mem_heads": 4, "node_channels": 2},
    "mem_count_unit_h4_k4": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "associative_mem_count": True,
                             "associative_mem_count_mode": "unit", "associative_mem_count_readout": "saturating",
                             "associative_mem_heads": 4, "node_channels": 4},
    "mem_count_unit_h4_k8": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "associative_mem_count": True,
                             "associative_mem_count_mode": "unit", "associative_mem_count_readout": "saturating",
                             "associative_mem_heads": 4, "node_channels": 8},
    "mem_norm_count_unit": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"),
                            "associative_mem_normalize": True, "associative_mem_count": True,
                            "associative_mem_count_mode": "unit", "associative_mem_count_readout": "saturating"},
    "mem_hybrid_count": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "associative_mem_hybrid": True,
                         "associative_mem_count": True, "associative_mem_count_mode": "unit",
                         "associative_mem_count_readout": "saturating"},
    "mem+local64": {"associative_mem_state": MEM_STATE, "associative_mem_mode": os.environ.get("MEM_MODE","global"), "local_attn_block": 64},
}
ARMS_ALL = list(ARM_KWARGS.keys()) + ["transformer"]
_arms_env = os.environ.get("ARMS_ORDER", "")
if _arms_env:
    try:
        _sel = [a for a in json.loads(_arms_env) if a in ARMS_ALL]
        ARMS = _sel or ARMS_ALL
    except Exception:
        ARMS = ARMS_ALL
else:
    ARMS = ARMS_ALL

def make(kind, seed, vocab, ctx):
    torch.manual_seed(seed)
    if kind == "transformer":
        return TransformerLM(vocab, D_MODEL, N_LAYERS, 4, ctx)
    kw = dict(vocab_size=vocab, d_model=D_MODEL, n_layers=N_LAYERS,
              swiglu_mlp=True, merge_mlp=False, max_train_len=ctx, gate_form=os.environ.get("GATE_FORM","sum_rmsnorm"), **ARM_KWARGS[kind])
    for flag, env in (("associative_mem_qk_norm", "ASSOC_QK_NORM"),
                      ("associative_mem_value_norm", "ASSOC_VALUE_NORM"),
                      ("associative_mem_input_norm", "ASSOC_INPUT_NORM"),
                      ("block_readout", "BLOCK_READOUT")):
        if os.environ.get(env) == "1":
            kw[flag] = True
    if os.environ.get("ASSOC_HEADS") and "associative_mem_heads" not in kw:
        kw["associative_mem_heads"] = int(os.environ["ASSOC_HEADS"])
    if NODE_CHANNELS != 1 and "node_channels" not in kw:
        kw["node_channels"] = NODE_CHANNELS
    return GTCausalLM(GTCausalConfig(**kw))

TRAIN_LOG_EVERY = 10  # log training progress every N steps so long runs stay visible in logs

def train(model, fn, Ls, steps, batch, lr, seed, mqar=False):
    opt = torch.optim.AdamW(model.parameters(), lr=lr); model.train()
    for s in range(steps):
        L = Ls[s % len(Ls)]
        x = fn(batch, L, seed + s).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (s + 1) % TRAIN_LOG_EVERY == 0 or (s + 1) == steps:
            print(f"[train] seed={seed} step={s+1}/{steps} loss={loss.item():.6f} L={L}", flush=True)

@torch.no_grad()
def counting_acc(model, N, batch, n_batches):
    model.eval(); c = t = 0
    for i in range(n_batches):
        x = counting_batch(batch, N + 2, 10_000 + i).to(device)
        pred = model(x)[:, -2].argmax(-1); c += (pred == x[:, -1]).sum().item(); t += batch
    return c / t

@torch.no_grad()
def mqar_acc(model, fn, L, batch, n_batches):
    model.eval(); c = t = 0
    for i in range(n_batches):
        x = fn(batch, L, 10_000 + i).to(device)
        pred = model(x)[:, -2].argmax(-1); c += (pred == x[:, -1]).sum().item(); t += batch
    return c / t

def main():
    t0 = time.time()
    mqar_fn = make_mqar(8, 4)
    results_path = args.out
    results = []
    if os.path.exists(results_path):
        try:
            results = json.load(open(results_path))
            if not isinstance(results, list):
                results = []
        except Exception:
            results = []
    done = {r["arm"] for r in results if "arm" in r and "error" not in r}

    mqar_eval_len = 18   # key,value,...,key,value pairs at L=18
    counting_eval_max = 258   # N=256 -> L=258
    ctx = max(CTX, mqar_eval_len, counting_eval_max + 8)
    VOCAB_COUNTING = 22   # counting_batch uses tokens up to ANS0+max_count = 18+4 = 22
    VOCAB_MQAR = 12       # make_mqar(8,4) uses keys 0..7, values 8..11

    print(f"== FLM suite; STEPS={STEPS}; seeds={SEEDS}; device={device}; NB={NB}; d={D_MODEL} n={N_LAYERS} mem={MEM_STATE} ctx={ctx}; ORDERED ==")
    print(f"{'arm':22s} {'cN32':>6s} {'cN128':>6s} {'cN256':>6s} {'MQAR4':>6s} {'MQAR8':>6s} {'sec':>6s}", flush=True)
    for kind in ARMS:
        if kind in done:
            print(f"{kind:22s} SKIP (already in results)", flush=True)
            continue
        per_seed = {"c32": [], "c128": [], "c256": [], "mqar4": [], "mqar8": []}
        t = time.time()
        print(f"[arm] {kind} START seeds={SEEDS}", flush=True)
        try:
            for seed in SEEDS:
                torch.manual_seed(seed)
                if kind == "transformer":
                    m = TransformerLM(VOCAB_COUNTING, D_MODEL, N_LAYERS, 4, ctx).to(device)
                else:
                    m = make(kind, seed, VOCAB_COUNTING, ctx).to(device)
                print(f"[arm] {kind} seed={seed} START train", flush=True)
                train(m, counting_batch, [18, 34, 66, 130], STEPS, 48, 3e-4, seed)
                print(f"[arm] {kind} seed={seed} START eval cN32/cN128/cN256", flush=True)
                per_seed["c32"].append(counting_acc(m, 32, 48, NB))
                per_seed["c128"].append(counting_acc(m, 128, 48, NB))
                per_seed["c256"].append(counting_acc(m, 256, 48, NB))
            for seed in SEEDS:
                torch.manual_seed(seed)
                if kind == "transformer":
                    mm = TransformerLM(VOCAB_MQAR, D_MODEL, N_LAYERS, 4, ctx).to(device)
                else:
                    mm = make(kind, seed, VOCAB_MQAR, ctx).to(device)
                print(f"[arm] {kind} seed={seed} START train mqar", flush=True)
                train(mm, mqar_fn, [10], STEPS, 48, 1e-3, seed, mqar=True)  # L=10 (4 pairs) like repo
                print(f"[arm] {kind} seed={seed} START eval mqar8/mqar4", flush=True)
                per_seed["mqar8"].append(mqar_acc(mm, mqar_fn, 18, 48, NB))
                per_seed["mqar4"] = per_seed.get("mqar4", []) + [mqar_acc(mm, mqar_fn, 10, 48, NB)]
            row = {"arm": kind, "n_seeds": len(SEEDS),
                   "assoc_heads": (ARM_KWARGS.get(kind, {}).get("associative_mem_heads")
                                   or int(os.environ.get("ASSOC_HEADS", "1"))),
                   "node_channels": (ARM_KWARGS.get(kind, {}).get("node_channels")
                                     or NODE_CHANNELS),
                   "count_N32": sum(per_seed["c32"]) / len(per_seed["c32"]),
                   "count_N128": sum(per_seed["c128"]) / len(per_seed["c128"]),
                   "count_N256": sum(per_seed["c256"]) / len(per_seed["c256"]),
                   "mqar4": sum(per_seed["mqar4"]) / len(per_seed["mqar4"]),
                   "mqar8": sum(per_seed["mqar8"]) / len(per_seed["mqar8"]),
                   "seeds": SEEDS,
                   "per_seed": per_seed,
                   "d_model": D_MODEL, "n_layers": N_LAYERS, "mem_state": MEM_STATE, "steps": STEPS}
            results.append(row)
            os.makedirs("results", exist_ok=True)
            json.dump(results, open(results_path, "w"), indent=2)
            print(f"{kind:22s} {row['count_N32']:6.3f} {row['count_N128']:6.3f} {row['count_N256']:6.3f} mqar4={row['mqar4']:6.3f} mqar8={row['mqar8']:6.3f} {time.time()-t:6.1f}", flush=True)
            print(f"[per-seed] {kind} seeds={SEEDS} mqar8={[round(x,4) for x in per_seed['mqar8']]} c256={[round(x,4) for x in per_seed['c256']]}", flush=True)
            print(f"[bench] arm={kind} full_json={json.dumps(row)}", flush=True)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"{kind:22s} ERROR {type(e).__name__}: {e}", flush=True)
            print(f"  {tb}", flush=True)
            results.append({"arm": kind, "error": f"{type(e).__name__}: {e}", "seeds": SEEDS, "traceback": tb})
            os.makedirs("results", exist_ok=True)
            json.dump(results, open(results_path, "w"), indent=2)
    print(f"\nwall={time.time()-t0:.1f}s  wrote {results_path} (device={device})", flush=True)

if __name__ == "__main__":
    main()
