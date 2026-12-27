#!/usr/bin/env python3
"""Run the scaling pilot/main run on Kaggle (2xT4): mem on GPU0, transformer on GPU1.

Designed to be called from the existing Kaggle notebook pattern:
  !git clone https://github.com/rbf22/soda.git /kaggle/working/soda
  !python3 /kaggle/working/soda/scripts/run_scaling_kaggle.py

Config via env vars (sensible defaults for the pilot):
  DATA_DIR=/kaggle/input/soda-finewebedu-1b
  OUT_DIR=/kaggle/working/results/scaling_pilot
  MAX_STEPS=1000
  BATCH_SIZE=16
  CTX=2048
  D_MODEL=512
  N_LAYERS=16
  LR=6e-4
  SEED=0
  DTYPE=float32
  RESUME=1  (resume from OUT_DIR/<arm>/ckpt.pt if present)
"""
import os, subprocess, sys, time, threading, shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

DATA_DIR = os.environ.get("DATA_DIR", "/kaggle/input/soda-finewebedu-1b")
OUT_DIR = os.environ.get("OUT_DIR", "/kaggle/working/results/scaling_pilot")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "1000"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "1"))
CTX = int(os.environ.get("CTX", "2048"))
D_MODEL = int(os.environ.get("D_MODEL", "512"))
N_LAYERS = int(os.environ.get("N_LAYERS", "16"))
LR = os.environ.get("LR", "6e-4")
SEED = os.environ.get("SEED", "0")
DTYPE = os.environ.get("DTYPE", "float32")
RESUME = os.environ.get("RESUME", "1") == "1"
RESUME_FROM = os.environ.get("RESUME_FROM", "")  # optional mounted dir containing <arm>/ckpt.pt
# Mem-arm knobs (defaults preserve the pilot configuration that was actually run).
GATE_FORM = os.environ.get("GATE_FORM", "sum_rmsnorm")
ASSOC_STATE = os.environ.get("ASSOC_STATE", "16")
ASSOC_HEADS = int(os.environ.get("ASSOC_HEADS", "1"))
NODE_CHANNELS = int(os.environ.get("NODE_CHANNELS", "1"))
# Optional pair mode: run two mem-only arms with node_channels K0,K1 on GPU0/GPU1
# (for the K-channel LM comparison against the NODE_CHANNELS=1 baseline).
NODE_CHANNELS_PAIR = os.environ.get("NODE_CHANNELS_PAIR", "")
ASSOC_COUNT = os.environ.get("ASSOC_COUNT", "0") == "1"
ASSOC_COUNT_MODE = os.environ.get("ASSOC_COUNT_MODE", "learned_softplus")
ASSOC_COUNT_READOUT = os.environ.get("ASSOC_COUNT_READOUT", "log1p")
ASSOC_READOUT_SCALE = os.environ.get("ASSOC_READOUT_SCALE", "0") == "1"
ASSOC_SMALL_O_INIT = os.environ.get("ASSOC_SMALL_O_INIT", "0") == "1"
ASSOC_QK_NORM = os.environ.get("ASSOC_QK_NORM", "0") == "1"
ASSOC_VALUE_NORM = os.environ.get("ASSOC_VALUE_NORM", "0") == "1"
ASSOC_INPUT_NORM = os.environ.get("ASSOC_INPUT_NORM", "0") == "1"
LOCAL_ATTN_BLOCK = os.environ.get("LOCAL_ATTN_BLOCK", "0")
PREFIX_ATTENTION = os.environ.get("PREFIX_ATTENTION", "0") == "1"
BLOCK_READOUT = os.environ.get("BLOCK_READOUT", "0") == "1"
MAX_GRAD_NORM_SKIP = os.environ.get("MAX_GRAD_NORM_SKIP", "0")

COMMON = [
    PY, "scripts/train.py",
    "--data_dir", DATA_DIR,
    "--device", "cuda", "--dtype", DTYPE,
    "--ctx", str(CTX), "--batch_size", str(BATCH_SIZE),
    "--grad_accum", str(GRAD_ACCUM),
    "--max_steps", str(MAX_STEPS),
    "--eval_interval", "100", "--eval_iters", "20",
    "--lr", LR, "--wd", "0.1", "--warmup_frac", "0.01",
    "--min_lr_frac", "0.1", "--clip", "1.0",
    "--max_grad_norm_skip", MAX_GRAD_NORM_SKIP,
    "--seed", SEED,
]

MEM_EXTRA = []
if int(LOCAL_ATTN_BLOCK) > 0:
    MEM_EXTRA += ["--local_attn_block", str(LOCAL_ATTN_BLOCK)]
if PREFIX_ATTENTION:
    MEM_EXTRA += ["--prefix_attention"]
if BLOCK_READOUT:
    MEM_EXTRA += ["--block_readout"]
if ASSOC_COUNT:
    MEM_EXTRA += ["--associative_mem_count",
                  "--associative_mem_count_mode", ASSOC_COUNT_MODE,
                  "--associative_mem_count_readout", ASSOC_COUNT_READOUT]
if ASSOC_READOUT_SCALE:
    MEM_EXTRA += ["--associative_mem_readout_scale"]
if ASSOC_SMALL_O_INIT:
    MEM_EXTRA += ["--associative_mem_small_o_init"]
if ASSOC_QK_NORM:
    MEM_EXTRA += ["--associative_mem_qk_norm"]
if ASSOC_VALUE_NORM:
    MEM_EXTRA += ["--associative_mem_value_norm"]
if ASSOC_INPUT_NORM:
    MEM_EXTRA += ["--associative_mem_input_norm"]
if ASSOC_HEADS != 1:
    MEM_EXTRA += ["--associative_mem_heads", str(ASSOC_HEADS)]
MEM_BASE_EXTRA = list(MEM_EXTRA)


def mem_args(arm_name, node_channels):
    extra = list(MEM_BASE_EXTRA)
    if int(node_channels) != 1:
        extra += ["--node_channels", str(int(node_channels))]
    return [
        "--model", "gt",
        "--out_dir", os.path.join(OUT_DIR, arm_name),
        "--d_model", str(D_MODEL), "--n_layers", str(N_LAYERS),
        "--gate_form", GATE_FORM,
        "--associative_mem_state", str(ASSOC_STATE), "--associative_mem_mode", "global",
        "--leaf_mlp_hidden", str(2 * D_MODEL),
        "--gate_mlp_hidden", str(2 * D_MODEL),
    ] + extra


if NODE_CHANNELS_PAIR:
    ks = [int(x) for x in NODE_CHANNELS_PAIR.split(",") if x.strip()][:2]
    if len(ks) != 2:
        raise SystemExit(f"NODE_CHANNELS_PAIR must be K0,K1; got {NODE_CHANNELS_PAIR!r}")
    ARMS = {f"k{k}": {"gpu": str(i), "args": mem_args(f"k{k}", k)} for i, k in enumerate(ks)}
else:
    ARMS = {
        "mem": {"gpu": "0", "args": mem_args("mem", NODE_CHANNELS)},
        "transformer": {
            "gpu": "1",
            "args": [
                "--model", "b1",
                "--out_dir", os.path.join(OUT_DIR, "transformer"),
                "--d_model", "768", "--n_layers", str(N_LAYERS),
                "--n_heads", "12",
            ],
        },
    }


def run_arm(name, spec):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = spec["gpu"]
    env["PYTHONPATH"] = "src"
    cmd = COMMON + spec["args"]
    arm_dir = spec["args"][spec["args"].index("--out_dir") + 1]
    ckpt = os.path.join(arm_dir, "ckpt.pt")
    if RESUME and not os.path.exists(ckpt) and RESUME_FROM:
        src = os.path.join(RESUME_FROM, name)
        if os.path.isdir(src):
            os.makedirs(arm_dir, exist_ok=True)
            for fn in ["ckpt.pt", "best.pt", "train_log.jsonl", "summary.json"]:
                s = os.path.join(src, fn)
                d = os.path.join(arm_dir, fn)
                if os.path.exists(s) and not os.path.exists(d):
                    shutil.copy2(s, d)
                    print(f"[{name}] copied resume file {fn} from {s}", flush=True)
        else:
            print(f"[{name}] RESUME_FROM set but no dir {src}", flush=True)
    if RESUME and os.path.exists(ckpt):
        cmd += ["--resume", ckpt]
    os.makedirs(os.path.join(OUT_DIR, name), exist_ok=True)
    log_path = os.path.join(OUT_DIR, f"{name}.log")
    print(f"[{name}] gpu={spec['gpu']} log={log_path}", flush=True)
    print(f"[{name}] cmd={' '.join(cmd)}", flush=True)
    with open(log_path, "w") as logf:
        p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            logf.write(line); logf.flush()
            print(f"[{name}] {line}", end="", flush=True)
        rc = p.wait()
    print(f"[{name}] exit={rc}", flush=True)
    return rc


def main():
    global RESUME_FROM
    os.makedirs(OUT_DIR, exist_ok=True)
    # Auto-detect mounted kernel output for resume (Kaggle kernel_sources mount).
    if RESUME and not RESUME_FROM:
        # Expected layout: /kaggle/input/<src>/results/scaling_pilot_bs2_ga8/<arm>/ckpt.pt
        cand = os.path.join("/kaggle/input", "sodacan", "results", os.path.basename(OUT_DIR))
        if os.path.isdir(cand):
            RESUME_FROM = cand
        else:
            # Fallback: search for any mounted copy matching our OUT_DIR basename.
            base = os.path.basename(OUT_DIR)
            for root, dirs, files in os.walk("/kaggle/input"):
                if os.path.basename(root) == base and "mem" in dirs and "transformer" in dirs:
                    RESUME_FROM = root
                    break
    print(f"== scaling kaggle run ==", flush=True)
    print(f"repo={REPO} data={DATA_DIR} out={OUT_DIR} steps={MAX_STEPS} dtype={DTYPE} resume_from={RESUME_FROM}", flush=True)
    threads = []
    results = {}
    def wrap(name, spec):
        results[name] = run_arm(name, spec)
    for name, spec in ARMS.items():
        t = threading.Thread(target=wrap, args=(name, spec), daemon=True)
        t.start(); threads.append(t)
    for t in threads:
        t.join()
    print(f"== done results={results} ==", flush=True)
    sys.exit(0 if all(v == 0 for v in results.values()) else 1)


if __name__ == "__main__":
    main()
