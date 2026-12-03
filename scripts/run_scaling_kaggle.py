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
import os, subprocess, sys, time, threading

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
    "--seed", SEED,
]

ARMS = {
    "mem": {
        "gpu": "0",
        "args": [
            "--model", "gt",
            "--out_dir", os.path.join(OUT_DIR, "mem"),
            "--d_model", str(D_MODEL), "--n_layers", str(N_LAYERS),
            "--gate_form", "sum_rmsnorm",
            "--associative_mem_state", "16", "--associative_mem_mode", "global",
            "--leaf_mlp_hidden", str(2 * D_MODEL),
            "--gate_mlp_hidden", str(2 * D_MODEL),
        ],
    },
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
    ckpt = os.path.join(spec["args"][spec["args"].index("--out_dir") + 1], "ckpt.pt")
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
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"== scaling kaggle run ==", flush=True)
    print(f"repo={REPO} data={DATA_DIR} out={OUT_DIR} steps={MAX_STEPS} dtype={DTYPE}", flush=True)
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
