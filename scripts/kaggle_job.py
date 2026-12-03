#!/usr/bin/env python3
"""Generic Kaggle job engine.

Reads scripts/kaggle_job.json from the repo (pulled fresh by the notebook).
Set "job" to:
  - "smoke": verify dataset + torch/cuda + tiny 2-GPU train sanity
  - "scaling_pilot": run run_scaling_kaggle.py with config
  - "command": run shell command from config["command"]
"""
import json, os, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(REPO, "scripts", "kaggle_job.json")

def sh(cmd, **kw):
    print(f"$ {cmd}", flush=True)
    return subprocess.call(cmd, shell=True, cwd=kw.get("cwd", REPO), env=kw.get("env"))

def resolve_data_dir(data_dir):
    if os.path.exists(os.path.join(data_dir, "train.bin")):
        return data_dir
    # Kaggle may mount datasets at /kaggle/input/<slug>, /kaggle/input/datasets/<owner>/<slug>, etc.
    candidates = [data_dir]
    for root in ["/kaggle/input", "/kaggle/input/datasets"]:
        if not os.path.isdir(root):
            continue
        for dirpath, dirs, files in os.walk(root):
            if "train.bin" in files:
                candidates.append(dirpath)
    for c in candidates:
        if os.path.exists(os.path.join(c, "train.bin")):
            if c != data_dir:
                print(f"resolved DATA_DIR: {data_dir} -> {c}", flush=True)
            return c
    return data_dir


def smoke(cfg):
    d = cfg.get("smoke", {})
    data = resolve_data_dir(d.get("data_dir", "/kaggle/input/soda-1b-finewebedu"))
    for fn in ["train.bin", "val.bin"]:
        p = os.path.join(data, fn)
        print(f"{p}: {'OK '+str(os.path.getsize(p))+' bytes' if os.path.exists(p) else 'MISSING'}", flush=True)
    sh(f"{sys.executable} -c \"import torch; print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'gpus',torch.cuda.device_count())\"")
    env = os.environ.copy()
    env.update({
        "DATA_DIR": data,
        "OUT_DIR": d.get("out_dir","/kaggle/working/results/smoke"),
        "MAX_STEPS": str(d.get("max_steps",2)),
        "BATCH_SIZE": str(d.get("batch_size",2)),
        "CTX": str(d.get("ctx",64)),
        "D_MODEL": str(d.get("d_model",64)),
        "N_LAYERS": str(d.get("n_layers",2)),
        "RESUME": "0",
    })
    rc = sh(f"{sys.executable} scripts/run_scaling_kaggle.py", env=env)
    sys.exit(rc)

def scaling_pilot(cfg):
    d = dict(cfg.get("scaling_pilot", {}))
    if "DATA_DIR" in d:
        d["DATA_DIR"] = resolve_data_dir(d["DATA_DIR"])
    elif "data_dir" in d:
        d["DATA_DIR"] = resolve_data_dir(d.pop("data_dir"))
    else:
        d["DATA_DIR"] = resolve_data_dir("/kaggle/input/soda-1b-finewebedu")
    env = os.environ.copy()
    for k,v in d.items():
        env[k.upper()] = str(v)
    sys.exit(sh(f"{sys.executable} scripts/run_scaling_kaggle.py", env=env))

def main():
    with open(CFG_PATH) as f:
        cfg = json.load(f)
    job = cfg.get("job","smoke")
    print(f"== kaggle_job: {job} ==", flush=True)
    if job == "smoke":
        smoke(cfg)
    elif job == "scaling_pilot":
        scaling_pilot(cfg)
    elif job == "command":
        sys.exit(sh(cfg.get("command","echo no command")))
    else:
        print(f"unknown job {job}", flush=True); sys.exit(2)

if __name__ == "__main__":
    main()
