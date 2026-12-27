#!/usr/bin/env python3
"""ONE Python file. Single line. All config in scripts/flm_kaggle_config.json.

Kaggle cell (nothing else needed):
    import subprocess; subprocess.Popen(["python3", "scripts/run_flm_kaggle.py"], cwd="/kaggle/working/soda", stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

No args. No shell. No `!`. No `&`. No inline config.

Restart/resume is CORE, not optional:
  mode "resume" (default in config): skip arms with SUCCESSFUL results; re-run missing OR errored.
  mode "clean": re-run everything fresh (removes partial outputs).
  errored arms are NOT 'done'; partial results are written incrementally per arm.
  `--mode` / `--config` may override, but no args are required.
"""
import argparse, json, os, subprocess, sys, time

REPO_URL = "https://github.com/rbf22/soda.git"
DEFAULT_ARMS = ["tree", "mem", "mem_norm", "mem_hybrid",
                "mem_count_unit", "mem_norm_count_unit", "mem_hybrid_count",
                "mem+local64", "transformer"]
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flm_kaggle_config.json")

def load_config(path):
    cfg = {}
    try:
        with open(path) as f:
            cfg = json.load(f)
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"warning: could not read config {path}: {e}; using defaults", flush=True)
    return cfg

def sh(cmd, cwd=None, check=False, capture_output=False, text=False):
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=capture_output, text=text)

def ensure_repo(repo_dir, repo_url, clone, workdir):
    # No git commands here: Kaggle worker runtimes have no GitHub credentials,
    # so any git add/commit/push (or pull) would fail with authentication errors.
    # The code checkout is provided by the notebook cell (!git clone ...);
    # results are consumed from the checkout, never pushed back.
    os.makedirs(repo_dir, exist_ok=True)

def run_gpu(gpu, seeds, out, repo_dir, env_extra, log_path, python):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = "src"
    env.update(env_extra)
    env["SEEDS"] = str(seeds)  # GPU0 seeds vs GPU1 seeds!
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # log to file AND mirror to notebook stdout (tee), so you can see progress + have a log
    logf = open(log_path, "w")
    p = subprocess.Popen([python, "scripts/flm_suite.py", "--out", out],
                         cwd=repo_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    def tee(p=p, logf=logf, gpu=gpu):
        try:
            for line in p.stdout:
                logf.write(line); logf.flush()
                print(f"[GPU{gpu}] {line}", end="", flush=True)   # verbose to notebook
        except Exception:
            pass
        finally:
            logf.close()
    import threading
    threading.Thread(target=tee, daemon=True).start()
    return p

def load_rows(path):
    try:
        rows = json.load(open(path))
        return rows if isinstance(rows, list) else []
    except Exception:
        return []

def successful_arms(path):
    return {r["arm"] for r in load_rows(path) if "arm" in r and "error" not in r}

def prepare_resume(path):
    """Keep successful arms; drop errored ones so they re-run."""
    rows = load_rows(path)
    kept = [r for r in rows if "arm" in r and "error" not in r]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(kept, f, indent=2)

def merge(gpu0_path, gpu1_path, out_path, arms_order, run_params=None):
    from collections import defaultdict
    rows = load_rows(gpu0_path) + load_rows(gpu1_path)
    groups = defaultdict(list)
    for r in rows:
        if "arm" in r:
            groups[r["arm"]].append(r)
    run_params = run_params or {}
    merged = []
    for arm, rs in groups.items():
        ok = [r for r in rs if "error" not in r]
        n_errors = len(rs) - len(ok)
        # propagate params recorded by flm_suite.py
        sample = ok[0] if ok else rs[0]
        entry = {"arm": arm, "n_runs": len(ok), "n_errors": n_errors,
                 "seeds": sorted({s for r in rs for s in r.get("seeds", [])}),
                 "d_model": sample.get("d_model"), "n_layers": sample.get("n_layers"),
                 "mem_state": sample.get("mem_state"), "steps": sample.get("steps"),
                 "assoc_heads": sample.get("assoc_heads"),
                 "node_channels": sample.get("node_channels")}
        for k in ("count_N32", "count_N128", "count_N256", "mqar4", "mqar8"):
            vals = [r[k] for r in ok if k in r and isinstance(r[k], (int, float))]
            entry[k] = round(sum(vals) / len(vals), 4) if vals else None
            entry[k + "_n"] = len(vals)  # how many seeds produced this number
        per_seed = {}
        for r in ok:
            for k, v in r.get("per_seed", {}).items():
                per_seed.setdefault(k, []).extend(v)
        if per_seed:
            entry["per_seed"] = per_seed
        errs = [r["error"] for r in rs if "error" in r]
        if errs and not ok:
            entry["error"] = errs[0]
        # encode output with parameters + correctness check
        checks = {
            "no_errors": n_errors == 0,
            "has_runs": len(ok) >= 1,
            "metrics_present": all(entry.get(k) is not None for k in ("count_N32", "count_N128", "count_N256")),
            "params_match": (entry["d_model"] in (None, run_params.get("d_model"))
                             and entry["n_layers"] in (None, run_params.get("n_layers"))
                             and entry["mem_state"] in (None, run_params.get("mem_state"))
                             and entry["steps"] in (None, run_params.get("steps"))),
        }
        entry["checks"] = checks
        entry["correct"] = all(checks.values())
        merged.append(entry)
    order = {a: i for i, a in enumerate(arms_order)}
    merged.sort(key=lambda r: order.get(r["arm"], 999))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    output = {"run_params": run_params, "n_arms": len(merged),
              "all_correct": all(r.get("correct") for r in merged), "arms": merged}
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    return output

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG_PATH)
    ap.add_argument("--mode", choices=["clean", "resume"], default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)

    repo_dir = cfg.get("repo_dir", "/kaggle/working/soda")
    workdir = cfg.get("workdir", "/kaggle/working")
    repo_url = cfg.get("repo_url", REPO_URL)
    clone = bool(cfg.get("clone", True))
    # Resume is CORE and DEFAULT. 'clean' is NOT a default; only explicit.
    mode = args.mode or cfg.get("mode", "resume")  # resume is DEFAULT; clean only explicit
    arms = cfg.get("arms", DEFAULT_ARMS)
    results_dir_name = cfg.get("results_dir", "results")

    steps = cfg.get("steps", 5000)
    nb = cfg.get("nb", 20)
    d_model = cfg.get("d_model", 128)
    n_layers = cfg.get("n_layers", 4)
    mem_state = cfg.get("mem_state", 16)
    ctx = cfg.get("ctx", 1024)
    gate_form = cfg.get("gate_form", "sum_rmsnorm")
    mem_mode = cfg.get("mem_mode", "global")
    seeds_gpu0 = cfg.get("seeds_gpu0", "0,1")
    seeds_gpu1 = cfg.get("seeds_gpu1", "2,3")

    repo_dir = os.path.abspath(repo_dir)
    ensure_repo(repo_dir, repo_url, clone, workdir)

    results_dir = os.path.join(repo_dir, results_dir_name)
    os.makedirs(results_dir, exist_ok=True)
    gpu0_path = os.path.join(results_dir, "flm_suite_gpu0.json")
    gpu1_path = os.path.join(results_dir, "flm_suite_gpu1.json")
    out_path = os.path.join(results_dir, "flm_suite.json")

    env_extra = {
        "STEPS": str(steps), "NB": str(nb), "D_MODEL": str(d_model),
        "N_LAYERS": str(n_layers), "MEM_STATE": str(mem_state), "CTX": str(ctx),
        "GATE_FORM": str(gate_form), "MEM_MODE": str(mem_mode),
        "ARMS_ORDER": json.dumps(arms),
        "ASSOC_QK_NORM": str(int(bool(cfg.get("assoc_qk_norm", False)))),
        "ASSOC_VALUE_NORM": str(int(bool(cfg.get("assoc_value_norm", False)))),
        "ASSOC_INPUT_NORM": str(int(bool(cfg.get("assoc_input_norm", False)))),
        "ASSOC_HEADS": str(int(cfg.get("assoc_heads", 1))),
        "BLOCK_READOUT": str(int(bool(cfg.get("block_readout", False)))),
        "NODE_CHANNELS": str(int(cfg.get("node_channels", 1))),
    }

    # ---- restart handling (CORE) ----
    if mode == "resume":
        prepare_resume(gpu0_path)
        prepare_resume(gpu1_path)
        print("restart mode: resume (skip successful, re-run missing OR errored)", flush=True)
    else:
        for p in (gpu0_path, gpu1_path, out_path):
            if os.path.exists(p):
                os.remove(p)
        print("restart mode: clean (re-run all)", flush=True)

    python = sys.executable

    print(f"== FLM single-file runner (config={args.config}) ==", flush=True)
    print("(child flm_suite.py output is tee-d to notebook AND written to results/flm_suite_gpu*.log)", flush=True)
    print(f"STEPS={steps} d={d_model} n={n_layers} mem={mem_state} ctx={ctx} NB={nb} "
          f"gate={gate_form} mem_mode={mem_mode} seeds {seeds_gpu0}|{seeds_gpu1} on 2 GPUs", flush=True)
    print(f"arms (ordered): {', '.join(arms)}", flush=True)

    p0 = run_gpu(0, seeds_gpu0, gpu0_path, repo_dir, env_extra, os.path.join(results_dir, "flm_suite_gpu0.log"), python)
    p1 = run_gpu(1, seeds_gpu1, gpu1_path, repo_dir, env_extra, os.path.join(results_dir, "flm_suite_gpu1.log"), python)
    rc0 = p0.wait(); rc1 = p1.wait()
    print(f"GPU0 rc={rc0}  GPU1 rc={rc1}", flush=True)
    # drain tee threads so logs/results are flushed before merging
    time.sleep(0.2)

    run_params = {"steps": steps, "nb": nb, "d_model": d_model, "n_layers": n_layers,
                  "mem_state": mem_state, "ctx": ctx, "gate_form": gate_form, "mem_mode": mem_mode,
                  "assoc_qk_norm": bool(cfg.get("assoc_qk_norm", False)),
                  "assoc_value_norm": bool(cfg.get("assoc_value_norm", False)),
                  "assoc_input_norm": bool(cfg.get("assoc_input_norm", False)),
                  "assoc_heads": cfg.get("assoc_heads", 1),
                  "block_readout": bool(cfg.get("block_readout", False)),
                  "node_channels": int(cfg.get("node_channels", 1)),
                  "mode": mode, "seeds_gpu0": seeds_gpu0, "seeds_gpu1": seeds_gpu1}
    merged = merge(gpu0_path, gpu1_path, out_path, arms, run_params=run_params)
    print(f"\nmerged -> {out_path}", flush=True)
    print(f"all_correct={merged['all_correct']} n_arms={merged['n_arms']}", flush=True)
    for r in merged["arms"]:
        print(f"  {r['arm']:22s} correct={r.get('correct')} n={r.get('n_runs')} err={r.get('n_errors')} "
              f"cN32={r.get('count_N32')} cN128={r.get('count_N128')} cN256={r.get('count_N256')} mqar8={r.get('mqar8')}", flush=True)
    print(f"[bench] merged_all_arms_json={json.dumps(merged)}", flush=True)

    print("done", flush=True)

if __name__ == "__main__":
    main()
