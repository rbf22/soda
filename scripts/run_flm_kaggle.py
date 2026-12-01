#!/usr/bin/env python3
"""ONE Python file. Clone/pull, run all FLM arms in order on 2 GPUs, merge, push.

Kaggle cell:
    !python3 scripts/run_flm_kaggle.py            # uses /kaggle/working/soda, or clones

Local:
    python3 scripts/run_flm_kaggle.py --workdir /path/to --repo_dir /path/to/soda

Restart:
    --clean   re-run everything fresh (default)
    --resume  skip arms that already have SUCCESSFUL results; re-run missing OR errored
"""
import argparse, json, os, shutil, subprocess, sys

REPO_URL = "https://github.com/rbf22/soda.git"

ARMS = ["tree", "mem", "mem_global", "mem_norm", "mem_hybrid",
        "mem_count_unit", "mem_norm_count_unit", "mem_hybrid_count",
        "mem+local64", "transformer"]

def sh(cmd, cwd=None, check=False, env=None):
    return subprocess.run(cmd, cwd=cwd, check=check, env=env)

def ensure_repo(repo_dir, clone=True):
    gitdir = os.path.join(repo_dir, ".git")
    if not os.path.isdir(gitdir):
        if not clone:
            raise RuntimeError(f"no repo at {repo_dir}")
        parent = os.path.dirname(repo_dir.rstrip("/")) or "."
        os.makedirs(parent, exist_ok=True)
        sh(["git", "clone", REPO_URL, repo_dir], check=True)
    else:
        sh(["git", "-C", repo_dir, "pull", "origin", "main"], check=False)

def run_gpu(gpu, seeds, out, repo_dir, cfg, log_path, python):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = "src"
    env.update({
        "STEPS": str(cfg["steps"]), "SEEDS": seeds, "NB": str(cfg["nb"]),
        "D_MODEL": str(cfg["d_model"]), "N_LAYERS": str(cfg["n_layers"]),
        "MEM_STATE": str(cfg["mem_state"]), "CTX": str(cfg["ctx"]),
    })
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(log_path, "w") as logf:
        p = subprocess.Popen([python, "scripts/flm_suite.py", "--out", out],
                             cwd=repo_dir, env=env, stdout=logf, stderr=subprocess.STDOUT)
    return p

def successful_arms(path):
    """Arms already in `path` WITHOUT 'error'. Errored arms are NOT 'done'."""
    try:
        rows = json.load(open(path))
        return {r["arm"] for r in rows if "arm" in r and "error" not in r}
    except Exception:
        return set()

def merge(gpu0_path, gpu1_path, out_path):
    def load(p):
        try:
            return json.load(open(p))
        except Exception:
            return []
    rows = load(gpu0_path) + load(gpu1_path)
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        if "arm" not in r:
            continue
        groups[r["arm"]].append(r)
    merged = []
    for arm, rs in groups.items():
        ok = [r for r in rs if "error" not in r]
        entry = {"arm": arm, "n_runs": len(ok), "n_errors": len(rs) - len(ok),
                 "seeds": sorted({s for r in rs for s in r.get("seeds", [])})}
        for k in ("count_N32", "count_N128", "count_N256", "mqar4", "mqar8"):
            vals = [r[k] for r in ok if k in r and isinstance(r[k], (int, float))]
            entry[k] = round(sum(vals) / len(vals), 4) if vals else None
        errs = [r["error"] for r in rs if "error" in r]
        if errs and not ok:
            entry["error"] = errs[0]
        merged.append(entry)
    order = {a: i for i, a in enumerate(ARMS)}
    merged.sort(key=lambda r: order.get(r["arm"], 999))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2)
    return merged

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_dir", default="/kaggle/working/soda")
    ap.add_argument("--workdir", default="/kaggle/working")
    ap.add_argument("--clone", action="store_true", default=True)
    ap.add_argument("--no_clone", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--clean", action="store_true", default=True, help="re-run everything fresh (default)")
    ap.add_argument("--resume", action="store_true", help="skip arms with successful results; re-run missing/errored")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--nb", type=int, default=20)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--mem_state", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--seeds_gpu0", default="0,1")
    ap.add_argument("--seeds_gpu1", default="2,3")
    args = ap.parse_args()

    repo_dir = args.repo_dir
    if not os.path.isdir(os.path.join(repo_dir, ".git")):
        try:
            os.makedirs(args.workdir, exist_ok=True)
        except OSError:
            pass
    ensure_repo(repo_dir, clone=args.clone and not args.no_clone)

    results_dir = os.path.join(repo_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    gpu0_path = os.path.join(results_dir, "flm_suite_gpu0.json")
    gpu1_path = os.path.join(results_dir, "flm_suite_gpu1.json")
    out_path = os.path.join(results_dir, "flm_suite.json")

    cfg = dict(steps=args.steps, nb=args.nb, d_model=args.d_model,
               n_layers=args.n_layers, mem_state=args.mem_state, ctx=args.ctx)

    # ---- restart handling ----
    if args.resume and not args.clean:
        # skip successful arms: pass a pre-populated results file to flm_suite.py
        for path in (gpu0_path, gpu1_path):
            if os.path.exists(path):
                # keep successful arms, drop errored ones so they re-run
                try:
                    rows = json.load(open(path))
                    kept = [r for r in rows if "arm" in r and "error" not in r]
                    with open(path, "w") as f:
                        json.dump(kept, f, indent=2)
                except Exception:
                    pass
    else:
        # clean re-run: remove partial outputs
        for path in (gpu0_path, gpu1_path, out_path):
            if os.path.exists(path):
                os.remove(path)

    python = sys.executable

    print(f"== FLM Kaggle: STEPS={args.steps} d={args.d_model} n={args.n_layers} mem={args.mem_state} ctx={args.ctx} "
          f"NB={args.nb} seeds {args.seeds_gpu0}|{args.seeds_gpu1} on 2 GPUs ==", flush=True)
    print(f"arms (ordered, pairs on GPU0/GPU1): {', '.join(ARMS)}", flush=True)
    print(f"restart mode: {'resume (skip successful, re-run missing/errored)' if args.resume else 'clean (re-run all)'}", flush=True)

    p0 = run_gpu(0, args.seeds_gpu0, gpu0_path, repo_dir, cfg, os.path.join(results_dir, "flm_suite_gpu0.log"), python)
    p1 = run_gpu(1, args.seeds_gpu1, gpu1_path, repo_dir, cfg, os.path.join(results_dir, "flm_suite_gpu1.log"), python)
    rc0 = p0.wait(); rc1 = p1.wait()
    print(f"GPU0 rc={rc0}  GPU1 rc={rc1}", flush=True)

    merged = merge(gpu0_path, gpu1_path, out_path)
    print(f"\nmerged -> {out_path}", flush=True)
    for r in merged:
        print(f"  {r['arm']:22s} cN32={r.get('count_N32')} cN128={r.get('count_N128')} cN256={r.get('count_N256')} "
              f"mqar4={r.get('mqar4')} mqar8={r.get('mqar8')} n={r.get('n_runs')} err={r.get('n_errors')}", flush=True)

    if args.push:
        sh(["git", "-C", repo_dir, "add", "results/flm_suite.json", "results/flm_suite_gpu0.json",
            "results/flm_suite_gpu1.json", "results/flm_suite_gpu0.log", "results/flm_suite_gpu1.log"])
        sh(["git", "-C", repo_dir, "-c", "user.name=soda agent", "-c", "user.email=agent@soda.local",
            "commit", "-m", "FLM Kaggle results (run_flm_kaggle.py)"])
        sh(["git", "-C", repo_dir, "push", "origin", "main"])

    print("done", flush=True)

if __name__ == "__main__":
    main()
