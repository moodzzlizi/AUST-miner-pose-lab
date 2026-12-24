#!/usr/bin/env python
"""Stage-2 seed43/44 stage-B orchestrator (only candidates that passed seed42 + baseline).

baseline runs use the frozen stage-1 cv_train_mlp.py (uniform permutation baseline, identical
to seed42 baseline); candidates use cv_train_mlp_stage2.py. Max 2 concurrent CUDA jobs.
Outputs go to stage2/runs/seed{43,44}/fold{f}/{baseline,alpha0.35}; state in
stage2/orchestrator_state_stageB.json.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

STAGE2 = Path(__file__).resolve().parent
MLP_DIR = STAGE2.parent
ROOT = MLP_DIR.parents[1]
PY = r"D:\anaconda3.5\envs\stgcn\python.exe"


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="43,44")
    ap.add_argument("--configs", default="baseline,alpha0.35")
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--runs-dir", default=str(STAGE2 / "runs"))
    ap.add_argument("--logs-dir", default=str(STAGE2 / "logs"))
    ap.add_argument("--folds-json", default=str(ROOT / "research_v2" / "protocol" / "mlp_folds.json"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    folds = [int(f) for f in args.folds.split(",") if f.strip()]
    runs_dir, logs_dir = Path(args.runs_dir), Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in seeds:
        for cfg in configs:
            for fold in folds:
                jobs.append({"seed": seed, "config": cfg, "fold": fold,
                             "out_dir": runs_dir / f"seed{seed}" / f"fold{fold}" / cfg,
                             "log": logs_dir / f"{cfg}_seed{seed}_fold{fold}.log"})
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"; env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    running, done, failed = [], [], []
    t0 = time.time(); pending = list(jobs)
    state_path = STAGE2 / "orchestrator_state_stageB.json"
    while pending or running:
        while pending and len(running) < int(args.max_parallel):
            job = pending.pop(0)
            metrics = job["out_dir"] / "metrics.json"
            if metrics.is_file():
                try:
                    if json.load(open(metrics, "r", encoding="utf-8")).get("status") == "completed":
                        print(f"[orchB] SKIP completed {job['config']} seed{job['seed']} fold{job['fold']}", flush=True)
                        done.append(job); continue
                except Exception:
                    pass
            if job["config"] == "baseline":
                script = MLP_DIR / "cv_train_mlp.py"; cwd = MLP_DIR
            else:
                script = STAGE2 / "cv_train_mlp_stage2.py"; cwd = STAGE2
            cmd = [PY, str(script), "--fold", str(job["fold"]), "--config", job["config"],
                   "--seed", str(job["seed"]), "--out-dir", str(job["out_dir"]),
                   "--folds-json", args.folds_json, "--epochs", str(args.epochs),
                   "--device", "cuda", "--num-threads", "4"]
            job["script"] = str(script)
            lf = open(job["log"], "w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(cwd))
            job.update({"proc": p, "log_fh": lf, "started": time.time()}); running.append(job)
            print(f"[orchB] START {job['config']} seed{job['seed']} fold{job['fold']} pid={p.pid} (running={len(running)})", flush=True)
        time.sleep(2.0)
        for job in list(running):
            rc = job["proc"].poll()
            if rc is None: continue
            job["log_fh"].close(); job["elapsed"] = round(time.time() - job["started"], 1)
            running.remove(job); ok = rc == 0 and (job["out_dir"] / "metrics.json").is_file()
            (done if ok else failed).append(job)
            print(f"[orchB] {'DONE' if ok else 'FAIL'} {job['config']} seed{job['seed']} fold{job['fold']} rc={rc} elapsed={job['elapsed']}s", flush=True)
        state = {"updated_utc": utc_now(), "elapsed_sec": round(time.time() - t0, 1), "stage": "stageB",
                 "max_parallel": args.max_parallel,
                 "done": [{"config": j["config"], "seed": j["seed"], "fold": j["fold"], "elapsed": j.get("elapsed"), "script": j.get("script")} for j in done],
                 "failed": [{"config": j["config"], "seed": j["seed"], "fold": j["fold"], "elapsed": j.get("elapsed"), "log": str(j["log"])} for j in failed],
                 "running": [{"config": j["config"], "seed": j["seed"], "fold": j["fold"]} for j in running],
                 "pending": [{"config": j["config"], "seed": j["seed"], "fold": j["fold"]} for j in pending]}
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[orchB] ALL finished: done={len(done)} failed={len(failed)} wall={time.time()-t0:.1f}s", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
