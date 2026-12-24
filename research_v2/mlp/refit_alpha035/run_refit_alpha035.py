#!/usr/bin/env python
"""Sequential orchestrator for the task-19 full-data refit (seeds 42, 43, 44).

Reads fixed epochs from epoch_derivation.json and launches refit_alpha035.py once per
seed (max one training process at a time). Logs go to logs/refit_alpha035_seed{seed}.log.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    deriv = json.loads((HERE / "epoch_derivation.json").read_text(encoding="utf-8"))
    fixed = deriv["fixed_epochs"]
    LOGS.mkdir(parents=True, exist_ok=True)
    state_path = HERE / "orchestrator_state.json"
    state = {
        "format": "v2-mlp-refit-orchestrator-state-v1",
        "task": "task-19",
        "status": "running",
        "started_utc": utc_now(),
        "seeds": seeds,
        "max_parallel": 1,
        "epoch_derivation": {"path": str(HERE / "epoch_derivation.json"), "fixed_epochs": fixed},
        "runs": {},
    }
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    t_all = time.perf_counter()
    try:
        for seed in seeds:
            epochs = int(fixed[str(seed)])
            out_dir = HERE / f"seed{seed}"
            log_path = LOGS / f"refit_alpha035_seed{seed}.log"
            cmd = [sys.executable, str(HERE / "refit_alpha035.py"), "--seed", str(seed), "--epochs", str(epochs),
                   "--out-dir", str(out_dir), "--epoch-derivation", str(HERE / "epoch_derivation.json"),
                   "--device", "cuda", "--num-threads", str(args.num_threads)]
            if args.overwrite:
                cmd.append("--overwrite")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            print(f"[orch] starting seed{seed} epochs={epochs} log={log_path}", flush=True)
            t0 = time.perf_counter()
            with open(log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdout=lf, stderr=subprocess.STDOUT)
                rc = proc.wait()
            elapsed = time.perf_counter() - t0
            entry = {"seed": seed, "epochs": epochs, "exit_code": int(rc), "elapsed_sec": round(elapsed, 3),
                     "command": cmd, "log": str(log_path), "out_dir": str(out_dir), "status": "completed" if rc == 0 else "failed"}
            state["runs"][str(seed)] = entry
            state["elapsed_sec"] = round(time.perf_counter() - t_all, 3)
            state["status"] = "running" if rc == 0 else "failed"
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[orch] seed{seed} exit={rc} elapsed={elapsed:.1f}s status={entry['status']}", flush=True)
            if rc != 0:
                raise SystemExit(f"seed{seed} failed with exit code {rc}; see {log_path}")
        state["status"] = "completed"
        state["finished_utc"] = utc_now()
        state["elapsed_sec"] = round(time.perf_counter() - t_all, 3)
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[orch] ALL DONE seeds={seeds} elapsed={state['elapsed_sec']:.1f}s", flush=True)
        return 0
    except SystemExit:
        raise
    except Exception as exc:
        state["status"] = "failed"
        state["error"] = repr(exc)
        state["elapsed_sec"] = round(time.perf_counter() - t_all, 3)
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
