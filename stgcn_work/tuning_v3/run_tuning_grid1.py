import csv, json, os, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(r"D:\kuangshan\stgcn_work\tuning_v3")
PY = r"D:\anaconda3.5\envs\stgcn\python.exe"
TRAIN = ROOT / "train_tune.py"
FOLDS = [ROOT / "folds" / f"fold{i}" for i in range(3)]
OUTROOT = ROOT / "cv_grid1"
SEED = 42

CONFIGS = {
    "NB0": {},
    "LS05": {"label_smoothing": 0.05},
    "LS10": {"label_smoothing": 0.10},
    "AUG": {"augment": True},
    "AUG_LS05": {"augment": True, "label_smoothing": 0.05},
    "DROP3_WD5": {"dropout": 0.3, "weight_decay": 5e-4},
    "AUG_DROP3_WD5": {"augment": True, "dropout": 0.3, "weight_decay": 5e-4},
    "AUG_LS05_DROP3_WD5": {"augment": True, "label_smoothing": 0.05, "dropout": 0.3, "weight_decay": 5e-4},
    "MILD": {"class_weighting": "mild"},
    "MILD_LS05_AUG": {"class_weighting": "mild", "label_smoothing": 0.05, "augment": True},
    "C1N": {"variant": "C1N"},
    "C2N": {"variant": "C2N"},
}

def argv_for(cfg, fold, outdir):
    a = [PY, str(TRAIN), "--fold-dir", str(FOLDS[fold]), "--seed", str(SEED),
         "--epochs", "30", "--batch-size", "32", "--lr", "0.001", "--device", "cuda",
         "--out-dir", str(outdir)]
    opts = CONFIGS[cfg]
    a += ["--variant", opts.get("variant", "B0")]
    a += ["--weight-decay", str(opts.get("weight_decay", 1e-4))]
    a += ["--label-smoothing", str(opts.get("label_smoothing", 0.0))]
    a += ["--dropout", str(opts.get("dropout", 0.0))]
    a += ["--class-weighting", opts.get("class_weighting", "none")]
    if opts.get("augment"):
        a += ["--augment"]
    return a

def mkjob(cfg, fold):
    out = OUTROOT / cfg / f"fold{fold}"
    log = OUTROOT / "logs" / f"{cfg}__fold{fold}.log"
    return {"config": cfg, "fold": fold, "out_dir": str(out), "log": str(log), "argv": argv_for(cfg, fold, out)}

jobs = [mkjob(c, f) for c in CONFIGS for f in range(3)]
OUTROOT.mkdir(parents=True, exist_ok=True)
(OUTROOT / "logs").mkdir(parents=True, exist_ok=True)
if any(Path(j["out_dir"]).exists() for j in jobs):
    raise SystemExit("refuse to overwrite existing grid output")
(OUTROOT / "grid_manifest.json").write_text(json.dumps({"schema": "stgcn-tuning-grid-v1", "seed": SEED, "configs": CONFIGS, "jobs": jobs}, ensure_ascii=False, indent=2), encoding="utf-8")

def run_job(j):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    t0 = time.time()
    with open(j["log"], "w", encoding="utf-8") as h:
        p = subprocess.run(j["argv"], stdout=h, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env, timeout=1200)
    j2 = dict(j)
    j2.update({"rc": p.returncode, "elapsed_s": round(time.time() - t0, 3)})
    (OUTROOT / "progress" / f"{j['config']}__fold{j['fold']}.json").write_text(json.dumps(j2), encoding="utf-8")
    return j2

(OUTROOT / "progress").mkdir(exist_ok=True)
started = time.time()
results = []
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(run_job, j) for j in jobs]
    for n, fut in enumerate(as_completed(futs), 1):
        try:
            r = fut.result()
        except Exception as e:
            print("JOB ERROR", repr(e), flush=True)
            continue
        results.append(r)
        print(f"[{n:02d}/{len(jobs)}] rc={r['rc']} {r['config']} fold{r['fold']} elapsed={r['elapsed_s']}s", flush=True)

(OUTROOT / "job_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("grid elapsed", round(time.time() - started, 1), flush=True)
