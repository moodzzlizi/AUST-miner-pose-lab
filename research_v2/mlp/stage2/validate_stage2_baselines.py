#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Validate stage-B baseline runs (seeds 43,44) produced with the frozen stage-1 baseline trainer."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

STAGE2 = Path(__file__).resolve().parent
MLP = STAGE2.parent
ROOT = MLP.parents[1]
ALLOWED_DIFF = {"args", "best_epoch", "early_stopped", "elapsed_sec", "epochs_completed", "finished_utc", "seed", "started_utc", "status"}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="43,44")
    ap.add_argument("--out", default=str(STAGE2 / "validation_stage2_baselines_B.json"))
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    proto = json.load(open(ROOT / "research_v2" / "protocol" / "mlp_folds.json", encoding="utf-8"))
    labels = np.load(ROOT / "data" / "mlp_dslmf_v1" / "labels.npy", allow_pickle=False)
    errs = []; runs = []
    for seed in seeds:
        for f in range(3):
            d = STAGE2 / "runs" / f"seed{seed}" / f"fold{f}" / "baseline"
            tag = (seed, "baseline", f)
            for fn in ["run_config.json", "metrics.json", "history.csv", "val_predictions.npz", "best_model.pth"]:
                if not (d / fn).is_file(): errs.append([*map(str, tag), "missing", fn])
            if not (d / "metrics.json").is_file(): continue
            m = json.load(open(d / "metrics.json", encoding="utf-8"))
            rc = json.load(open(d / "run_config.json", encoding="utf-8"))
            ref = json.load(open(MLP / "runs" / "seed42" / f"fold{f}" / "baseline" / "run_config.json", encoding="utf-8"))
            h = list(csv.DictReader(open(d / "history.csv", encoding="utf-8")))
            if m.get("status") != "completed": errs.append([*map(str, tag), "status", m.get("status")])
            if rc.get("format") != "v2-mlp-cv-run-v1": errs.append([*map(str, tag), "format", rc.get("format")])
            if "stage" in rc: errs.append([*map(str, tag), "unexpected stage key"])
            if rc.get("config") != "baseline" or rc.get("seed") != seed or rc.get("fold") != f: errs.append([*map(str, tag), "identity"])
            # recipe identity vs stage-1 frozen baseline (same fold): every non-run-specific field must match exactly
            ka = {k: v for k, v in rc.items() if k not in ALLOWED_DIFF}
            kb = {k: v for k, v in ref.items() if k not in ALLOWED_DIFF}
            if ka != kb:
                diff = sorted(k for k in set(ka) | set(kb) if ka.get(k) != kb.get(k))
                errs.append([*map(str, tag), "recipe diff vs stage1 baseline", diff[:10]])
            aa = {k: v for k, v in rc.get("args", {}).items() if k not in {"seed", "out_dir"}}
            ab = {k: v for k, v in ref.get("args", {}).items() if k not in {"seed", "out_dir"}}
            if aa != ab: errs.append([*map(str, tag), "args diff", sorted(k for k in set(aa)|set(ab) if aa.get(k)!=ab.get(k))])
            if len(h) != 60: errs.append([*map(str, tag), "history rows", len(h)])
            f1 = np.array([float(r["val_macro_f1"]) for r in h]); vloss = np.array([float(r["val_loss"]) for r in h])
            best = max(range(len(h)), key=lambda i: (f1[i], -vloss[i], -i))
            if best + 1 != m.get("best_epoch"): errs.append([*map(str, tag), "best epoch", best + 1, m.get("best_epoch")])
            if abs(m["best_val"]["macro_f1"] - f1[best]) > 1e-12: errs.append([*map(str, tag), "best f1"])
            cr = m.get("best_val_recomputed_from_checkpoint", {})
            if abs(cr.get("macro_f1", -1) - m["best_val"]["macro_f1"]) > 1e-12 or abs(cr.get("accuracy", -1) - m["best_val"]["accuracy"]) > 1e-12: errs.append([*map(str, tag), "ckpt recompute"])
            z = np.load(d / "val_predictions.npz", allow_pickle=False)
            if len(z["y_true"]) != m["best_val"]["n_samples"]: errs.append([*map(str, tag), "n"])
            if not np.array_equal(z["probs"].argmax(1), z["y_pred"]): errs.append([*map(str, tag), "argmax"])
            if int(z["best_epoch"]) != int(m["best_epoch"]): errs.append([*map(str, tag), "npz best_epoch"])
            if not set(int(x) for x in z["row_indices"]).issubset(set(proto["val_row_indices"][str(f)])): errs.append([*map(str, tag), "val rows"])
            if not np.array_equal(z["y_true"].astype(np.int64), labels[z["row_indices"].astype(np.int64)]): errs.append([*map(str, tag), "y_true"])
            if set(np.unique(z["fold"].astype(int)).tolist()) != {f}: errs.append([*map(str, tag), "fold const"])
            for k, v in [("old_test_used", False), ("val_used_for_selection", True), ("val_distribution_changed", False), ("test_evaluated", False)]:
                if rc.get(k) is not v: errs.append([*map(str, tag), k, rc.get(k)])
            runs.append({"seed": seed, "fold": f, "best_epoch": int(m["best_epoch"]), "val_macro_f1": float(m["best_val"]["macro_f1"]), "val_accuracy": float(m["best_val"]["accuracy"]), "val_loss": float(m["best_val"]["loss"]), "elapsed_sec": m.get("elapsed_sec")})
    out = {"schema": "v2-mlp-stage2-baseline-validation-B-v1", "seeds": seeds, "n_runs_expected": len(seeds)*3, "n_runs_found": len(runs), "errors": errs, "pass": len(errs) == 0, "runs": runs,
           "note": "Stage-B baselines were trained by frozen stage-1 cv_train_mlp.py because the stage-2 trainer has no baseline branch. Recipe identity: all run_config fields other than run-specific ones equal the stage-1 seed42 baseline for the same fold; args equal except seed/out_dir. Standard checks: 60 epochs, best epoch rule, checkpoint recompute, argmax, fold membership, labels, old_test_used=false."}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pass": out["pass"], "n_runs_found": len(runs), "n_errors": len(errs), "errors": errs[:10]}, ensure_ascii=False)[:2000])
    return 0 if out["pass"] else 1

if __name__ == "__main__":
    raise SystemExit(main())