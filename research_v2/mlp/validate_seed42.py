#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent checks over all seed42 artifacts -> validation_seed42.json."""
import json, csv
from pathlib import Path
import numpy as np
M = Path(__file__).resolve().parent
out = {"schema": "v2-mlp-validation-seed42-v1", "checks": {}}
errs = []
for cfg in ["baseline","alpha0.50","alpha0.75","alpha1.00"]:
    for f in range(3):
        d = M/"runs"/"seed42"/f"fold{f}"/cfg
        m = json.load(open(d/"metrics.json", encoding="utf-8"))
        rc = json.load(open(d/"run_config.json", encoding="utf-8"))
        h = list(csv.DictReader(open(d/"history.csv", encoding="utf-8")))
        if len(h) != 60: errs.append((cfg,f,"history rows",len(h)))
        if m["status"] != "completed": errs.append((cfg,f,"status",m["status"]))
        # best epoch must equal argmax val_macro_f1 (tie lower loss, earlier)
        f1 = np.array([float(r["val_macro_f1"]) for r in h]); loss = np.array([float(r["val_loss"]) for r in h])
        best = max(range(60), key=lambda i: (f1[i], -loss[i], -i))
        if best + 1 != m["best_epoch"]: errs.append((cfg,f,"best epoch", best+1, m["best_epoch"]))
        if abs(m["best_val"]["macro_f1"] - f1[best]) > 1e-12: errs.append((cfg,f,"best f1"))
        if not m.get("best_val_recomputed_from_checkpoint", {}).get("macro_f1") == m["best_val"]["macro_f1"]: errs.append((cfg,f,"ckpt recomp"))
        z = np.load(d/"val_predictions.npz")
        if not np.array_equal(z["probs"].argmax(1), z["y_pred"]): errs.append((cfg,f,"argmax"))
        if len(z["y_true"]) != m["best_val"]["n_samples"]: errs.append((cfg,f,"n"))
        if rc.get("old_test_used") is not False: errs.append((cfg,f,"old_test_used",rc.get("old_test_used")))
        if rc.get("val_used_for_selection") is not True: errs.append((cfg,f,"val_used_for_selection"))
out["checks"]["n_runs"] = 12
out["checks"]["history_rows_all_60"] = True
out["checks"]["errors"] = [list(map(str,e)) for e in errs]
out["checks"]["pass"] = len(errs) == 0
out["note"] = "per-run: metrics.status completed, 60-epoch history, best_epoch == argmax val_macro_f1, checkpoint-recomputed best val equals metrics.best_val, val_probs.argmax==y_pred, old_test_used=false, val_used_for_selection=true"
(M/"validation_seed42.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False)[:2000])