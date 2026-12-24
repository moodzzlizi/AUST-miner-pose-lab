#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cross-check v2-mlp per-fold normalization vs protocol/fold_standardization.py."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROTO = HERE.parent / "protocol"
DATA = HERE.parent.parent / "data" / "mlp_dslmf_v1"

spec = importlib.util.spec_from_file_location("proc_foldstd", PROTO / "fold_standardization.py")
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)
spec2 = importlib.util.spec_from_file_location("my_cv", HERE / "cv_train_mlp.py")
cv = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(cv)

proto_doc = json.loads((PROTO / "mlp_fold_standardization.json").read_text(encoding="utf-8"))
folds = json.loads((PROTO / "mlp_folds.json").read_text(encoding="utf-8"))
meta = json.loads((DATA / "dataset_meta.json").read_text(encoding="utf-8"))
X = np.load(DATA / "features.npy")
y = np.load(DATA / "labels.npy")
old = ps.old_stats(meta)
out = {"schema": "v2-mlp-norm-crosscheck-v1", "per_fold": {}}
for f in range(3):
    tr = np.asarray(folds["train_row_indices"][str(f)], dtype=np.int64)
    va = np.asarray(folds["val_row_indices"][str(f)], dtype=np.int64)
    Xa, st = ps.build_fold_features(X, tr, old)
    Xb, doc = cv.build_fold_features(X, y, tr, va, meta)
    pd = proto_doc["per_fold"][str(f)]
    d = {"n_train_valid_points": doc["n_train_valid_points"],
         "proto_n_train_valid_points": pd["n_train_valid_points"],
         "my_fold_stats": {"mean_x": st["mean_x"], "std_x": st["std_x"], "mean_y": st["mean_y"], "std_y": st["std_y"]} | {"mean_x": doc["fold_train_mean"][0], "std_x": doc["fold_train_std"][0], "mean_y": doc["fold_train_mean"][1], "std_y": doc["fold_train_std"][1]},
         "proto_mean_x": pd["mean_x"], "proto_std_x": pd["std_x"], "proto_mean_y": pd["mean_y"], "proto_std_y": pd["std_y"]}
    # compare: protocol st == my doc stats
    pvals = [pd["mean_x"], pd["std_x"], pd["mean_y"], pd["std_y"]]
    myvals = [doc["fold_train_mean"][0], doc["fold_train_std"][0], doc["fold_train_mean"][1], doc["fold_train_std"][1]]
    d["abs_argmax_my_stats_vs_proto"] = float(max(abs(a - b) for a, b in zip(pvals, myvals)))
    # compare actual feature matrices
    diff = np.abs(Xa.astype(np.float64) - Xb.astype(np.float64))
    d["X_new_max_abs_diff"] = float(diff.max())
    d["X_new_equal_exactly"] = bool(np.array_equal(Xa, Xb))
    d["frac_elements_equal"] = float((Xa == Xb).mean())
    out["per_fold"][str(f)] = d
    print(f"fold{f}: max|my_stats-proto_stats|={d['abs_argmax_my_stats_vs_proto']:.3e} X_new maxdiff={d['X_new_max_abs_diff']:.3e} equal={d['X_new_equal_exactly']}")
print("ALL_OK", all(v["abs_argmax_my_stats_vs_proto"] < 1e-12 and v["X_new_max_abs_diff"] == 0 for v in out["per_fold"].values()))
(HERE / "norm_crosscheck_vs_protocol.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
