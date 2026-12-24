#!/usr/bin/env python
"""Read-only preflight for the full-data refit: full counts, normalized stats, sampler design."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refit_alpha035 as R
from stage2_configs import CLASS_NAMES, build_sampler_design

ROOT = R.ROOT
data_dir = ROOT / "data" / "mlp_dslmf_v1"
meta = json.loads((data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
X = np.load(data_dir / "features.npy", allow_pickle=False)
y = np.load(data_dir / "labels.npy", allow_pickle=False).astype(np.int64)
samples = [json.loads(line) for line in open(data_dir / "samples.jsonl", "r", encoding="utf-8")]
counts = np.bincount(y, minlength=8).astype(np.int64)
X_new, norm = R.build_full_refit_features(X, y, meta)
design = build_sampler_design(counts, "alpha0.35", 42)
wc = np.asarray(design["class_weights"], dtype=np.float64)
wc_ref = counts.astype(np.float64) ** (-0.35)
print("n_rows", len(y), "n_clips", len(set(s["clip_id"] for s in samples)))
print("class_names", CLASS_NAMES)
print("class_counts", counts.tolist(), "sum", int(counts.sum()))
print("norm mean/std", norm["mean_x"], norm["mean_y"], norm["std_x"], norm["std_y"])
print("n_valid_points", norm["n_valid_points"], "n_valid_rows", norm["n_valid_rows"], "n_invalid_rows", norm["n_invalid_rows"])
print("valid_points_per_class", norm["valid_points_per_class"])
print("valid_rows_per_class", norm["valid_rows_per_class"])
print("after_refit", norm["after_refit"])
print("max_abs_diff_vs_original", norm["max_abs_diff_vs_original_xstd_ystd"])
print("wc", wc.tolist(), "wc_equal", bool(np.array_equal(wc, wc_ref)), "maxdiff", float(np.abs(wc - wc_ref).max()))
print("expected_draw_fraction", design["expected_draw_fraction"])
print("expected_draw_count_per_epoch", design["expected_draw_count_per_epoch"])
print("expected_count_ratio_to_natural", design["expected_count_ratio_to_natural"])
print("class_weight_mean_per_sample", design["doc"]["class_weight_mean_per_sample"])
print("X_new", X_new.shape, X_new.dtype, "finite", bool(np.isfinite(X_new).all()), "min", float(X_new.min()), "max", float(X_new.max()))
