#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Materialize pooled OOF npz for stage-B baselines (seeds 43,44) from the 3 fold val_predictions.
Needed only as --baseline input for protocol/oof_metrics.py; aggregator kept them in-memory only."""
import json, sys
from pathlib import Path
import numpy as np
STAGE2 = Path(__file__).resolve().parent
ROOT = STAGE2.parents[2]

def main():
    s = json.load(open(STAGE2 / "summary_stage2.json", encoding="utf-8"))
    labels = np.load(ROOT / "data" / "mlp_dslmf_v1" / "labels.npy", allow_pickle=False).astype(np.int64)
    for seed in (43, 44):
        parts = [np.load(STAGE2 / "runs" / f"seed{seed}" / f"fold{f}" / "baseline" / "val_predictions.npz", allow_pickle=False) for f in range(3)]
        idx = np.concatenate([p["row_indices"] for p in parts]); order = np.argsort(idx)
        z = {"y_true": np.concatenate([p["y_true"] for p in parts])[order].astype(np.int64),
             "y_pred": np.concatenate([p["y_pred"] for p in parts])[order].astype(np.int64),
             "probs": np.concatenate([p["probs"] for p in parts])[order].astype(np.float32),
             "row_indices": idx[order].astype(np.int64),
             "fold": np.concatenate([p["fold"] for p in parts])[order].astype(np.int64),
             "clip_ids": np.concatenate([p["clip_ids"] for p in parts])[order]}
        assert np.array_equal(np.sort(idx), np.arange(28284)) and np.array_equal(z["y_true"], labels)
        assert np.array_equal(z["probs"].argmax(1).astype(np.int64), z["y_pred"])
        out = STAGE2 / "oof" / f"baseline_seed{seed}.npz"
        np.savez_compressed(out, **z)
        p = s["oof"][str(seed)]["baseline"]["pooled"]
        a = float((z["y_pred"] == z["y_true"]).mean())
        print(seed, "acc", a, "summary acc", p["accuracy"], "| diff", a - p["accuracy"])
        assert abs(a - p["accuracy"]) < 1e-12
    print("done")

if __name__ == "__main__":
    main()