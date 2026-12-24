#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reconstruct raw MLP logits for all 28284 OOF rows from the saved best fold checkpoints.

Why: mlp/oof/*.npz only store probabilities.  To test genuine logit-space
fusion (weighted average of raw logits, then softmax), rebuild X_val for each
fold with the frozen protocol normalization (read-only import from cv_train_mlp)
and run the best checkpoint through forward_logits.  The reconstructed softmax
must equal the stored OOF probabilities (asserted); only our own postprocess/
dir is written.
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys
sys.dont_write_bytecode = True

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
MLP_DIR = RESEARCH / "mlp"
DATA_DIR = ROOT / "data" / "mlp_dslmf_v1"
PROTOCOL_DIR = RESEARCH / "protocol"
FOLDS_JSON = PROTOCOL_DIR / "mlp_folds.json"
OUT_NPZ = HERE / "mlp_oof_logits_seed42.npz"
OUT_JSON = HERE / "mlp_oof_logits_reconstruction.json"
CONFIGS = ["baseline", "alpha0.50", "alpha0.75", "alpha1.00"]
N = 28284
N_CLASSES = 8

sys.path.insert(0, str(MLP_DIR))
sys.path.insert(0, str(PROTOCOL_DIR))
import cv_train_mlp as cv  # noqa: E402  (read-only reuse; no writes)
import oof_metrics as om  # noqa: E402


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def infer_logits(model, X, batch_size=512):
    """Deterministic CPU/eval-mode logits; returns float32 (n,8)."""
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size]))
            out = model.forward_logits(xb)
            parts.append(out.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=0)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    t0 = time.perf_counter()
    with open(FOLDS_JSON, "r", encoding="utf-8") as fh:
        proto = json.load(fh)
    meta = json.load(open(DATA_DIR / "dataset_meta.json", "r", encoding="utf-8"))
    features = np.load(DATA_DIR / "features.npy", allow_pickle=False)
    labels = np.load(DATA_DIR / "labels.npy", allow_pickle=False).astype(np.int64)
    samples = [json.loads(line) for line in open(DATA_DIR / "samples.jsonl", "r", encoding="utf-8")]
    assert features.shape == (N, 56) and labels.shape == (N,)
    clip_ids = np.array([str(s["clip_id"]) for s in samples])

    logits_by_cfg = {}
    probs_recon_by_cfg = {}
    report = {"format": "v2-postprocess-mlp-logit-reconstruction-v1",
              "generated_utc": utc_now(), "source": "best_model.pth per fold/config + cv_train_mlp.build_fold_features",
              "configs": CONFIGS, "per_fold": {}}
    seed = 42
    for fold in (0, 1, 2):
        fr = cv.load_fold_rows(FOLDS_JSON, fold, samples)
        X_new, norm_doc = cv.build_fold_features(features, labels, fr["train_idx"], fr["val_idx"], meta)
        val_idx = fr["val_idx"]
        X_val = np.ascontiguousarray(X_new[val_idx])
        y_val = labels[val_idx]
        order = np.argsort(val_idx)
        for cfg in CONFIGS:
            run_dir = MLP_DIR / "runs" / f"seed{seed}" / f"fold{fold}" / cfg
            payload = cv.load_checkpoint(run_dir / "best_model.pth", map_location="cpu")
            model = cv.model_from_checkpoint(payload, strict=True)
            logits = infer_logits(model, X_val)
            lp = logits.astype(np.float64)
            lp -= lp.max(axis=1, keepdims=True)
            pr = np.exp(lp); pr /= pr.sum(axis=1, keepdims=True)
            # stored predictions: per-fold val_predictions.npz and pooled oof npz
            vp = np.load(run_dir / "val_predictions.npz", allow_pickle=True)
            z = np.load(MLP_DIR / "oof" / f"{cfg}_seed{seed}.npz", allow_pickle=True)
            oof_rows = np.flatnonzero(z["fold"] == fold)
            oof_order = np.argsort(z["row_indices"][oof_rows])
            oof_idx_sorted = z["row_indices"][oof_rows][oof_order]
            assert np.array_equal(oof_idx_sorted, val_idx[order])
            p_oof = z["probs"][oof_rows][oof_order].astype(np.float64)
            p_vp = vp["probs"][order].astype(np.float64)
            assert np.array_equal(vp["row_indices"][order], val_idx[order])
            assert np.array_equal(z["y_true"][oof_rows][oof_order], y_val[order])
            maxdiff_oof = float(np.abs(p_oof - pr).max())
            maxdiff_vp = float(np.abs(p_vp - pr).max())
            argmax_eq = bool(np.array_equal(pr.argmax(1), z["y_pred"][oof_rows][oof_order]))
            assert maxdiff_oof < 2e-5, (fold, cfg, maxdiff_oof)
            assert argmax_eq, (fold, cfg)
            if cfg not in logits_by_cfg:
                logits_by_cfg[cfg] = np.zeros((N, N_CLASSES), dtype=np.float32)
                probs_recon_by_cfg[cfg] = np.zeros((N, N_CLASSES), dtype=np.float32)
            logits_by_cfg[cfg][val_idx[order]] = logits[order].astype(np.float32)
            probs_recon_by_cfg[cfg][val_idx[order]] = pr[order].astype(np.float32)
            report["per_fold"].setdefault(str(fold), {})[cfg] = {
                "n": int(len(val_idx)), "max_abs_prob_diff_vs_oof": maxdiff_oof,
                "max_abs_prob_diff_vs_val_predictions": maxdiff_vp,
                "argmax_equal_to_oof_y_pred": argmax_eq,
                "best_epoch": int(payload.get("epoch", -1)) if isinstance(payload.get("epoch", -1), (int, np.integer)) else payload.get("epoch"),
                "checkpoint_sha256": sha256(run_dir / "best_model.pth"),
            }
            print(f"fold {fold} {cfg}: n={len(val_idx)} maxdiff_oof={maxdiff_oof:.3e} maxdiff_vp={maxdiff_vp:.3e} argmax_eq={argmax_eq}", flush=True)
    full_idx = np.arange(N)
    assert np.array_equal(np.sort(np.concatenate([np.load(MLP_DIR / "oof" / f"baseline_seed{seed}.npz")["row_indices"]])), full_idx)
    # fold map from baseline (all configs validated equal earlier by analysis)
    z0 = np.load(MLP_DIR / "oof" / f"baseline_seed{seed}.npz", allow_pickle=True)
    fold_arr = np.zeros(N, dtype=np.int64)
    fold_arr[z0["row_indices"]] = z0["fold"]
    assert np.array_equal(fold_arr, np.asarray(proto["row_to_fold"], dtype=np.int64))
    np.savez_compressed(OUT_NPZ, row_indices=np.arange(N, dtype=np.int64), fold=fold_arr, y_true=labels.astype(np.int64),
                        clip_ids=clip_ids, **{f"logits_{k}": v for k, v in logits_by_cfg.items()})
    report["outputs"] = {"npz": str(OUT_NPZ), "sha256": sha256(OUT_NPZ)}
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("wrote", OUT_NPZ, OUT_JSON, "elapsed", report["elapsed_sec"], "s", flush=True)


if __name__ == "__main__":
    main()

