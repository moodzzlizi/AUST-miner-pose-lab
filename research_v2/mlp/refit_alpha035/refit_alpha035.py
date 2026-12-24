#!/usr/bin/env python
"""Task-19: final full-data refit of the promoted alpha=0.35 MLP recipe.

This is NOT a validation experiment. All 153 clips (28284 rows) are used for:
  * one global training standardization, fit on all valid keypoints (ddof=0);
  * the WeightedRandomSampler class weights w_c = n_c^-0.35 (full-data counts);
  * training for a fixed number of epochs derived from stage-2 CV best epochs.
There is no holdout, no val split, no early stopping and no checkpoint selection.
The final-epoch checkpoint is saved as final_model.pth. Every "fit_*" metric is
IN-SAMPLE on the same 28284 rows and is NOT a generalization / OOF estimate.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler

HERE = Path(__file__).resolve().parent
MLP_DIR = HERE.parent
ROOT = MLP_DIR.parents[1]
STAGE2 = MLP_DIR / "stage2"
MLP_LEGACY = ROOT / "mlp_work"
sys.path.insert(0, str(MLP_LEGACY))
sys.path.insert(0, str(STAGE2))
import train_mlp as legacy  # noqa: E402
from model_mlp import (  # noqa: E402
    BaselineMLP, count_parameters, load_checkpoint, model_from_checkpoint, save_model_checkpoint,
)
from stage2_configs import CLASS_NAMES, RARE_CLASSES, build_sampler_design  # noqa: E402

NUM_JOINTS, NUM_CHANNELS, FEATURE_DIM, NUM_CLASSES = 14, 4, 56, 8
CONFIG_NAME = "alpha0.35"
ALPHA = 0.35
HIDDEN_DIMS = (128, 64)
DROPOUT = (0.3, 0.2)
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.0


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(obj), fh, ensure_ascii=False, indent=2)


def build_full_refit_features(X_all: np.ndarray, y_all: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """One global standardization, fit on all valid keypoints of all 28284 rows."""
    n = X_all.shape[0]
    feat = X_all.reshape(n, NUM_JOINTS, NUM_CHANNELS).astype(np.float64, copy=True)
    mask = feat[:, :, 3] > 0.5
    old = meta["standardization"]
    old_mean = np.array([float(old["mean_x"]), float(old["mean_y"])], dtype=np.float64)
    old_std = np.array([float(old["std_x"]), float(old["std_y"])], dtype=np.float64)
    assert np.all((feat[:, :, 3] == 0.0) | (feat[:, :, 3] == 1.0))
    assert not np.any(mask & (feat[:, :, 0] == 0.0) & (feat[:, :, 1] == 0.0)), "suspicious valid point at origin"
    xn = np.zeros_like(feat[:, :, 0])
    yn = np.zeros_like(feat[:, :, 1])
    xn[mask] = feat[:, :, 0][mask] * old_std[0] + old_mean[0]
    yn[mask] = feat[:, :, 1][mask] * old_std[1] + old_mean[1]
    assert np.isfinite(xn[mask]).all() and np.isfinite(yn[mask]).all()

    # ONE fit over every valid keypoint of the full 153-clip data set.
    mx = float(xn[mask].mean())
    sx = float(xn[mask].std(ddof=0))
    my = float(yn[mask].mean())
    sy = float(yn[mask].std(ddof=0))
    assert np.isfinite([mx, sx, my, sy]).all() and sx > 0 and sy > 0
    nx = np.zeros_like(xn)
    ny = np.zeros_like(yn)
    nx[mask] = (xn[mask] - mx) / sx
    ny[mask] = (yn[mask] - my) / sy

    new_feat = np.zeros((n, NUM_JOINTS, NUM_CHANNELS), dtype=np.float32)
    new_feat[:, :, 0] = nx.astype(np.float32)
    new_feat[:, :, 1] = ny.astype(np.float32)
    new_feat[:, :, 2] = feat[:, :, 2].astype(np.float32)
    new_feat[:, :, 3] = feat[:, :, 3].astype(np.float32)
    X_new = new_feat.reshape(n, FEATURE_DIM).astype(np.float32)

    # guards: invalid points stay all-zero; confidence/mask untouched; finite.
    inv = ~mask
    assert np.all(X_new.reshape(n, NUM_JOINTS, NUM_CHANNELS)[inv] == 0.0), "invalid point not all-zero"
    assert np.array_equal(X_new[:, 2::4], X_all[:, 2::4]), "confidence channel changed"
    assert np.array_equal(X_new[:, 3::4], X_all[:, 3::4]), "valid_mask channel changed"
    assert np.isfinite(X_new).all()

    x_valid = X_new.reshape(n, NUM_JOINTS, NUM_CHANNELS)[:, :, 0][mask].astype(np.float64)
    y_valid = X_new.reshape(n, NUM_JOINTS, NUM_CHANNELS)[:, :, 1][mask].astype(np.float64)
    after = {
        "mean_x": float(x_valid.mean()), "std_x": float(x_valid.std(ddof=0)),
        "mean_y": float(y_valid.mean()), "std_y": float(y_valid.std(ddof=0)),
    }
    assert abs(after["mean_x"]) < 1e-5 and abs(after["mean_y"]) < 1e-5
    assert abs(after["std_x"] - 1.0) < 1e-5 and abs(after["std_y"] - 1.0) < 1e-5

    diff = np.abs(X_new.reshape(n, NUM_JOINTS, NUM_CHANNELS)[:, :, :2] - X_all.reshape(n, NUM_JOINTS, NUM_CHANNELS)[:, :, :2])
    max_abs_diff = float(diff.max()) if diff.size else 0.0

    valid_points_per_class = [int(mask[y_all == c].sum()) for c in range(NUM_CLASSES)]
    valid_rows_per_class = [int((mask.any(axis=1) & (y_all == c)).sum()) for c in range(NUM_CLASSES)]
    norm_doc: dict[str, Any] = {
        "method": "invert old mlp_dslmf_v1 train-107 standardization to x_norm/y_norm on valid points, then fit ONE global mean/std on ALL valid points of all 28284 rows (153 clips), ddof=0, and apply to all rows",
        "fit_scope": "full data: all 153 clips / 28284 rows; all valid_mask==1 keypoints; no holdout",
        "fit_rows": "all 28284 rows (no split)",
        "fit_points": "all valid_mask>0.5 points only (x,y jointly)",
        "old_stats_source": "data/mlp_dslmf_v1/dataset_meta.json standardization (old train-107 split)",
        "old_mean": old_mean.tolist(), "old_std": old_std.tolist(),
        "old_n_points": old.get("n_points"), "old_n_samples": old.get("n_samples"),
        "full_data_mean": [mx, my], "full_data_std": [sx, sy],
        "mean_x": mx, "mean_y": my, "std_x": sx, "std_y": sy,
        "mean": [mx, my], "std": [sx, sy],
        "ddof": 0,
        "n_rows": int(n), "n_clips": 153,
        "n_valid_points": int(mask.sum()),
        "n_valid_rows": int(mask.any(axis=1).sum()),
        "n_invalid_rows": int((~mask.any(axis=1)).sum()),
        "valid_points_per_class": valid_points_per_class,
        "valid_rows_per_class": valid_rows_per_class,
        "valid_point_rule": "valid_mask>0.5",
        "formula": "x_norm = x_std*old_std_x + old_mean_x ; x_new = (x_norm - full_data_mean_x)/full_data_std_x (same for y)",
        "invalid_points": "all four channels remain 0",
        "conf_mask_untouched": True,
        "delta_old_to_new_mean": [mx - float(old_mean[0]), my - float(old_mean[1])],
        "delta_old_to_new_std": [sx - float(old_std[0]), sy - float(old_std[1])],
        "max_abs_diff_vs_original_xstd_ystd": max_abs_diff,
        "equivalent_to_original": bool(max_abs_diff < 1e-6),
        "after_refit": after,
        "leakage_guard": "not applicable by design: full-data refit uses every available row for normalization, sampler and training; there is no holdout and fit metrics are in-sample only",
    }
    return X_new, norm_doc


def history_columns() -> list[str]:
    cols = ["epoch", "time_sec", "lr", "train_opt_loss",
            "fit_loss", "fit_accuracy", "fit_macro_precision", "fit_macro_recall",
            "fit_macro_f1", "fit_weighted_f1"]
    for i in range(NUM_CLASSES):
        cols.extend([f"fit_precision_{i}", f"fit_recall_{i}", f"fit_f1_{i}", f"fit_support_{i}"])
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            cols.append(f"fit_cm_{i}_{j}")
    return cols


def make_history_row(epoch: int, time_sec: float, train_opt_loss: float, fit: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "epoch": int(epoch),
        "time_sec": round(float(time_sec), 3),
        "lr": LR,
        "train_opt_loss": float(train_opt_loss),
        "fit_loss": float(fit["loss"]),
        "fit_accuracy": float(fit["accuracy"]),
        "fit_macro_precision": float(fit["macro_precision"]),
        "fit_macro_recall": float(fit["macro_recall"]),
        "fit_macro_f1": float(fit["macro_f1"]),
        "fit_weighted_f1": float(fit["weighted_f1"]),
    }
    by_i = {int(pc["class_index"]): pc for pc in fit["per_class"]}
    for i in range(NUM_CLASSES):
        pc = by_i[i]
        row[f"fit_precision_{i}"] = float(pc["precision"])
        row[f"fit_recall_{i}"] = float(pc["recall"])
        row[f"fit_f1_{i}"] = float(pc["f1"])
        row[f"fit_support_{i}"] = int(pc["support"])
    for i, cm_row in enumerate(fit["confusion_matrix"]):
        for j, value in enumerate(cm_row):
            row[f"fit_cm_{i}_{j}"] = int(value)
    return row


def state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "mlp_dslmf_v1"))
    ap.add_argument("--folds-json", default=str(ROOT / "research_v2" / "protocol" / "mlp_folds.json"))
    ap.add_argument("--epoch-derivation", default=str(HERE / "epoch_derivation.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    seed = int(args.seed)
    epochs = int(args.epochs)
    data_dir = Path(args.data_dir).resolve()
    folds_json = Path(args.folds_json).resolve()
    deriv_path = Path(args.epoch_derivation).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    derivation = json.loads(deriv_path.read_text(encoding="utf-8"))
    assert str(seed) in derivation["fixed_epochs"], f"seed {seed} not in derivation"
    fixed_epochs = int(derivation["fixed_epochs"][str(seed)])
    assert epochs == fixed_epochs, (epochs, fixed_epochs)
    assert derivation["all_confirmed"] is True

    if (out_dir / "fit_metrics.json").exists() and not args.overwrite:
        print(f"[refit] already completed: {out_dir}", flush=True)
        return 0
    for name in ("final_model.pth", "fit_metrics.json", "checkpoint_verification.json",
                 "history.csv", "run_config.json", "sampler_epoch_class_counts.csv"):
        p = out_dir / name
        if p.exists():
            p.unlink()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required by task-19 but torch.cuda.is_available() is False")
    device = torch.device(args.device)
    assert device.type == "cuda" and device.index in (None, 0)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    legacy.set_seed(seed, deterministic=True)

    meta = json.load(open(data_dir / "dataset_meta.json", "r", encoding="utf-8"))
    assert meta["class_names"] == CLASS_NAMES
    features = np.load(data_dir / "features.npy", allow_pickle=False)
    labels = np.load(data_dir / "labels.npy", allow_pickle=False).astype(np.int64)
    samples = [json.loads(line) for line in open(data_dir / "samples.jsonl", "r", encoding="utf-8")]
    proto = json.loads(folds_json.read_text(encoding="utf-8"))
    assert features.shape == (28284, FEATURE_DIM) and labels.shape == (28284,)
    assert len(samples) == 28284
    assert all(int(s["row_index"]) == i for i, s in enumerate(samples))
    assert np.array_equal(labels, np.array([int(s["behavior_id"]) for s in samples], dtype=np.int64))
    clip_ids = np.array([str(s["clip_id"]) for s in samples])
    n = int(len(labels))
    assert len(set(clip_ids.tolist())) == 153
    assert set(clip_ids.tolist()) == set(proto["clip_to_fold"].keys())
    assert len(proto["clip_to_fold"]) == 153
    assert np.array_equal(np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64))

    full_counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.int64)
    assert int(full_counts.sum()) == n and (full_counts > 0).all()

    X_new, norm_doc = build_full_refit_features(features, labels, meta)
    X_train = np.ascontiguousarray(X_new)
    y_train = np.ascontiguousarray(labels)

    # Exactly the stage-2 alpha0.35 sampling formula, now with full-data class counts.
    design = build_sampler_design(full_counts, CONFIG_NAME, seed)
    wc = np.asarray(design["class_weights"], dtype=np.float64)
    wc_ref = full_counts.astype(np.float64) ** (-ALPHA)
    assert np.array_equal(wc, wc_ref), "sampler class weights differ from n_c^-0.35 formula"
    sample_weights = wc[y_train].astype(np.float64)
    assert np.all(np.isfinite(sample_weights)) and float(sample_weights.min()) > 0
    sampler_doc = copy.deepcopy(design["doc"])
    sampler_doc.update({
        "class_weight_formula": "w_c = n_c^(-0.35) using full-data class counts of all 28284 rows (153 clips)",
        "weights_source": "all 28284 rows (153 clips) full-data labels; full-data refit",
        "weights_mean_normalized": False,
        "full_data_refit": True,
        "data_scope": "all 153 clips / 28284 rows; no holdout",
        "expected_draw_count_per_epoch": design["expected_draw_count_per_epoch"],
        "expected_draw_fraction": design["expected_draw_fraction"],
        "expected_count_ratio_to_natural": design["expected_count_ratio_to_natural"],
        "class_weights": design["class_weights"],
    })
    sampler_doc["source_formula_note"] = "identical formula to stage-2 alpha0.35; only the input class counts are the full-data counts"

    dropout = DROPOUT
    model = BaselineMLP(in_dim=FEATURE_DIM, num_classes=NUM_CLASSES, hidden_dims=HIDDEN_DIMS, dropout=dropout)
    param_count = count_parameters(model)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()  # no class weights, no label smoothing

    run_config: dict[str, Any] = {
        "format": "v2-mlp-refit-run-v1",
        "status": "running",
        "started_utc": utc_now(),
        "task": "task-19",
        "stage": "refit_alpha035",
        "purpose": "final full-data refit of the promoted stage-2 alpha0.35 MLP recipe (no hyperparameter change, no selection)",
        "seed": seed,
        "config": CONFIG_NAME,
        "alpha": ALPHA,
        "variant": "M0",
        "full_data_refit": True,
        "has_holdout": False,
        "validation_used": False,
        "old_test_used": False,
        "test_evaluated": False,
        "checkpoint_selection": "none: save last epoch checkpoint; epoch count fixed from stage-2 CV best-epoch mean",
        "fit_metrics_are_in_sample": True,
        "fit_metrics_are_generalization": False,
        "fit_metrics_are_oof": False,
        "fit_metrics_note": "Every fit_* / fit metric is evaluated on the same 28284 rows used for training; it is an in-sample fit statistic, NOT a generalization or OOF estimate.",
        "epochs": epochs,
        "epoch_derivation": {
            "path": str(deriv_path), "sha256": sha256_file(deriv_path),
            "rule": derivation["rounding_rule"],
            "seed_fold_best_epochs": derivation["per_seed"][str(seed)]["fold_best_epochs"],
            "seed_mean": derivation["per_seed"][str(seed)]["mean"],
            "rounded_fixed_epochs": fixed_epochs,
        },
        "args": _jsonable({k: v for k, v in vars(args).items()}),
        "protocol": {"path": str(folds_json), "sha256": sha256_file(folds_json),
                     "schema": proto.get("schema"), "seed": proto.get("seed"),
                     "usage": "read-only to assert the full 153-clip universe; fold assignments are NOT used in the full-data refit"},
        "data_files_sha256": {name: sha256_file(data_dir / name) for name in ("features.npy", "labels.npy", "samples.jsonl", "dataset_meta.json")},
        "legacy_sources_sha256": {name: sha256_file(MLP_LEGACY / name) for name in ("model_mlp.py", "train_mlp.py")},
        "stage2_sources_sha256": {name: sha256_file(STAGE2 / name) for name in ("stage2_configs.py", "cv_train_mlp_stage2.py")},
        "dataset_scope": {"n_rows": n, "n_clips": 153, "uses_all_rows": True, "uses_all_clips": True,
                          "clip_ids_sha256_sorted": hashlib.sha256("\n".join(sorted(set(clip_ids.tolist()))).encode("utf-8")).hexdigest(),
                          "row_indices_sha256": hashlib.sha256(np.arange(n, dtype=np.int64).tobytes()).hexdigest()},
        "class_names": CLASS_NAMES,
        "class_counts_full_data": full_counts.tolist(),
        "normalization": norm_doc,
        "sampler": sampler_doc,
        "model_config": model.model_config(),
        "param_count": param_count,
        "optimizer": {"name": "adamw", "lr": LR, "weight_decay": WEIGHT_DECAY},
        "loss": {"train_objective": "plain CE (weight=None), label_smoothing=0.0",
                 "fit_eval_loss": "plain unweighted CE on all 28284 rows at epoch end (model.eval(); in-sample)",
                 "selection": "none - fixed epoch count, save final epoch checkpoint"},
        "label_smoothing": LABEL_SMOOTHING,
        "class_weighting": "none (class weighting is only via WeightedRandomSampler, same as stage2 alpha0.35)",
        "batch_size": BATCH_SIZE,
        "dropout": list(dropout),
        "deterministic": True,
        "torch_num_threads": int(torch.get_num_threads()),
        "device": str(device),
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                        "platform": platform.platform(), "gpu": torch.cuda.get_device_name(device),
                        "cuda": torch.version.cuda},
        "reference_cv": {"promoted_candidate": "alpha0.35", "stage2_summary": str(MLP_DIR / "stage2" / "summary_stage2.json")},
    }
    _write_json(out_dir / "run_config.json", run_config)

    history_path = out_dir / "history.csv"
    counts_path = out_dir / "sampler_epoch_class_counts.csv"
    columns = history_columns()
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    weights_t = torch.tensor(sample_weights, dtype=torch.float64)
    assert torch.isfinite(weights_t).all() and float(weights_t.min()) > 0

    epoch_counts: list[np.ndarray] = []
    epoch_times: list[float] = []
    final_fit: dict[str, Any] | None = None
    with open(history_path, "w", newline="", encoding="utf-8") as fh, \
            open(counts_path, "w", newline="", encoding="utf-8") as sfh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        sfh.write(",".join(["epoch"] + [f"count_{c}" for c in range(NUM_CLASSES)]) + "\n")
        fh.flush()
        print(f"[refit] seed={seed} epoch={epochs} alpha={ALPHA} n_rows={n} n_clips=153 params={param_count} device={device} out={out_dir}", flush=True)
        print(f"[refit] full_counts={full_counts.tolist()}", flush=True)
        print(f"[refit] norm mean=({norm_doc['mean_x']:.12g},{norm_doc['mean_y']:.12g}) std=({norm_doc['std_x']:.12g},{norm_doc['std_y']:.12g}) n_valid_points={norm_doc['n_valid_points']}", flush=True)
        print(f"[refit] class_weights={wc.tolist()}", flush=True)
        for epoch in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            sampler = WeightedRandomSampler(weights=weights_t, num_samples=len(y_train), replacement=True, generator=g)
            perm = np.asarray(list(sampler), dtype=np.int64)
            assert len(perm) == len(y_train)
            batches = legacy.make_batch_indices(perm, BATCH_SIZE)
            opt_loss_sum = 0.0
            seen = 0
            for bidx in batches:
                xb = torch.from_numpy(np.ascontiguousarray(X_train[bidx])).to(device)
                yb = torch.from_numpy(y_train[bidx]).to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model.forward_logits(xb)
                loss = criterion(logits, yb)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                opt_loss_sum += float(loss.detach().cpu().item()) * len(bidx)
                seen += int(len(bidx))
            train_opt_loss = opt_loss_sum / max(seen, 1)
            fit_metrics = legacy.evaluate_model(model, X_train, y_train, CLASS_NAMES, device)
            assert fit_metrics["n_samples"] == n
            time_sec = time.perf_counter() - ep_t0
            final_fit = fit_metrics
            writer.writerow(make_history_row(epoch, time_sec, train_opt_loss, fit_metrics))
            fh.flush()
            sc = np.bincount(y_train[perm], minlength=NUM_CLASSES).astype(np.int64)
            sfh.write(",".join([str(epoch)] + [str(int(v)) for v in sc]) + "\n")
            sfh.flush()
            epoch_counts.append(sc)
            epoch_times.append(float(time_sec))
            print(f"[refit] ep {epoch:03d}/{epochs} fit_loss={fit_metrics['loss']:.4f} fit_acc={fit_metrics['accuracy']:.4f} "
                  f"fit_macro_f1={fit_metrics['macro_f1']:.4f} | {time_sec:.2f}s (in-sample fit only)", flush=True)

    assert final_fit is not None and len(epoch_counts) == epochs and len(epoch_times) == epochs
    cnt_arr = np.stack(epoch_counts, axis=0)
    observed_total = cnt_arr.sum(axis=0)
    assert int(observed_total.sum()) == epochs * n
    assert int(cnt_arr.sum(axis=1).min()) == n and int(cnt_arr.sum(axis=1).max()) == n
    expected_fraction = np.asarray(design["expected_draw_fraction"], dtype=np.float64)
    observed_fraction = observed_total.astype(np.float64) / float(observed_total.sum())
    sampler_audit = {
        "total_draws": int(observed_total.sum()),
        "draws_expected_per_epoch": design["expected_draw_count_per_epoch"],
        "expected_draw_fraction": expected_fraction.tolist(),
        "observed_draw_count_total": observed_total.astype(int).tolist(),
        "observed_draw_fraction": observed_fraction.tolist(),
        "max_abs_fraction_deviation_pp": float(np.max(np.abs(observed_fraction - expected_fraction)) * 100.0),
        "epochs_counted": epochs,
        "per_epoch_total_is_n_rows": True,
    }

    elapsed_before_save = time.perf_counter() - t_start
    run_config.update({
        "status": "completed",
        "finished_utc": utc_now(),
        "elapsed_sec": round(elapsed_before_save, 3),
        "training_loop_elapsed_sec": round(float(sum(epoch_times)), 3),
        "epochs_completed": epochs,
        "final_epoch": epochs,
        "early_stopped": False,
        "final_checkpoint": "final_model.pth",
        "final_checkpoint_epoch": epochs,
        "sampler_audit": sampler_audit,
        "peak_gpu_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_gpu_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    })
    _write_json(out_dir / "run_config.json", run_config)

    checkpoint_metrics = {
        "epoch": epochs,
        "fit": final_fit,
        "fit_scope": "IN-SAMPLE on all 28284 rows used for training; no holdout",
        "fit_metrics_are_in_sample": True,
        "fit_metrics_are_generalization": False,
        "fit_metrics_are_oof": False,
    }
    save_model_checkpoint(
        out_dir / "final_model.pth", model, epoch=epochs,
        metrics=checkpoint_metrics, run_config=run_config, class_names=CLASS_NAMES,
        extra={
            "seed": seed, "config": CONFIG_NAME, "alpha": ALPHA,
            "full_data_refit": True,
            "checkpoint_selection": "none: last epoch saved; fixed epoch count from stage2 CV best-epoch mean",
            "fit_metrics_are_in_sample": True,
            "fit_metrics_are_generalization": False,
            "fit_metrics_are_oof": False,
            "normalization": norm_doc,
        },
    )

    # ------------------------------------------------------------------
    # Independent reload verification of the final checkpoint.
    # ------------------------------------------------------------------
    ckpt_path = out_dir / "final_model.pth"
    ckpt_sha = sha256_file(ckpt_path)
    ckpt_bytes = int(ckpt_path.stat().st_size)
    payload = load_checkpoint(ckpt_path, map_location="cpu")
    re_model = model_from_checkpoint(payload, strict=True).to(device)
    re_model.eval()
    re_metrics, re_preds = legacy.evaluate_model(re_model, X_train, y_train, CLASS_NAMES, device, want_predictions=True)

    scalar_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "loss"]
    scalar_diffs = {k: abs(float(re_metrics[k]) - float(final_fit[k])) for k in scalar_keys}
    max_scalar_diff = max(scalar_diffs.values())
    per_class_ok = True
    for pc_new, pc_old in zip(re_metrics["per_class"], final_fit["per_class"]):
        for k in ("precision", "recall", "f1"):
            if abs(float(pc_new[k]) - float(pc_old[k])) > 1e-12:
                per_class_ok = False
        if int(pc_new["support"]) != int(pc_old["support"]):
            per_class_ok = False
    cm_equal = bool(re_metrics["confusion_matrix"] == final_fit["confusion_matrix"])
    recomputed_matches_last = bool(max_scalar_diff <= 1e-12 and per_class_ok and cm_equal)
    assert recomputed_matches_last

    probs = np.asarray(re_preds["probs"], dtype=np.float32)
    y_pred = np.asarray(re_preds["y_pred"], dtype=np.int64)
    y_true = np.asarray(re_preds["y_true"], dtype=np.int64)
    assert probs.shape == (n, NUM_CLASSES) and y_pred.shape == (n,) and np.array_equal(y_true, y_train)
    assert np.isfinite(probs).all()
    prob_sums = probs.astype(np.float64).sum(axis=1)
    logits_parts: list[np.ndarray] = []
    # Use the same batch size as legacy.evaluate_model: float32 cuBLAS GEMM reductions differ
    # slightly by batch shape (observed max |prob diff| 1.24e-6 with 4096 vs 1.76e-7 with 256).
    logits_bs = int(getattr(legacy, "EVAL_BATCH_SIZE", 256))
    with torch.no_grad():
        for start in range(0, n, logits_bs):
            xb = torch.from_numpy(np.ascontiguousarray(X_train[start:start + logits_bs])).to(device)
            lg = re_model.forward_logits(xb)
            assert lg.ndim == 2 and int(lg.shape[1]) == NUM_CLASSES
            logits_parts.append(lg.float().cpu().numpy())
    logits_arr = np.concatenate(logits_parts, axis=0).astype(np.float32)
    assert logits_arr.shape == (n, NUM_CLASSES)
    logit_max = logits_arr.astype(np.float64).max(axis=1, keepdims=True)
    probs_from_logits = np.exp(logits_arr.astype(np.float64) - logit_max)
    probs_from_logits /= probs_from_logits.sum(axis=1, keepdims=True)
    max_probs_diff = float(np.abs(probs_from_logits - probs.astype(np.float64)).max())
    argmax_logits = logits_arr.argmax(axis=1).astype(np.int64)
    reloaded_trainable_param_count = int(sum(p.numel() for p in re_model.parameters()))
    checks = {
        "checkpoint_loadable": True,
        "strict_state_dict_load": True,
        "checkpoint_epoch_matches_fixed_epochs": bool(int(payload["epoch"]) == epochs),
        "checkpoint_seed_matches": bool(int(payload["seed"]) == seed),
        "checkpoint_config_matches": bool(payload["config"] == CONFIG_NAME and float(payload["alpha"]) == ALPHA),
        "checkpoint_is_full_data_refit": bool(payload.get("full_data_refit") is True),
        "checkpoint_has_no_holdout": bool(payload["run_config"].get("has_holdout") is False),
        "checkpoint_status_completed": bool(payload["run_config"].get("status") == "completed"),
        "reloaded_trainable_param_count_matches": bool(reloaded_trainable_param_count == param_count),
        "logits_shape_ok": bool(tuple(logits_arr.shape) == (n, NUM_CLASSES)),
        "logits_all_finite": bool(np.isfinite(logits_arr).all()),
        "probs_shape_ok": bool(probs.shape == (n, NUM_CLASSES)),
        "probs_all_finite": bool(np.isfinite(probs).all()),
        "probs_rows_sum_to_one": bool(float(prob_sums.min()) >= 1.0 - 1e-5 and float(prob_sums.max()) <= 1.0 + 1e-5),
        "argmax_probs_matches_y_pred": bool(np.array_equal(probs.argmax(axis=1).astype(np.int64), y_pred)),
        "argmax_logits_matches_y_pred": bool(np.array_equal(argmax_logits, y_pred)),
        "argmax_logits_equals_argmax_probs": bool(np.array_equal(argmax_logits, probs.argmax(axis=1).astype(np.int64))),
        "probs_match_softmax_logits": bool(max_probs_diff <= 1e-5),
        "recomputed_fit_metrics_match_last_epoch": recomputed_matches_last,
        "y_true_matches_labels": bool(np.array_equal(y_true, y_train)),
        "prediction_count_equals_n_rows": bool(y_pred.shape == (n,)),
    }
    all_checks = bool(all(checks.values()))
    assert all_checks, [k for k, v in checks.items() if not v]

    verification = {
        "format": "v2-mlp-refit-checkpoint-verification-v1",
        "status": "passed" if all_checks else "failed",
        "task": "task-19",
        "seed": seed,
        "config": CONFIG_NAME,
        "alpha": ALPHA,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_bytes": ckpt_bytes,
        "checkpoint_epoch": int(payload["epoch"]),
        "fixed_epochs": epochs,
        "checkpoint_payload_keys": sorted(payload.keys()),
        "state_dict_numel": int(sum(int(v.numel()) for v in payload["model_state_dict"].values())),
        "state_dict_numel_note": "includes BatchNorm running stats/num_batches_tracked buffers; param_count is trainable parameters only",
        "state_dict_sha256": state_dict_sha256(payload["model_state_dict"]),
        "param_count": param_count,
        "reloaded_trainable_param_count": reloaded_trainable_param_count,
        "loaded_device": "cpu then restored with strict=True and moved to cuda",
        "input_shape": [n, FEATURE_DIM],
        "logits_shape": list(logits_arr.shape),
        "logits_all_finite": bool(np.isfinite(logits_arr).all()),
        "logits_min": float(logits_arr.min()), "logits_max": float(logits_arr.max()),
        "probs_shape": list(probs.shape),
        "probs_all_finite": bool(np.isfinite(probs).all()),
        "probs_min": float(probs.min()), "probs_max": float(probs.max()),
        "probs_row_sum_min": float(prob_sums.min()), "probs_row_sum_max": float(prob_sums.max()),
        "max_abs_diff_probs_vs_softmax_of_logits": max_probs_diff,
        "probs_softmax_tolerance": 1e-5,
        "logits_recompute_batch_size": logits_bs,
        "argmax_matches_y_pred": bool(np.array_equal(probs.argmax(axis=1).astype(np.int64), y_pred)),
        "recomputed_fit_macro_f1": float(re_metrics["macro_f1"]),
        "recomputed_fit_accuracy": float(re_metrics["accuracy"]),
        "recomputed_fit_loss": float(re_metrics["loss"]),
        "recomputed_fit_metrics_match_last_epoch": recomputed_matches_last,
        "max_abs_scalar_diff_vs_last_epoch": float(max_scalar_diff),
        "checks": checks,
        "all_checks_passed": all_checks,
        "note": "recomputed fit metrics are IN-SAMPLE on all 28284 training rows; not generalization/OOF",
    }
    _write_json(out_dir / "checkpoint_verification.json", verification)

    fit_doc = {
        "format": "v2-mlp-refit-fit-metrics-v1",
        "status": "completed",
        "task": "task-19",
        "stage": "refit_alpha035",
        "config": CONFIG_NAME,
        "alpha": ALPHA,
        "seed": seed,
        "full_data_refit": True,
        "has_holdout": False,
        "validation_used": False,
        "old_test_used": False,
        "test_evaluated": False,
        "epochs": epochs,
        "final_epoch": epochs,
        "early_stopped": False,
        "checkpoint_selection": "none: last epoch checkpoint (fixed epochs from stage-2 CV best-epoch mean)",
        "fit_metrics": final_fit,
        "fit_metrics_recomputed_from_checkpoint": re_metrics,
        "fit_metrics_scope": "IN-SAMPLE on all 28284 rows (153 clips) used for training; NOT generalization, NOT OOF",
        "fit_metrics_are_in_sample": True,
        "fit_metrics_are_generalization": False,
        "fit_metrics_are_oof": False,
        "fit_metrics_note": "Do not interpret these fit metrics as held-out performance. All data were used for normalization, sampling and training; there is no validation/test evaluation in this refit.",
        "class_names": CLASS_NAMES,
        "rare_classes": RARE_CLASSES,
        "n_rows": n,
        "n_clips": 153,
        "param_count": param_count,
        "elapsed_sec": round(elapsed_before_save, 3),
        "training_loop_elapsed_sec": round(float(sum(epoch_times)), 3),
        "peak_gpu_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_gpu_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "sampler_audit": sampler_audit,
        "checkpoint": {"path": str(ckpt_path), "sha256": ckpt_sha, "bytes": ckpt_bytes, "epoch": epochs},
        "checkpoint_verification": {"path": str(out_dir / "checkpoint_verification.json"), "all_checks_passed": all_checks},
        "selection": "no selection: fixed epoch count; last epoch checkpoint saved",
        "artifacts": {"run_config": "run_config.json", "history_csv": "history.csv",
                      "sampler_epoch_class_counts": "sampler_epoch_class_counts.csv",
                      "final_checkpoint": "final_model.pth", "checkpoint_verification": "checkpoint_verification.json"},
    }
    _write_json(out_dir / "fit_metrics.json", fit_doc)
    print(f"[refit] DONE seed={seed} epoch={epochs} fit_loss={final_fit['loss']:.4f} fit_acc={final_fit['accuracy']:.4f} fit_macro_f1={final_fit['macro_f1']:.4f} (in-sample only) elapsed={elapsed_before_save:.1f}s ckpt_sha={ckpt_sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
