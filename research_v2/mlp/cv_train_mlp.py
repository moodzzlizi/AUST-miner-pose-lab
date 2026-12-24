#!/usr/bin/env python
"""v2 MLP 3-fold CV training entry (153-clip shared protocol, fold-train-only refit).

Only writes inside research_v2/mlp (out-dir passed by run_cv.py).
Loads read-only legacy model/metric helpers from mlp_work/model_mlp.py + train_mlp.py.

Per fold:
  * invert x_std/y_std back to x_norm/y_norm using mlp_dslmf_v1 old train-107 stats
    (dataset_meta.json standardization constants), valid points only;
  * refit mean/std on VALID points of the fold TRAIN rows only (ddof=0); apply same
    stats to fold val; invalid points keep all-zero channels; conf/valid_mask untouched;
  * M0 = 56->128->64->8, dropout .3/.2, 60 epochs, bs128, AdamW lr1e-3 wd1e-4,
    no class weights, no label smoothing;
  * baseline: uniform shuffle (np.random.default_rng(seed).permutation per epoch, as in
    the old formal M0); alpha configs: WeightedRandomSampler n_c^{-alpha}, replacement=True,
    num_samples=len(train), torch.Generator seeded with seed (persistent across epochs);
  * every epoch: model.eval() train metrics AND val metrics; best = max val Macro-F1,
    tie -> lower val loss, tie -> earlier epoch;
  * best checkpoint re-evaluated on val to save per-row val predictions.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import hashlib
import json
import platform
import random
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
ROOT = HERE.parents[1]
MLP_LEGACY = ROOT / "mlp_work"
sys.path.insert(0, str(MLP_LEGACY))
import train_mlp as legacy  # noqa: E402  (read-only reuse)
from model_mlp import (  # noqa: E402
    BaselineMLP, count_parameters, load_checkpoint, model_from_checkpoint, save_model_checkpoint,
)

CLASS_NAMES = ["walking", "sitting", "standing", "operation", "stoop", "lean_against", "tumble", "climb_over"]
RARE_CLASSES = ["operation", "tumble", "climb_over"]
NUM_JOINTS, NUM_CHANNELS, FEATURE_DIM, NUM_CLASSES = 14, 4, 56, 8
CONFIGS = {"baseline": None, "alpha0.50": 0.5, "alpha0.75": 0.75, "alpha1.00": 1.0}
CONFIG_ORDER = ["baseline", "alpha0.50", "alpha0.75", "alpha1.00"]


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


# ---------------------------------------------------------------------------
# data + per-fold normalization
# ---------------------------------------------------------------------------
def load_fold_rows(folds_json: Path, fold: int, samples: list[dict]) -> dict[str, Any]:
    with open(folds_json, "r", encoding="utf-8") as fh:
        proto = json.load(fh)
    clip_to_fold = {str(k): int(v) for k, v in proto["clip_to_fold"].items()}
    n = len(samples)
    assert n == 28284, f"unexpected n samples {n}"
    row_fold = np.empty(n, dtype=np.int64)
    clip_ids = np.array([str(s["clip_id"]) for s in samples])
    for i, s in enumerate(samples):
        assert int(s["row_index"]) == i, (i, s.get("row_index"))
        row_fold[i] = clip_to_fold[str(s["clip_id"])]
    val_idx = np.flatnonzero(row_fold == int(fold))
    train_idx = np.flatnonzero(row_fold != int(fold))
    # validate against protocol row index lists when present
    if "val_row_indices" in proto:
        pv = np.sort(np.asarray(proto["val_row_indices"][str(fold)], dtype=np.int64))
        assert np.array_equal(pv, val_idx), "protocol val_row_indices mismatch vs clip_to_fold"
    if "train_row_indices" in proto:
        pt = np.sort(np.asarray(proto["train_row_indices"][str(fold)], dtype=np.int64))
        assert np.array_equal(pt, train_idx), "protocol train_row_indices mismatch vs clip_to_fold"
    fobj = proto["folds"][str(fold)]
    vc = sorted(set(clip_ids[val_idx].tolist()))
    tc = sorted(set(clip_ids[train_idx].tolist()))
    assert vc == sorted(fobj["val_clips"]), "val_clips mismatch"
    assert tc == sorted(fobj["train_clips"]), "train_clips mismatch"
    assert len(val_idx) + len(train_idx) == n
    return {"proto": proto, "train_idx": train_idx, "val_idx": val_idx,
            "clip_ids": clip_ids, "val_clips": vc, "train_clips": tc}


def build_fold_features(X_all: np.ndarray, y_all: np.ndarray, train_idx: np.ndarray,
                        val_idx: np.ndarray, meta: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Invert old train-107 standardization then refit on fold-train valid points only."""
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
    tr_mask = mask[train_idx]
    mx = float(xn[train_idx][tr_mask].mean())
    sx = float(xn[train_idx][tr_mask].std(ddof=0))
    my = float(yn[train_idx][tr_mask].mean())
    sy = float(yn[train_idx][tr_mask].std(ddof=0))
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
    # guards: invalid points stay all-zero; conf / mask untouched
    inv = ~mask
    assert np.all(X_new.reshape(n, NUM_JOINTS, NUM_CHANNELS)[inv] == 0.0), "invalid point not all-zero"
    assert np.array_equal(X_new[:, 2::4], X_all[:, 2::4]), "confidence channel changed"
    assert np.array_equal(X_new[:, 3::4], X_all[:, 3::4]), "valid_mask channel changed"
    assert np.isfinite(X_new).all()
    # equivalence check vs the original (old-train-107 standardized) features on valid x/y
    diff = np.abs(X_new.reshape(n, NUM_JOINTS, NUM_CHANNELS)[:, :, :2] - X_all.reshape(n, NUM_JOINTS, NUM_CHANNELS)[:, :, :2])
    max_abs_diff = float(diff.max()) if diff.size else 0.0
    # post-refit train / val statistics
    def _stat(idx: np.ndarray) -> dict[str, float]:
        m = mask[idx]
        vx = X_new[idx].reshape(len(idx), NUM_JOINTS, NUM_CHANNELS)[:, :, 0][m]
        vy = X_new[idx].reshape(len(idx), NUM_JOINTS, NUM_CHANNELS)[:, :, 1][m]
        return {"mean_x": float(vx.mean()), "std_x": float(vx.std(ddof=0)),
                "mean_y": float(vy.mean()), "std_y": float(vy.std(ddof=0))}
    norm_doc = {
        "method": "invert old mlp_dslmf_v1 train-107 standardization to x_norm/y_norm on valid points, then refit per-fold mean/std on fold-train valid points only (ddof=0), apply to train+val",
        "old_stats_source": "data/mlp_dslmf_v1/dataset_meta.json standardization (old train-107 split)",
        "old_mean": old_mean.tolist(), "old_std": old_std.tolist(),
        "fold_train_mean": [mx, my], "fold_train_std": [sx, sy],
        "fit_rows": "fold train rows only", "fit_points": "valid_mask==1 points only (x,y jointly)",
        "n_train_rows": int(len(train_idx)), "n_val_rows": int(len(val_idx)),
        "n_train_valid_points": int(tr_mask.sum()),
        "valid_point_rule": "valid_mask>0.5",
        "formula": "x_norm = x_std*old_std_x + old_mean_x ; x_new = (x_norm - fold_train_mean_x)/fold_train_std_x (same for y)",
        "invalid_points": "all four channels remain 0",
        "conf_mask_untouched": True,
        "delta_old_to_new_mean": [mx - float(old_mean[0]), my - float(old_mean[1])],
        "delta_old_to_new_std": [sx - float(old_std[0]), sy - float(old_std[1])],
        "max_abs_diff_vs_original_xstd_ystd": max_abs_diff,
        "equivalent_to_original": bool(max_abs_diff < 1e-6),
        "train_after_refit": _stat(train_idx),
        "val_after_refit_using_train_stats": _stat(val_idx),
        "leakage_guard": "val rows never used to fit mean/std; verified fold train/val row indices disjoint",
    }
    assert len(np.intersect1d(train_idx, val_idx)) == 0
    return X_new, norm_doc


# ---------------------------------------------------------------------------
# main train
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1, 2])
    ap.add_argument("--config", required=True, choices=CONFIG_ORDER)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds-json", default=str(ROOT / "research_v2" / "protocol" / "mlp_folds.json"))
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "mlp_dslmf_v1"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", default="0.3,0.2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-threads", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    seed = int(args.seed)
    alpha = CONFIGS[args.config]
    data_dir = Path(args.data_dir).resolve()
    folds_json = Path(args.folds_json).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "metrics.json").exists() and not args.overwrite:
        print(f"[cv] already completed: {out_dir}", flush=True)
        return 0
    for name in ("best_model.pth", "val_predictions.npz", "history.csv", "run_config.json", "metrics.json"):
        p = out_dir / name
        if p.exists():
            p.unlink()

    if args.num_threads > 0:
        torch.set_num_threads(int(args.num_threads))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required by protocol but torch.cuda.is_available() is False")
    device = torch.device(args.device)
    legacy.set_seed(seed, deterministic=True)

    meta = json.load(open(data_dir / "dataset_meta.json", "r", encoding="utf-8"))
    assert meta["class_names"] == CLASS_NAMES
    features = np.load(data_dir / "features.npy", allow_pickle=False)
    labels = np.load(data_dir / "labels.npy", allow_pickle=False).astype(np.int64)
    samples = [json.loads(line) for line in open(data_dir / "samples.jsonl", "r", encoding="utf-8")]
    assert features.shape == (28284, 56) and labels.shape == (28284,)
    assert all(int(s["behavior_id"]) == int(labels[i]) for i, s in enumerate(samples))

    fr = load_fold_rows(folds_json, args.fold, samples)
    train_idx, val_idx = fr["train_idx"], fr["val_idx"]
    X_new, norm_doc = build_fold_features(features, labels, train_idx, val_idx, meta)
    X_train = np.ascontiguousarray(X_new[train_idx])
    y_train = np.ascontiguousarray(labels[train_idx])
    X_val = np.ascontiguousarray(X_new[val_idx])
    y_val = np.ascontiguousarray(labels[val_idx])
    train_counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.int64)
    val_counts = np.bincount(y_val, minlength=NUM_CLASSES).astype(np.int64)
    assert (train_counts > 0).all() and (val_counts > 0).all(), (train_counts, val_counts)

    # sampler audit (train labels only)
    sampler_doc: dict[str, Any] = {"type": "uniform_shuffle_permutation" if alpha is None else "WeightedRandomSampler",
                                   "replacement": False if alpha is None else True,
                                   "num_samples_per_epoch": int(len(train_idx))}
    sample_weights = None
    if alpha is not None:
        wc = train_counts.astype(np.float64) ** (-float(alpha))
        sample_weights = wc[y_train].astype(np.float64)
        exp_frac = (wc * train_counts) / float((wc * train_counts).sum())
        sampler_doc.update({
            "alpha": float(alpha),
            "class_weight_formula": "w_c = n_c^{-alpha} (train labels only)",
            "class_weights": wc.tolist(),
            "expected_draw_count_per_epoch": (exp_frac * len(train_idx)).tolist(),
            "expected_draw_fraction": exp_frac.tolist(),
            "class_weight_mean_per_sample": float(sample_weights.mean()),
            "generator": "torch.Generator(device=cpu).manual_seed(seed), persistent across epochs",
            "draw_order": "WeightedRandomSampler(weights=sample_weights, num_samples=len(train), replacement=True, generator=g)",
        })
    else:
        sampler_doc.update({"shuffle": "np.random.default_rng(seed).permutation(n_train) per epoch (same as old formal M0)"})

    dropout = legacy.parse_dropout(args.dropout)
    model = BaselineMLP(in_dim=FEATURE_DIM, num_classes=NUM_CLASSES, hidden_dims=(128, 64), dropout=dropout)
    param_count = count_parameters(model)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    criterion = nn.CrossEntropyLoss()  # no class weights, no label smoothing

    run_config: dict[str, Any] = {
        "format": "v2-mlp-cv-run-v1",
        "status": "running",
        "started_utc": utc_now(),
        "config": args.config, "alpha": alpha, "fold": int(args.fold), "seed": seed,
        "variant": "M0",
        "args": _jsonable({k: v for k, v in vars(args).items()}),
        "protocol": {"path": str(folds_json), "sha256": sha256_file(folds_json),
                     "schema": fr["proto"].get("schema"), "seed": fr["proto"].get("seed")},
        "data_files_sha256": {name: sha256_file(data_dir / name) for name in ("features.npy", "labels.npy", "samples.jsonl", "dataset_meta.json")},
        "legacy_sources_sha256": {name: sha256_file(MLP_LEGACY / name) for name in ("model_mlp.py", "train_mlp.py")},
        "fold_clips": {"train_clips": fr["train_clips"], "val_clips": fr["val_clips"],
                       "n_train_clips": len(fr["train_clips"]), "n_val_clips": len(fr["val_clips"])},
        "row_split": {"n_train_rows": int(len(train_idx)), "n_val_rows": int(len(val_idx)),
                      "train_rows_sha256": hashlib.sha256(train_idx.tobytes()).hexdigest(),
                      "val_rows_sha256": hashlib.sha256(val_idx.tobytes()).hexdigest()},
        "train_class_counts": train_counts.tolist(), "val_class_counts": val_counts.tolist(),
        "normalization": norm_doc,
        "sampler": sampler_doc,
        "model_config": model.model_config(), "param_count": param_count,
        "optimizer": {"name": "adamw", "lr": float(args.lr), "weight_decay": float(args.weight_decay)},
        "loss": {"train_objective": "plain CE (weight=None), label_smoothing=0.0",
                 "train_eval_loss": "plain unweighted CE on fold train at epoch end (model.eval())",
                 "val_loss": "plain unweighted CE on fold val at epoch end (model.eval())",
                 "selection": "best = max val_macro_f1; tie -> lower val_loss; tie -> earlier epoch"},
        "label_smoothing": 0.0, "class_weighting": "none (only the sampler changes)",
        "epochs": int(args.epochs), "batch_size": int(args.batch_size),
        "dropout": [float(dropout[0]), float(dropout[1])],
        "deterministic": True, "torch_num_threads": int(torch.get_num_threads()),
        "device": str(device),
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                        "platform": platform.platform(), "gpu": torch.cuda.get_device_name(device)},
        "val_used_for_selection": True, "val_distribution_changed": False,
        "old_test_used": False, "test_evaluated": False,
    }
    _write_json(out_dir / "run_config.json", run_config)

    history_path = out_dir / "history.csv"
    columns = legacy.history_columns(NUM_CLASSES)
    if alpha is None:
        rng = np.random.default_rng(seed)
    else:
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed))
        weights_t = torch.tensor(sample_weights, dtype=torch.float64)
        assert torch.isfinite(weights_t).all() and float(weights_t.min()) > 0

    best_macro_f1: float | None = None
    best_val_loss: float | None = None
    best_epoch = 0
    best_val: dict[str, Any] | None = None
    last_val: dict[str, Any] | None = None
    sampled_counts_path = out_dir / "sampler_epoch_class_counts.csv"
    with open(history_path, "w", newline="", encoding="utf-8") as fh, \
            open(sampled_counts_path, "w", newline="", encoding="utf-8") as sfh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        sfh.write(",".join(["epoch"] + [f"count_{c}" for c in range(NUM_CLASSES)]) + "\n")
        fh.flush()
        print(f"[cv] config={args.config} alpha={alpha} fold={args.fold} seed={seed} device={device} "
              f"params={param_count} n_train={len(y_train)} n_val={len(y_val)} out={out_dir}", flush=True)
        print(f"[cv] train_counts={train_counts.tolist()} val_counts={val_counts.tolist()}", flush=True)
        for epoch in range(1, int(args.epochs) + 1):
            ep_t0 = time.perf_counter()
            model.train()
            if alpha is None:
                perm = rng.permutation(len(y_train)).astype(np.int64)
            else:
                sampler = WeightedRandomSampler(weights=weights_t, num_samples=len(y_train), replacement=True, generator=g)
                perm = np.asarray(list(sampler), dtype=np.int64)
                assert len(perm) == len(y_train)
            batches = legacy.make_batch_indices(perm, int(args.batch_size))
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
            # model.eval() metrics for BOTH train and val every epoch
            train_metrics = legacy.evaluate_model(model, X_train, y_train, CLASS_NAMES, device)
            val_metrics = legacy.evaluate_model(model, X_val, y_val, CLASS_NAMES, device)
            last_val = val_metrics
            time_sec = time.perf_counter() - ep_t0
            improved = (best_macro_f1 is None or best_val_loss is None or
                        float(val_metrics["macro_f1"]) > best_macro_f1 + 1e-12 or
                        (abs(float(val_metrics["macro_f1"]) - best_macro_f1) <= 1e-12 and
                         float(val_metrics["loss"]) < best_val_loss - 1e-12))
            if improved:
                best_macro_f1 = float(val_metrics["macro_f1"])
                best_val_loss = float(val_metrics["loss"])
                best_epoch = epoch
                best_val = val_metrics
            row = legacy.build_history_row(
                epoch=epoch, time_sec=time_sec, lr=float(args.lr), is_best=improved,
                train_opt_loss=train_opt_loss, train_metrics=train_metrics, val_metrics=val_metrics)
            writer.writerow(row)
            fh.flush()
            sc = np.bincount(y_train[perm], minlength=NUM_CLASSES).astype(int)
            sfh.write(",".join([str(epoch)] + [str(int(v)) for v in sc]) + "\n")
            sfh.flush()
            if improved:
                save_model_checkpoint(
                    out_dir / "best_model.pth", model, epoch=epoch,
                    metrics={"epoch": epoch, "train_opt_loss": train_opt_loss, "train": train_metrics, "val": val_metrics},
                    run_config=run_config, class_names=CLASS_NAMES,
                    extra={"config": args.config, "alpha": alpha, "fold": int(args.fold), "seed": seed,
                           "normalization": norm_doc})
            print(f"[cv] ep {epoch:03d}/{args.epochs} | tr_loss={train_opt_loss:.4f} tr_acc={train_metrics['accuracy']:.4f} "
                  f"tr_f1={train_metrics['macro_f1']:.4f} | val_loss={val_metrics['loss']:.4f} "
                  f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f} | {time_sec:.2f}s{' *best' if improved else ''}", flush=True)

    total_elapsed = time.perf_counter() - t_start
    assert best_val is not None and best_epoch > 0
    # reload best checkpoint and produce val predictions
    payload = load_checkpoint(out_dir / "best_model.pth", map_location="cpu")
    best_model = model_from_checkpoint(payload, strict=True).to(device)
    val_metrics_final, preds = legacy.evaluate_model(best_model, X_val, y_val, CLASS_NAMES, device, want_predictions=True)
    assert abs(val_metrics_final["macro_f1"] - best_val["macro_f1"]) < 1e-12
    np.savez_compressed(out_dir / "val_predictions.npz",
                        y_true=y_val.astype(np.int64), y_pred=preds["y_pred"].astype(np.int64),
                        probs=preds["probs"].astype(np.float32), row_indices=val_idx.astype(np.int64),
                        clip_ids=np.array([str(samples[i]["clip_id"]) for i in val_idx]),
                        fold=np.full(len(val_idx), int(args.fold), dtype=np.int64),
                        best_epoch=np.int64(best_epoch))

    run_config["status"] = "completed"
    run_config["finished_utc"] = utc_now()
    run_config["elapsed_sec"] = round(total_elapsed, 3)
    run_config["best_epoch"] = int(best_epoch)
    run_config["epochs_completed"] = int(args.epochs)
    run_config["early_stopped"] = False
    _write_json(out_dir / "run_config.json", run_config)
    metrics_doc = {
        "format": "v2-mlp-cv-metrics-v1",
        "status": "completed", "config": args.config, "alpha": alpha, "fold": int(args.fold), "seed": seed,
        "epochs": int(args.epochs), "best_epoch": int(best_epoch),
        "best_val": best_val, "last_val": last_val,
        "best_val_recomputed_from_checkpoint": val_metrics_final,
        "class_names": CLASS_NAMES, "rare_classes": RARE_CLASSES,
        "param_count": param_count, "elapsed_sec": round(total_elapsed, 3),
        "selection": "best = max val_macro_f1; tie -> lower val_loss; tie -> earlier epoch",
        "artifacts": {"run_config": "run_config.json", "history_csv": "history.csv",
                      "best_checkpoint": "best_model.pth", "val_predictions": "val_predictions.npz",
                      "sampler_epoch_class_counts": "sampler_epoch_class_counts.csv"},
        "old_test_used": False, "test_evaluated": False, "val_distribution_changed": False,
    }
    _write_json(out_dir / "metrics.json", metrics_doc)
    print(f"[cv] DONE best_epoch={best_epoch} val_f1={best_val['macro_f1']:.4f} val_acc={best_val['accuracy']:.4f} "
          f"elapsed={total_elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
