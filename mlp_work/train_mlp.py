#!/usr/bin/env python
"""MLP 训练 / 评估入口（M0 基线 MLP、M1 置信度门控关节注意力 MLP）。

数据契约（D:/kuangshan/data/mlp_dslmf_v1，由 mlp-data 生成）：
  features.npy (N,56) float32；labels.npy (N,) int64；splits.json 含 train/val/test 行索引；
  dataset_meta.json 含 class_names 与 channels（x_std,y_std,confidence,valid_mask）；
  samples.jsonl 与 features 行同序（本脚本不读取）。

重要约定：
  * 特征标准化（x_std/y_std）已在数据准备阶段**只用 train 统计量**完成；本脚本不再拟合任何
    归一化/类别统计（类别权重、阈值等只用 train 标签），不会用 val/test 拟合。
  * train 子命令只读取 train/val 两个 split 的数组，不评估 test；
    test 只能在用户显式执行 `eval --split test` 时加载。
  * 每 epoch 计算 train/val 的 loss、Accuracy、Macro-F1、每类 P/R/F1、混淆矩阵（sklearn），
    并以 val Macro-F1 选 best（平手时 val_loss 更低者优）；平手再保持较早 epoch。
  * train_loss = 该 epoch 优化目标均值（按 --class-weighting、--label-smoothing 配置；
    weighted CE 的 batch 平均），train_eval_loss / val_loss = 普通未加权 CE（epoch 末模型）。
  * M0/M1 的 forward 默认输出 softmax 概率；本脚本训练时显式调用 forward_logits 做 CE。
  * 置信度只作为 M1 注意力先验；本脚本不计算任何 risk 分数。

用法：
  python train_mlp.py train --variant M0 --seed 42 --epochs 60 --batch-size 128 \
      --lr 1e-3 --weight-decay 1e-4 --dropout 0.3,0.2 --class-weighting none \
      --label-smoothing 0.0 --out-dir runs/M0_seed42 --device auto
  python train_mlp.py train --variant M1 --seed 42 --epochs 60 --out-dir runs/M1_seed42
  python train_mlp.py eval --run-dir runs/M1_seed42 --split val
  python train_mlp.py eval --run-dir runs/M1_seed42 --split test   # 仅在明确需要时
  （也可以省略 train 子命令：python train_mlp.py --variant M0 ...）
"""
from __future__ import annotations

import os

# 让 CUDA 的 cuBLAS 在确定性模式下可复现；必须在第一次 CUDA 计算前设置。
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
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA_DIR = ROOT / "data" / "mlp_dslmf_v1"
DEFAULT_RUNS_DIR = HERE / "runs"

try:  # 作为脚本运行
    from model_mlp import (
        DEFAULT_ATTN_DIM,
        DEFAULT_DROPOUT,
        DEFAULT_HIDDEN_DIM,
        DEFAULT_HIDDEN_DIMS,
        DEFAULT_RELIABILITY_EPS,
        FEATURE_DIM,
        NUM_CHANNELS,
        NUM_CLASSES,
        NUM_JOINTS,
        build_model,
        count_parameters,
        load_checkpoint,
        model_from_checkpoint,
        parse_dropout,
        save_model_checkpoint,
    )
except ImportError:  # 作为包 mlp_work.train_mlp 导入
    from .model_mlp import (
        DEFAULT_ATTN_DIM,
        DEFAULT_DROPOUT,
        DEFAULT_HIDDEN_DIM,
        DEFAULT_HIDDEN_DIMS,
        DEFAULT_RELIABILITY_EPS,
        FEATURE_DIM,
        NUM_CHANNELS,
        NUM_CLASSES,
        NUM_JOINTS,
        build_model,
        count_parameters,
        load_checkpoint,
        model_from_checkpoint,
        parse_dropout,
        save_model_checkpoint,
    )

__all__ = [
    "DEFAULT_DATA_DIR", "DEFAULT_RUNS_DIR", "load_metadata", "load_splits",
    "split_checks", "load_split_arrays", "compute_class_weights",
    "compute_classification_metrics", "evaluate_model", "set_seed",
    "resolve_device", "run_train", "run_eval", "main",
]

EVAL_BATCH_SIZE = 256
RUN_CONFIG_NAME = "run_config.json"
HISTORY_NAME = "history.csv"
METRICS_NAME = "metrics.json"
BEST_NAME = "best_model.pth"
LAST_NAME = "last_model.pth"
KNOWN_ARTIFACT_NAMES = {RUN_CONFIG_NAME, HISTORY_NAME, METRICS_NAME, BEST_NAME, LAST_NAME}

CLASS_WEIGHT_FORMULAS = {
    "none": "w_c = 1 for every class",
    "balanced": "w_c = N / (C * n_c)  [equivalent to sklearn class_weight='balanced']",
    "mild": "w_c = sqrt(N / (C * n_c))  [square root of the balanced weights]",
}

BASE_HISTORY_COLUMNS = [
    "epoch", "time_sec", "lr", "is_best",
    "train_loss", "train_eval_loss", "val_loss",
    "train_accuracy", "val_accuracy",
    "train_macro_precision", "val_macro_precision",
    "train_macro_recall", "val_macro_recall",
    "train_macro_f1", "val_macro_f1",
    "train_weighted_f1", "val_weighted_f1",
]


# ===========================================================================
# small utilities
# ===========================================================================
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(obj: Any) -> Any:
    """Convert numpy / Path / tuple containers into plain JSON-serializable values."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def set_seed(seed: int, deterministic: bool = True) -> None:
    """固定 python / numpy / torch 随机种子；deterministic=True 时启用确定性设置。"""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # pragma: no cover - very old torch
            pass


def resolve_device(device: str | torch.device) -> torch.device:
    """解析 auto / cpu / cuda / cuda:N → torch.device。"""
    if isinstance(device, torch.device):
        return device
    spec = str(device).strip().lower()
    if spec == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda" or spec.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        if ":" in spec:
            try:
                idx = int(spec.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"invalid CUDA device specification: {device!r}") from exc
            if idx < 0 or idx >= torch.cuda.device_count():
                raise ValueError(f"CUDA device index {idx} out of range (count={torch.cuda.device_count()})")
        return torch.device(spec)
    raise ValueError(f"unsupported --device {device!r}; use auto / cpu / cuda / cuda:N")


def device_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {"device": str(device), "type": device.type}
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update({
            "device_index": int(idx),
            "name": props.name,
            "total_memory_bytes": int(props.total_memory),
            "capability": f"{props.major}.{props.minor}",
            "torch_cuda_version": torch.version.cuda,
        })
    return info


def _n_samples(data_dir: Path) -> int:
    labels_path = Path(data_dir) / "labels.npy"
    if labels_path.is_file():
        return int(np.load(labels_path, mmap_mode="r").shape[0])
    return int(np.load(Path(data_dir) / "features.npy", mmap_mode="r").shape[0])


def _artifact_known(name: str) -> bool:
    return name in KNOWN_ARTIFACT_NAMES or (name.startswith("eval_") and name.endswith((".json", ".npz")))


def _prepare_out_dir(out_dir: Path, overwrite: bool = False) -> None:
    """创建/清空 out-dir。默认拒绝覆盖非空目录；--overwrite 仅删除本脚本已知产物。"""
    out_dir = Path(out_dir)
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"--out-dir exists and is not a directory: {out_dir}")
        existing = list(out_dir.iterdir())
        if existing:
            if not overwrite:
                raise FileExistsError(
                    f"--out-dir is not empty: {out_dir}. Pass a new --out-dir or --overwrite "
                    "(only known MLP artifacts are removed)."
                )
            unknown = [p.name for p in existing if p.is_dir() or not _artifact_known(p.name)]
            if unknown:
                raise RuntimeError(
                    f"refusing --overwrite: {out_dir} contains non-artifact entries {unknown[:10]}"
                )
            for p in existing:
                p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# dataset loading (contract: data/mlp_dslmf_v1)
# ===========================================================================
DEFAULT_CHANNEL_ORDER = ("x_std", "y_std", "confidence", "valid_mask")


def load_metadata(data_dir: str | Path) -> dict[str, Any]:
    """读取 dataset_meta.json：class_names / channels / 置信度与 mask 通道下标。"""
    data_dir = Path(data_dir)
    meta_path = data_dir / "dataset_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"dataset_meta.json not found under {data_dir}")
    with open(meta_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    class_names = raw.get("class_names") or raw.get("classes")
    if not isinstance(class_names, (list, tuple)) or len(class_names) == 0:
        raise ValueError("dataset_meta.json: missing class_names list")
    class_names = [str(c) for c in class_names]
    if len(class_names) != NUM_CLASSES:
        raise ValueError(f"expected {NUM_CLASSES} class_names, got {len(class_names)}: {class_names}")
    if len(set(class_names)) != len(class_names):
        raise ValueError(f"class_names contain duplicates: {class_names}")

    channels = raw.get("channels") or raw.get("channel_names")
    channels_source = "dataset_meta.json"
    if channels is None:
        channels = list(DEFAULT_CHANNEL_ORDER)
        channels_source = "default (dataset_meta.json has no channels key)"
    channels = [str(c) for c in channels]
    if len(channels) != NUM_CHANNELS:
        raise ValueError(f"expected {NUM_CHANNELS} channels, got {channels}")
    lower = [c.strip().lower() for c in channels]
    if "confidence" not in lower or "valid_mask" not in lower:
        raise ValueError(f"channels {channels} must contain 'confidence' and 'valid_mask'")
    conf_index = lower.index("confidence")
    mask_index = lower.index("valid_mask")

    num_joints_raw = raw.get("num_joints", raw.get("num_keypoints", NUM_JOINTS))
    num_joints = int(num_joints_raw)
    if num_joints != NUM_JOINTS:
        raise ValueError(f"expected {NUM_JOINTS} joints, dataset_meta says {num_joints}")

    feature_dim = num_joints * NUM_CHANNELS
    if feature_dim != FEATURE_DIM:
        raise ValueError(f"expected feature dim {FEATURE_DIM}, got {feature_dim}")

    return {
        "class_names": class_names,
        "num_classes": len(class_names),
        "channels": channels,
        "channels_source": channels_source,
        "conf_index": int(conf_index),
        "mask_index": int(mask_index),
        "num_joints": int(num_joints),
        "num_channels": NUM_CHANNELS,
        "feature_dim": int(feature_dim),
        "standardization": raw.get("standardization"),
        "build_version": raw.get("build_version") or raw.get("schema_version"),
        "schema_version": raw.get("schema_version"),
    }


def load_splits(data_dir: str | Path, n_samples: int | None = None) -> dict[str, np.ndarray]:
    """读取 splits.json → {"train": int64[], "val": ..., "test": ...}，并校验索引合法/互斥。"""
    data_dir = Path(data_dir)
    split_path = data_dir / "splits.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"splits.json not found under {data_dir}")
    with open(split_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict) and isinstance(raw.get("splits"), dict):
        raw = raw["splits"]
    if not isinstance(raw, dict):
        raise ValueError("splits.json must be a JSON object with train/val/test index arrays")
    if n_samples is None:
        n_samples = _n_samples(data_dir)
    n = int(n_samples)
    out: dict[str, np.ndarray] = {}
    for key in ("train", "val", "test"):
        if key not in raw:
            raise KeyError(f"splits.json missing split {key!r}")
        value = raw[key]
        if isinstance(value, dict):  # tolerate {"indices": [...]}
            value = value.get("indices", value.get("index"))
        arr = np.asarray(value, dtype=np.int64).reshape(-1)
        if arr.size == 0:
            raise ValueError(f"split {key!r} is empty")
        if arr.min() < 0 or arr.max() >= n:
            raise ValueError(f"split {key!r} index out of range [0, {n})")
        if np.unique(arr).size != arr.size:
            raise ValueError(f"split {key!r} contains duplicate indices")
        out[key] = arr

    seen = np.zeros(n, dtype=bool)
    for key in ("train", "val", "test"):
        arr = out[key]
        if seen[arr].any():
            raise ValueError(f"split {key!r} overlaps an earlier split")
        seen[arr] = True
    return out


def split_checks(splits: dict[str, np.ndarray], n_samples: int) -> dict[str, Any]:
    covered = np.zeros(int(n_samples), dtype=bool)
    for arr in splits.values():
        covered[arr] = True
    return {
        "n_samples": int(n_samples),
        "sizes": {k: int(v.size) for k, v in splits.items()},
        "covered_rows": int(covered.sum()),
        "coverage_complete": bool(covered.all()),
        "disjoint": True,
        "ascending": {k: bool(np.all(np.diff(v) > 0)) for k, v in splits.items()},
    }


def load_split_arrays(
    data_dir: str | Path,
    split: str,
    meta: dict[str, Any] | None = None,
    splits: dict[str, np.ndarray] | None = None,
    validate: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取指定 split 的 (X float32 (n,56), y int64 (n,), row_indices int64 (n,))。

    只对请求的 split 索引做 fancy-index：train 子命令只请求 train/val，不会把 test 行读进来。
    """
    data_dir = Path(data_dir)
    if meta is None:
        meta = load_metadata(data_dir)
    if splits is None:
        splits = load_splits(data_dir)
    if split not in splits:
        raise KeyError(f"unknown split {split!r}; available: {sorted(splits)}")
    features_path = data_dir / "features.npy"
    labels_path = data_dir / "labels.npy"
    for p in (features_path, labels_path):
        if not p.is_file():
            raise FileNotFoundError(f"missing {p.name} under {data_dir}")
    X_all = np.load(features_path, mmap_mode="r")
    y_all = np.load(labels_path, mmap_mode="r")
    if X_all.ndim != 2 or X_all.shape[1] != meta["feature_dim"]:
        raise ValueError(f"features.npy shape {tuple(X_all.shape)} does not match expected (N,{meta['feature_dim']})")
    if y_all.ndim != 1 or y_all.shape[0] != X_all.shape[0]:
        raise ValueError(f"labels.npy shape {tuple(y_all.shape)} inconsistent with features.npy")
    idx = splits[split]
    X = np.array(X_all[idx], dtype=np.float32, copy=True)
    y = np.array(y_all[idx], dtype=np.int64, copy=True)
    if validate:
        if not np.isfinite(X).all():
            n_bad = int((~np.isfinite(X)).sum())
            raise ValueError(f"split {split!r}: features contain {n_bad} non-finite values")
        # mask_index / conf_index are channel positions within each joint's 4-dim block,
        # NOT flat column indices: reshape (N, V*C) -> (N, V, C).
        feat = X.reshape(X.shape[0], int(meta["num_joints"]), int(meta["num_channels"]))
        mask = feat[:, :, int(meta["mask_index"])]
        if not np.all((mask == 0.0) | (mask == 1.0)):
            raise ValueError(f"split {split!r}: valid_mask channel must be exactly 0/1")
        if y.min() < 0 or y.max() >= meta["num_classes"]:
            raise ValueError(f"split {split!r}: labels outside [0,{meta['num_classes']})")
    return X, y, idx


def _split_profile(X: np.ndarray, y: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
    # X is flat (N, V*C); reshape the per-joint mask/conf channels to (N, V).
    n = len(y)
    num_joints = int(meta["num_joints"])
    num_channels = int(meta["num_channels"])
    feat = X.reshape(n, num_joints, num_channels)
    mask = feat[:, :, int(meta["mask_index"])] > 0.5
    conf = feat[:, :, int(meta["conf_index"])]
    valid_conf = conf[mask]
    return {
        "n": int(len(y)),
        "class_counts": np.bincount(y, minlength=meta["num_classes"]).astype(int).tolist(),
        "valid_joint_ratio": float(mask.mean()) if mask.size else 0.0,
        "mean_valid_joints_per_sample": float(mask.sum(axis=1).mean()) if len(y) else 0.0,
        "all_invalid_rows": int((mask.sum(axis=1) == 0).sum()),
        "conf_min_valid": float(valid_conf.min()) if valid_conf.size else None,
        "conf_max_valid": float(valid_conf.max()) if valid_conf.size else None,
        "conf_mean_valid": float(valid_conf.mean()) if valid_conf.size else None,
        "feature_min": float(X.min()),
        "feature_max": float(X.max()),
    }


# ===========================================================================
# class weights / metrics
# ===========================================================================
def compute_class_weights(y_train: Sequence[int], num_classes: int = NUM_CLASSES, mode: str = "none") -> np.ndarray:
    """只用 train 标签的 numpy 类别权重。

    none: all ones; balanced: N/(C*n_c)（与 sklearn class_weight='balanced' 等价）;
    mild: sqrt(balanced)。缺失类别（train 中 n_c=0）权重记 0.0。
    """
    y = np.asarray(y_train, dtype=np.int64).reshape(-1)
    counts = np.bincount(y, minlength=int(num_classes)).astype(np.float64)
    if counts.size > int(num_classes):
        raise ValueError(f"labels exceed num_classes={num_classes}")
    n = float(counts.sum())
    if n <= 0:
        raise ValueError("cannot compute class weights from an empty training set")
    if mode == "none":
        return np.ones(int(num_classes), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        base = np.where(counts > 0, n / (float(num_classes) * counts), 0.0)
    if mode == "balanced":
        return base.astype(np.float64)
    if mode == "mild":
        return np.sqrt(base).astype(np.float64)
    raise ValueError(f"unknown class-weighting mode {mode!r}; use none / mild / balanced")


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Accuracy / Macro-F1 / 每类 P/R/F1 / 混淆矩阵（sklearn，labels 固定 0..C-1）。"""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.size == 0:
        raise ValueError("cannot compute metrics on an empty split")
    names = [str(c) for c in class_names]
    n_classes = len(names)
    labels = list(range(n_classes))
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = [
        {
            "class_index": i,
            "class_name": names[i],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(n_classes)
    ]
    return {
        "n_samples": int(y_true.size),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "confusion_matrix_layout": "rows=true class, cols=predicted class; class order = class_names",
    }


def evaluate_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    class_names: Sequence[str],
    device: torch.device | str,
    batch_size: int = EVAL_BATCH_SIZE,
    want_predictions: bool = False,
) -> Any:
    """在给定数组上评估：普通未加权 CE、Accuracy、Macro-F1、每类 P/R/F1、混淆矩阵。

    model.eval()，不更新权重。want_predictions=True 时返回 (metrics, {"probs", "y_true", "y_pred"})。
    """
    device = torch.device(device) if not isinstance(device, torch.device) else device
    model.eval()
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    n = int(y.size)
    if n == 0:
        raise ValueError("evaluate_model: empty dataset")
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    pred_parts: list[np.ndarray] = []
    prob_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, int(batch_size)):
            end = min(start + int(batch_size), n)
            xb = torch.from_numpy(np.ascontiguousarray(X[start:end])).to(device)
            yb = torch.from_numpy(y[start:end]).to(device)
            logits = model.forward_logits(xb)
            loss_sum += float(criterion(logits, yb).item()) * (end - start)
            probs = torch.softmax(logits, dim=-1)
            pred_parts.append(probs.argmax(dim=-1).cpu().numpy().astype(np.int64))
            if want_predictions:
                prob_parts.append(probs.float().cpu().numpy())
    y_pred = np.concatenate(pred_parts, axis=0) if pred_parts else np.zeros(0, dtype=np.int64)
    metrics = compute_classification_metrics(y, y_pred, class_names)
    metrics["loss"] = float(loss_sum / n)
    metrics["loss_note"] = "plain unweighted cross-entropy (no label smoothing)"
    if want_predictions:
        predictions = {
            "probs": np.concatenate(prob_parts, axis=0).astype(np.float32),
            "y_true": y.copy(),
            "y_pred": y_pred,
        }
        return metrics, predictions
    return metrics


# ===========================================================================
# history CSV helpers
# ===========================================================================
def history_columns(num_classes: int) -> list[str]:
    cols = list(BASE_HISTORY_COLUMNS)
    for split in ("train", "val"):
        for metric in ("precision", "recall", "f1", "support"):
            cols.extend(f"{split}_{metric}_{i}" for i in range(num_classes))
    for split in ("train", "val"):
        cols.extend(f"{split}_cm_{i}_{j}" for i in range(num_classes) for j in range(num_classes))
    return cols


def build_history_row(
    *,
    epoch: int,
    time_sec: float,
    lr: float,
    is_best: bool,
    train_opt_loss: float,
    train_metrics: dict[str, Any],
    val_metrics: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "epoch": int(epoch),
        "time_sec": round(float(time_sec), 3),
        "lr": float(lr),
        "is_best": 1 if is_best else 0,
        "train_loss": float(train_opt_loss),
        "train_eval_loss": float(train_metrics["loss"]),
        "val_loss": float(val_metrics["loss"]),
        "train_accuracy": float(train_metrics["accuracy"]),
        "val_accuracy": float(val_metrics["accuracy"]),
        "train_macro_precision": float(train_metrics["macro_precision"]),
        "val_macro_precision": float(val_metrics["macro_precision"]),
        "train_macro_recall": float(train_metrics["macro_recall"]),
        "val_macro_recall": float(val_metrics["macro_recall"]),
        "train_macro_f1": float(train_metrics["macro_f1"]),
        "val_macro_f1": float(val_metrics["macro_f1"]),
        "train_weighted_f1": float(train_metrics["weighted_f1"]),
        "val_weighted_f1": float(val_metrics["weighted_f1"]),
    }
    for split, m in (("train", train_metrics), ("val", val_metrics)):
        for pc in m["per_class"]:
            i = int(pc["class_index"])
            row[f"{split}_precision_{i}"] = float(pc["precision"])
            row[f"{split}_recall_{i}"] = float(pc["recall"])
            row[f"{split}_f1_{i}"] = float(pc["f1"])
            row[f"{split}_support_{i}"] = int(pc["support"])
        for i, cm_row in enumerate(m["confusion_matrix"]):
            for j, value in enumerate(cm_row):
                row[f"{split}_cm_{i}_{j}"] = int(value)
    return row


def _is_better_val(
    macro_f1: float,
    val_loss: float,
    best_macro_f1: float | None,
    best_val_loss: float | None,
    tol: float = 1e-12,
) -> bool:
    """best 选择：val Macro-F1 更高者；平手时 val_loss 更低者；再平手保持较早 epoch。"""
    if best_macro_f1 is None or best_val_loss is None:
        return True
    if macro_f1 > best_macro_f1 + tol:
        return True
    if abs(macro_f1 - best_macro_f1) <= tol and val_loss < best_val_loss - tol:
        return True
    return False


def make_batch_indices(perm: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """按 batch_size 切 permutation；若最后一块只有 1 个样本，则并入前一块（避免 BatchNorm1d 报错）。"""
    bs = int(batch_size)
    if bs < 2:
        raise ValueError("batch_size must be >= 2 because BatchNorm1d is used")
    batches = [perm[i:i + bs] for i in range(0, len(perm), bs)]
    if len(batches) >= 2 and len(batches[-1]) == 1:
        batches[-2] = np.concatenate([batches[-2], batches[-1]])
        batches.pop()
    if not batches or any(len(b) < 2 for b in batches):
        raise ValueError(
            f"training split too small for BatchNorm training (n_train={len(perm)}, batch_size={bs})"
        )
    return batches


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(v) for v in value)
    return value


# ===========================================================================
# TRAIN
# ===========================================================================
def _dataset_files_info(data_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for name in ("features.npy", "labels.npy", "splits.json", "dataset_meta.json"):
        p = data_dir / name
        if p.is_file():
            info[name] = {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)}
    return info


def _build_model_for_train(args: argparse.Namespace, meta: dict[str, Any], dropout: tuple[float, float]) -> nn.Module:
    common: dict[str, Any] = {
        "in_dim": meta["feature_dim"],
        "num_classes": meta["num_classes"],
        "dropout": list(dropout),
    }
    if args.variant == "M0":
        common["hidden_dims"] = list(DEFAULT_HIDDEN_DIMS)
    elif args.variant == "M1":
        common.update({
            "attn_dim": int(args.attn_dim),
            "hidden_dim": int(args.hidden_dim),
            "attention_bias": args.attention_bias,
            "reliability_eps": float(args.reliability_eps),
            "use_joint_embedding": bool(args.use_joint_embedding),
            "conf_index": int(meta["conf_index"]),
            "mask_index": int(meta["mask_index"]),
        })
    return build_model(args.variant, **common)


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    seed = int(args.seed)
    dropout = parse_dropout(args.dropout)
    if int(args.epochs) < 1:
        raise ValueError("--epochs must be >= 1")
    if int(args.batch_size) < 2:
        raise ValueError("--batch-size must be >= 2 (BatchNorm1d)")
    if float(args.lr) <= 0:
        raise ValueError("--lr must be > 0")
    if float(args.weight_decay) < 0:
        raise ValueError("--weight-decay must be >= 0")
    if not (0.0 <= float(args.label_smoothing) < 1.0):
        raise ValueError("--label-smoothing must be in [0, 1)")
    if int(args.patience) < 0:
        raise ValueError("--patience must be >= 0")
    if float(args.grad_clip) < 0:
        raise ValueError("--grad-clip must be >= 0")

    if int(args.num_threads) > 0:
        torch.set_num_threads(int(args.num_threads))
    set_seed(seed, deterministic=bool(args.deterministic))
    device = resolve_device(args.device)

    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else (DEFAULT_RUNS_DIR / f"{args.variant}_seed{seed}").resolve()
    )
    _prepare_out_dir(out_dir, overwrite=bool(args.overwrite))

    # ---- data (train/val only; test arrays are never loaded here) ----
    meta = load_metadata(data_dir)
    class_names = meta["class_names"]
    n_total = _n_samples(data_dir)
    splits = load_splits(data_dir, n_samples=n_total)
    checks = split_checks(splits, n_total)
    X_train, y_train, train_idx = load_split_arrays(data_dir, "train", meta, splits)
    X_val, y_val, val_idx = load_split_arrays(data_dir, "val", meta, splits)
    train_profile = _split_profile(X_train, y_train, meta)
    val_profile = _split_profile(X_val, y_val, meta)

    class_weights = compute_class_weights(y_train, meta["num_classes"], args.class_weighting)
    weights_list = [float(w) for w in class_weights.tolist()]
    class_weight_report = {
        "mode": args.class_weighting,
        "formula": CLASS_WEIGHT_FORMULAS[args.class_weighting],
        "computed_from": "train labels only",
        "train_class_counts": train_profile["class_counts"],
        "weights": weights_list,
        "mean_weight": float(np.mean(class_weights)),
    }

    # ---- model & optimizer ----
    model = _build_model_for_train(args, meta, dropout)
    param_count = count_parameters(model)
    model.to(device)
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    elif args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    else:
        raise ValueError(f"unsupported optimizer {args.optimizer!r}")

    weight_tensor = None
    if args.class_weighting != "none":
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion_train = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=float(args.label_smoothing))

    # ---- run config ----
    run_config: dict[str, Any] = {
        "format": "mlp-run-config-v1",
        "variant": args.variant,
        "status": "running",
        "started_utc": utc_now(),
        "argv": [str(a) for a in getattr(args, "_raw_argv", [])],
        "args": _jsonable({k: v for k, v in vars(args).items() if k != "func"}),
        "dropout_parsed": [float(dropout[0]), float(dropout[1])],
        "data_dir": str(data_dir),
        "data_files": _dataset_files_info(data_dir),
        "dataset": {
            "class_names": class_names,
            "channels": meta["channels"],
            "conf_index": meta["conf_index"],
            "mask_index": meta["mask_index"],
            "num_joints": meta["num_joints"],
            "feature_dim": meta["feature_dim"],
            "build_version": meta["build_version"],
            "schema_version": meta["schema_version"],
            "standardization": meta["standardization"],
        },
        "normalization": {
            "refit": False,
            "source": "precomputed x_std/y_std in data/mlp_dslmf_v1 (train statistics only); no fitting in this script",
        },
        "split_checks": checks,
        "train_profile": train_profile,
        "val_profile": val_profile,
        "class_weighting": class_weight_report,
        "model_config": model.model_config(),
        "param_count": param_count,
        "optimizer": {"name": args.optimizer, "lr": float(args.lr), "weight_decay": float(args.weight_decay)},
        "label_smoothing": float(args.label_smoothing),
        "loss": {
            "train_objective": "weighted CE with configured label_smoothing (weight=None for none)",
            "train_eval_loss": "plain unweighted CE on train split at epoch end",
            "val_loss": "plain unweighted CE on val split at epoch end",
            "selection": "best = max val_macro_f1; tie -> lower val_loss; tie -> earlier epoch",
        },
        "seed": seed,
        "deterministic": bool(args.deterministic),
        "torch_num_threads": int(torch.get_num_threads()),
        "device": str(device),
        "device_info": device_info(device),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "test_evaluated": False,
        "test_untouched": True,
        "test_note": "train reads train/val arrays only; test is evaluated only by explicit `eval --split test`.",
    }
    run_config_path = out_dir / RUN_CONFIG_NAME
    with open(run_config_path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(run_config), fh, ensure_ascii=False, indent=2)

    # ---- training loop ----
    n_train = int(len(y_train))
    n_val = int(len(y_val))
    columns = history_columns(meta["num_classes"])
    history_path = out_dir / HISTORY_NAME
    rng = np.random.default_rng(seed)
    best_macro_f1: float | None = None
    best_val_loss: float | None = None
    best_epoch = 0
    best_val: dict[str, Any] | None = None
    last_val: dict[str, Any] | None = None
    epochs_run = 0
    early_stopped = False
    no_improve = 0
    lr_now = float(args.lr)

    print(f"[train] variant={args.variant} seed={seed} device={device} params={param_count} "
          f"n_train={n_train} n_val={n_val} out_dir={out_dir}", flush=True)
    print(f"[train] class_weights[{args.class_weighting}]={weights_list}", flush=True)

    with open(history_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        fh.flush()
        for epoch in range(1, int(args.epochs) + 1):
            ep_t0 = time.perf_counter()
            model.train()
            perm = rng.permutation(n_train)
            batches = make_batch_indices(perm, int(args.batch_size))
            opt_loss_sum = 0.0
            seen = 0
            for batch_idx in batches:
                xb = torch.from_numpy(np.ascontiguousarray(X_train[batch_idx])).to(device)
                yb = torch.from_numpy(y_train[batch_idx]).to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model.forward_logits(xb)
                loss = criterion_train(logits, yb)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite training loss at epoch {epoch}")
                loss.backward()
                if float(args.grad_clip) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                optimizer.step()
                opt_loss_sum += float(loss.detach().cpu().item()) * len(batch_idx)
                seen += int(len(batch_idx))
            train_opt_loss = opt_loss_sum / max(seen, 1)

            train_metrics = evaluate_model(model, X_train, y_train, class_names, device, batch_size=EVAL_BATCH_SIZE)
            val_metrics = evaluate_model(model, X_val, y_val, class_names, device, batch_size=EVAL_BATCH_SIZE)
            last_val = val_metrics
            time_sec = time.perf_counter() - ep_t0

            improved = _is_better_val(
                float(val_metrics["macro_f1"]), float(val_metrics["loss"]), best_macro_f1, best_val_loss
            )
            if improved:
                best_macro_f1 = float(val_metrics["macro_f1"])
                best_val_loss = float(val_metrics["loss"])
                best_epoch = epoch
                best_val = val_metrics
                no_improve = 0
            else:
                no_improve += 1

            row = build_history_row(
                epoch=epoch, time_sec=time_sec, lr=lr_now, is_best=improved,
                train_opt_loss=train_opt_loss, train_metrics=train_metrics, val_metrics=val_metrics,
            )
            writer.writerow(row)
            fh.flush()
            epochs_run = epoch

            checkpoint_metrics = {
                "epoch": epoch,
                "train_opt_loss": float(train_opt_loss),
                "train": train_metrics,
                "val": val_metrics,
            }
            common_extra: dict[str, Any] = {
                "feature_dim": int(meta["feature_dim"]),
                "channels": meta["channels"],
                "conf_index": int(meta["conf_index"]),
                "mask_index": int(meta["mask_index"]),
                "seed": seed,
                "best_epoch": int(best_epoch),
                "class_weighting": args.class_weighting,
                "class_weights": weights_list,
            }
            if improved:
                save_model_checkpoint(
                    out_dir / BEST_NAME, model, epoch=epoch, metrics=checkpoint_metrics,
                    run_config=run_config, class_names=class_names, extra=common_extra,
                )
            last_extra = dict(common_extra)
            last_extra["optimizer_state_dict"] = _to_cpu(optimizer.state_dict())
            save_model_checkpoint(
                out_dir / LAST_NAME, model, epoch=epoch, metrics=checkpoint_metrics,
                run_config=run_config, class_names=class_names, extra=last_extra,
            )
            print(
                f"[train] epoch {epoch:03d}/{int(args.epochs)} | "
                f"train_loss={train_opt_loss:.4f} train_eval_loss={train_metrics['loss']:.4f} "
                f"train_acc={train_metrics['accuracy']:.4f} train_f1={train_metrics['macro_f1']:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"val_f1={val_metrics['macro_f1']:.4f} | {time_sec:.2f}s{' *best' if improved else ''}",
                flush=True,
            )
            if int(args.patience) > 0 and no_improve >= int(args.patience):
                early_stopped = True
                print(f"[train] early stop at epoch {epoch}: no val Macro-F1 improvement for {no_improve} epochs", flush=True)
                break

    total_elapsed = time.perf_counter() - t_start
    finished_utc = utc_now()
    if best_val is None:  # defensive; loop always runs at least once
        raise RuntimeError("training loop did not run")

    run_config["status"] = "completed"
    run_config["finished_utc"] = finished_utc
    run_config["elapsed_sec"] = round(total_elapsed, 3)
    run_config["epochs_completed"] = epochs_run
    run_config["early_stopped"] = bool(early_stopped)
    run_config["best_epoch"] = int(best_epoch)
    with open(run_config_path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(run_config), fh, ensure_ascii=False, indent=2)

    metrics_doc: dict[str, Any] = {
        "format": "mlp-metrics-v1",
        "status": "completed",
        "variant": args.variant,
        "seed": seed,
        "epochs_planned": int(args.epochs),
        "epochs_completed": int(epochs_run),
        "early_stopped": bool(early_stopped),
        "best_epoch": int(best_epoch),
        "best_val": best_val,
        "last_epoch": int(epochs_run),
        "last_val": last_val,
        "class_names": class_names,
        "param_count": param_count,
        "artifacts": {
            "run_config": RUN_CONFIG_NAME,
            "history_csv": HISTORY_NAME,
            "best_checkpoint": BEST_NAME,
            "last_checkpoint": LAST_NAME,
        },
        "selection": "best = max val_macro_f1; tie -> lower val_loss; tie -> earlier epoch",
        "test_evaluated": False,
        "test_untouched": True,
        "elapsed_sec": round(total_elapsed, 3),
        "finished_utc": finished_utc,
        "device": str(device),
    }
    with open(out_dir / METRICS_NAME, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(metrics_doc), fh, ensure_ascii=False, indent=2)

    print(
        f"[train] DONE best_epoch={best_epoch} best_val_macro_f1={best_val['macro_f1']:.4f} "
        f"best_val_acc={best_val['accuracy']:.4f} best_val_loss={best_val['loss']:.4f} | elapsed={total_elapsed:.1f}s",
        flush=True,
    )
    print(f"[train] artifacts: {out_dir}", flush=True)
    print("[train] NOTE: test split was NOT evaluated. Run `train_mlp.py eval --split test` only when authorized.", flush=True)
    return metrics_doc


# ===========================================================================
# EVAL
# ===========================================================================
def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    if args.run_dir is None and args.checkpoint is None:
        raise ValueError("eval requires --run-dir (and optional --which) or --checkpoint PATH")
    if args.checkpoint is not None:
        ckpt_path = Path(args.checkpoint).expanduser().resolve()
        run_dir = ckpt_path.parent
    else:
        run_dir = Path(args.run_dir).expanduser().resolve()
        ckpt_path = run_dir / ("best_model.pth" if args.which == "best" else "last_model.pth")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    if int(args.num_threads) > 0:
        torch.set_num_threads(int(args.num_threads))
    device = resolve_device(args.device)
    payload = load_checkpoint(ckpt_path, map_location="cpu")
    variant = str(payload.get("variant") or payload["model_config"].get("variant"))

    run_config: dict[str, Any] = {}
    rc_path = run_dir / RUN_CONFIG_NAME
    if rc_path.is_file():
        with open(rc_path, "r", encoding="utf-8") as fh:
            run_config = json.load(fh)
    elif isinstance(payload.get("run_config"), dict):
        run_config = payload["run_config"]

    class_names = payload.get("class_names") or run_config.get("class_names")
    if not class_names:
        raise ValueError("cannot determine class_names from checkpoint or run_config")
    class_names = [str(c) for c in class_names]

    if args.data_dir is not None:
        data_dir = Path(args.data_dir).expanduser().resolve()
    elif run_config.get("data_dir"):
        data_dir = Path(run_config["data_dir"]).expanduser().resolve()
    else:
        data_dir = DEFAULT_DATA_DIR
    meta = load_metadata(data_dir)
    if meta["class_names"] != class_names:
        raise ValueError(
            f"class_names mismatch: checkpoint={class_names} vs dataset_meta={meta['class_names']}"
        )
    model_cfg = payload["model_config"]
    if str(model_cfg.get("variant")) == "M1":
        if int(model_cfg.get("conf_index", -1)) != int(meta["conf_index"]) or int(model_cfg.get("mask_index", -1)) != int(meta["mask_index"]):
            raise ValueError("checkpoint M1 conf_index/mask_index do not match dataset channels")

    n_total = _n_samples(data_dir)
    splits = load_splits(data_dir, n_samples=n_total)
    if args.split not in splits:
        raise ValueError(f"split {args.split!r} not present in splits.json")
    X, y, idx = load_split_arrays(data_dir, args.split, meta, splits)

    model = model_from_checkpoint(payload)
    model.to(device)
    metrics, predictions = evaluate_model(
        model, X, y, class_names, device, batch_size=int(args.batch_size), want_predictions=True,
    )

    total_elapsed = time.perf_counter() - t0
    stem = ckpt_path.stem
    if args.out is not None:
        out_path = Path(args.out).expanduser().resolve()
    else:
        suffix = "" if stem == "best_model" else f"_{stem}"
        out_path = run_dir / f"eval_{args.split}{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "format": "mlp-eval-v1",
        "generated_utc": utc_now(),
        "split": args.split,
        "explicit_eval": True,
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": payload.get("epoch"),
        "variant": variant,
        "which": args.which if args.checkpoint is None else None,
        "checkpoint_val_macro_f1_at_save": ((payload.get("metrics") or {}).get("val") or {}).get("macro_f1"),
        "data_dir": str(data_dir),
        "class_names": class_names,
        "n_samples": int(len(y)),
        "batch_size": int(args.batch_size),
        "device": str(device),
        "metrics": metrics,
        "elapsed_sec": round(total_elapsed, 3),
        "note": "Explicit evaluation on the requested split. Training never evaluates test.",
    }
    if args.save_predictions:
        pred_path = out_path.with_name(out_path.stem + "_predictions.npz")
        np.savez_compressed(
            pred_path,
            probs=predictions["probs"].astype(np.float32),
            y_true=predictions["y_true"].astype(np.int64),
            y_pred=predictions["y_pred"].astype(np.int64),
            row_indices=np.asarray(idx, dtype=np.int64),
        )
        result["predictions_npz"] = str(pred_path)

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(result), fh, ensure_ascii=False, indent=2)

    print(
        f"[eval] split={args.split} variant={variant} ckpt_epoch={payload.get('epoch')} "
        f"n={len(y)} | loss={metrics['loss']:.4f} acc={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} weighted_f1={metrics['weighted_f1']:.4f}",
        flush=True,
    )
    for pc in metrics["per_class"]:
        print(
            f"[eval]   {pc['class_index']} {pc['class_name']:<14s} P={pc['precision']:.4f} "
            f"R={pc['recall']:.4f} F1={pc['f1']:.4f} n={pc['support']}",
            flush=True,
        )
    print(f"[eval] wrote {out_path}", flush=True)
    return result


# ===========================================================================
# CLI
# ===========================================================================
def _add_common_device_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N (default: auto)")
    p.add_argument("--num-threads", type=int, default=0, help="torch.set_num_threads if > 0")


def add_train_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "train",
        help="train M0/M1 on train split, select best by val Macro-F1 (never touches test)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--variant", type=str.upper, choices=["M0", "M1"], default="M0", help="M0 baseline or M1 gated joint-attention MLP")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="dataset dir (features.npy/labels.npy/splits.json/dataset_meta.json)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", default="0.3,0.2", help="'0.3,0.2' (M0: after 128/64; M1: after agg/after 64) or one value for both")
    p.add_argument("--class-weighting", choices=["none", "mild", "balanced"], default="none", help="train-only class weights for CE: none / mild=sqrt(balanced) / balanced=N/(C*n_c)")
    p.add_argument("--label-smoothing", type=float, default=0.0, help="label smoothing for the training CE loss (0 = off)")
    p.add_argument("--out-dir", default=None, help="output dir; default: mlp_work/runs/<variant>_seed<seed>")
    p.add_argument("--overwrite", action="store_true", help="allow reusing a non-empty out-dir (removes only known MLP artifacts)")
    _add_common_device_args(p)
    # M1 specific
    p.add_argument("--attn-dim", type=int, default=DEFAULT_ATTN_DIM, help="M1 per-joint encoder / attention dim d (default 32)")
    p.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM, help="M1 aggregated-feature hidden dim before the 8-class head")
    p.add_argument("--attention-bias", choices=["conf", "none"], default="conf", help="M1 attention logit += log(conf+eps) ('conf'); 'none' = ablation without reliability bias")
    p.add_argument("--reliability-eps", type=float, default=DEFAULT_RELIABILITY_EPS, help="eps inside log(conf+eps) for the M1 reliability bias")
    p.add_argument("--use-joint-embedding", action="store_true", help="M1 ablation: add learnable per-joint index embedding to the shared encoder tokens")
    # extras
    p.add_argument("--optimizer", choices=["adamw", "adam"], default="adamw")
    p.add_argument("--grad-clip", type=float, default=0.0, help="global grad-norm clip; 0 = off")
    p.add_argument("--patience", type=int, default=0, help="early stop after N epochs without val Macro-F1 improvement; 0 = off")
    p.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True, help="seeded deterministic mode (cudnn deterministic etc.); use --no-deterministic to disable")
    p.set_defaults(func=run_train)


def add_eval_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "eval",
        help="evaluate a saved checkpoint on an explicitly chosen split (val or test)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--run-dir", default=None, help="run directory containing best_model.pth/last_model.pth")
    p.add_argument("--which", choices=["best", "last"], default="best", help="which checkpoint under --run-dir (ignored if --checkpoint is given)")
    p.add_argument("--checkpoint", default=None, help="explicit checkpoint path (overrides --run-dir/--which)")
    p.add_argument("--split", choices=["val", "test"], default="val", help="split to evaluate; test only on explicit request")
    p.add_argument("--data-dir", default=None, help="dataset dir (default: run_config.json data_dir, else default data dir)")
    p.add_argument("--batch-size", type=int, default=EVAL_BATCH_SIZE)
    p.add_argument("--out", default=None, help="output JSON path; default <run-dir>/eval_<split>.json (or _<ckpt-stem> for non-best checkpoints)")
    p.add_argument("--save-predictions", action="store_true", help="also write eval_<split>_predictions.npz (probs/y_true/y_pred/row_indices)")
    _add_common_device_args(p)
    p.set_defaults(func=run_eval)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_mlp.py",
        description="MLP (M0 baseline / M1 confidence-gated joint-attention) training and evaluation for the 8-class DSLMF task.",
    )
    sub = parser.add_subparsers(dest="command")
    add_train_parser(sub)
    add_eval_parser(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not raw:
        parser.print_help()
        return 0
    # 允许省略 train 子命令：python train_mlp.py --variant M0 ...
    if raw[0] not in ("train", "eval") and raw[0] not in ("-h", "--help"):
        raw = ["train"] + raw
    args = parser.parse_args(raw)
    if getattr(args, "command", None) is None:
        parser.print_help()
        return 0
    args._raw_argv = raw
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
