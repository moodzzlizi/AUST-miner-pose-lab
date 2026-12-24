#!/usr/bin/env python
"""DsLMF ST-GCN B0/C1/C2 training and evaluation entrypoint.

Modes
-----
train (default) : train one variant on data/stgcn_dslmf_v2, select the best
                  epoch on the *validation* split only (max val Macro-F1,
                  tie -> min val loss) and write run_config.json, history.csv,
                  metrics.json, best_model.pth, last_model.pth.
eval            : load a saved checkpoint and evaluate it on val or test
                  (never run during training; the test split is only ever
                  opened by an explicit --mode eval --eval-split test call).
smoke           : synthetic-only self test (never touches the real dataset):
                  3-variant forward/backward, shape / gradient / parameter
                  count checks, T=8 -> T=2 dynamic adjacency, zero-reliability
                  edge cases, save/load consistency and a tiny end-to-end
                  synthetic training run through the real CLI.

Examples
--------
  python train_eval.py --data-dir D:\\kuangshan\\data\\stgcn_dslmf_v2 \
      --variant C1 --seed 42 --epochs 30 --batch-size 32 --lr 1e-3 \
      --weight-decay 1e-4 --class-weighting none \
      --out-dir D:\\kuangshan\\stgcn_work\\agent_training\\runs\\C1_seed42

  python train_eval.py --mode eval --checkpoint <run>\\best_model.pth --eval-split val
  python train_eval.py --mode smoke --device cpu
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Required for deterministic cuBLAS GEMMs; must be set before CUDA is initialised.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
try:
    from . import model_variants as mv
except ImportError:
    import model_variants as mv

DEFAULT_DATA_DIR = str(_ROOT / 'data' / 'stgcn_dslmf_v2')
DEFAULT_RUNS_DIR = _HERE / 'agent_training' / 'runs'
DEFAULT_SMOKE_DIR = _HERE / 'agent_training' / 'smoke'

HISTORY_COLUMNS = [
    'epoch',
    'train_loss', 'train_loss_unweighted', 'train_acc', 'train_macro_f1',
    'val_loss', 'val_loss_unweighted', 'val_acc', 'val_macro_f1',
    'train_time_s', 'val_time_s', 'epoch_time_s', 'lr',
]


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python / numpy / torch and (optionally) request deterministic ops."""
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
        except TypeError:  # older torch without warn_only
            torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)


def resolve_device(device) -> torch.device:
    """`auto` -> cuda if available else cpu; otherwise torch.device(device)."""
    s = str(device or 'auto').strip().lower()
    if s == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(s)


# --------------------------------------------------------------------------- #
# dataset loading (train / val only during training; test only in eval mode)
# --------------------------------------------------------------------------- #
def load_metadata(data_dir) -> dict:
    path = Path(data_dir) / 'dataset_meta.json'
    if not path.is_file():
        raise FileNotFoundError(f'dataset metadata not found: {path}')
    meta = json.loads(path.read_text(encoding='utf-8'))
    names = meta.get('class_names')
    if not isinstance(names, list) or len(names) != mv.NUM_CLASSES:
        raise ValueError(
            f"dataset_meta.json class_names must be a list of {mv.NUM_CLASSES} names, got {names!r}"
        )
    if int(meta.get('num_classes', mv.NUM_CLASSES)) != mv.NUM_CLASSES:
        raise ValueError(f"expected num_classes={mv.NUM_CLASSES}, got {meta.get('num_classes')!r}")
    if 'T' in meta and int(meta['T']) != mv.T_FRAMES:
        raise ValueError(f"expected T={mv.T_FRAMES}, got {meta['T']!r}")
    if 'num_keypoints' in meta and int(meta['num_keypoints']) != mv.NUM_NODES:
        raise ValueError(f"expected V={mv.NUM_NODES}, got {meta['num_keypoints']!r}")
    if 'M' in meta and int(meta['M']) != mv.M_INSTANCES:
        raise ValueError(f"expected M={mv.M_INSTANCES}, got {meta['M']!r}")
    return meta


def load_split(data_dir, split: str):
    """Load one split: (x float32 ndarray, labels int64 ndarray, names list).

    File contract: <split>_data.npy = (N, 4, T=8, V=14, M=1) float32 with
    channels [x_std, y_std, confidence, valid_mask]; <split>_label.pkl =
    (names, labels) with integer labels 0..7.  Data are already standardised
    and are used as stored (no further normalisation).
    """
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'unknown split {split!r}')
    data_dir = Path(data_dir)
    data_path = data_dir / f'{split}_data.npy'
    label_path = data_dir / f'{split}_label.pkl'
    if not data_path.is_file():
        raise FileNotFoundError(f'missing data file: {data_path}')
    if not label_path.is_file():
        raise FileNotFoundError(f'missing label file: {label_path}')
    x = np.load(data_path, allow_pickle=False)
    with open(label_path, 'rb') as f:
        obj = pickle.load(f)
    if not (isinstance(obj, (tuple, list)) and len(obj) == 2):
        raise ValueError(f'{label_path}: expected pickle tuple (names, labels)')
    names, labels = obj
    labels = np.asarray(labels).astype(np.int64).reshape(-1)
    expected = (mv.IN_CHANNELS, mv.T_FRAMES, mv.NUM_NODES, mv.M_INSTANCES)
    if x.ndim != 5 or tuple(x.shape[1:]) != expected:
        raise ValueError(
            f'{data_path}: expected shape (N,{expected[0]},{expected[1]},{expected[2]},{expected[3]}), '
            f'got {tuple(x.shape)}'
        )
    n = x.shape[0]
    if len(names) != n:
        raise ValueError(f'{label_path}: len(names)={len(names)} != N={n}')
    if len(labels) != n:
        raise ValueError(f'{label_path}: len(labels)={len(labels)} != N={n}')
    if n == 0:
        raise ValueError(f'{split}: empty split')
    if int(labels.min()) < 0 or int(labels.max()) >= mv.NUM_CLASSES:
        raise ValueError(
            f'{label_path}: labels must be in [0,{mv.NUM_CLASSES - 1}], '
            f'got min={int(labels.min())} max={int(labels.max())}'
        )
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f'{data_path}: contains NaN/Inf')
    return x, labels, list(names)


def class_weights_from_labels(labels, num_classes: int = mv.NUM_CLASSES):
    """Class-balanced CE weights n_samples / (num_classes * count); missing class -> 0."""
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    weights = np.zeros(num_classes, dtype=np.float64)
    nz = counts > 0
    weights[nz] = float(len(labels)) / (float(num_classes) * counts[nz])
    return weights, counts.astype(np.int64)


# --------------------------------------------------------------------------- #
# metrics (sklearn)
# --------------------------------------------------------------------------- #
def classification_metrics(y_true, y_pred, class_names) -> dict:
    """Accuracy / Macro-F1 and per-class P/R/F1 / support / confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    labels = list(range(len(class_names)))
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='macro', zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(macro_f1),
        'macro_precision': float(macro_p),
        'macro_recall': float(macro_r),
        'n_samples': int(len(y_true)),
        'per_class': [
            {
                'class_id': int(i),
                'class_name': str(class_names[i]),
                'precision': float(p[i]),
                'recall': float(r[i]),
                'f1': float(f1[i]),
                'support': int(support[i]),
            }
            for i in labels
        ],
        'confusion_matrix': cm.astype(int).tolist(),
        'confusion_matrix_labels': [str(c) for c in class_names],
        'confusion_matrix_axis': 'rows=true labels, columns=predicted labels (order = class_names)',
    }


# --------------------------------------------------------------------------- #
# model / optimizer / loaders
# --------------------------------------------------------------------------- #
def _make_optimizer(args, model):
    """AdamW (decoupled weight decay, default) or SGD (L2 weight decay)."""
    if args.optimizer == 'adamw':
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        desc = {
            'name': 'AdamW',
            'lr': float(args.lr),
            'weight_decay': float(args.weight_decay),
            'weight_decay_semantics': 'decoupled weight decay (torch.optim.AdamW)',
            'betas': [0.9, 0.999],
            'eps': 1e-8,
        }
    elif args.optimizer == 'sgd':
        opt = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            nesterov=bool(args.nesterov),
        )
        desc = {
            'name': 'SGD',
            'lr': float(args.lr),
            'weight_decay': float(args.weight_decay),
            'weight_decay_semantics': 'L2 penalty added to gradients (torch.optim.SGD)',
            'momentum': float(args.momentum),
            'nesterov': bool(args.nesterov),
        }
    else:
        raise ValueError(f'unknown optimizer {args.optimizer!r}')
    return opt, desc


def _make_loader(x_np, y_np, batch_size: int, shuffle: bool, seed: int = 0):
    x_t = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
    y_t = torch.from_numpy(np.ascontiguousarray(y_np, dtype=np.int64))
    ds = torch.utils.data.TensorDataset(x_t, y_t)
    gen = None
    if shuffle:
        gen = torch.Generator()
        gen.manual_seed(int(seed))
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        drop_last=False, generator=gen,
    )


# --------------------------------------------------------------------------- #
# one epoch of training / evaluation
# --------------------------------------------------------------------------- #
def _run_train_epoch(model, loader, criterion, optimizer, device, class_names, grad_clip: float = 0.0):
    model.train()
    loss_sum = 0.0
    loss_unweighted_sum = 0.0
    seen = 0
    y_true, y_pred = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=False)
        yb = yb.to(device, non_blocking=False)
        out = model(xb)
        loss = criterion(out, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip and grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        bs = int(yb.size(0))
        loss_sum += float(loss.detach().item()) * bs
        loss_unweighted_sum += float(F.cross_entropy(out.detach(), yb, reduction='sum').item())
        seen += bs
        y_true.append(yb.detach().cpu().numpy())
        y_pred.append(out.detach().argmax(dim=1).cpu().numpy())
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    m = classification_metrics(y_true, y_pred, class_names)
    m['loss'] = float(loss_sum / max(seen, 1))
    m['loss_unweighted'] = float(loss_unweighted_sum / max(seen, 1))
    return m


@torch.no_grad()
def _run_eval_epoch(model, loader, criterion, device, class_names):
    model.eval()
    loss_sum = 0.0
    loss_unweighted_sum = 0.0
    seen = 0
    y_true, y_pred = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=False)
        yb = yb.to(device, non_blocking=False)
        out = model(xb)
        loss = criterion(out, yb)
        bs = int(yb.size(0))
        loss_sum += float(loss.item()) * bs
        loss_unweighted_sum += float(F.cross_entropy(out, yb, reduction='sum').item())
        seen += bs
        y_true.append(yb.cpu().numpy())
        y_pred.append(out.argmax(dim=1).cpu().numpy())
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    m = classification_metrics(y_true, y_pred, class_names)
    m['loss'] = float(loss_sum / max(seen, 1))
    m['loss_unweighted'] = float(loss_unweighted_sum / max(seen, 1))
    return m


def _is_better_val(val_macro_f1: float, val_loss: float, best) -> bool:
    """Selection rule: higher val Macro-F1; tie (|diff| <= 1e-12) -> lower val loss."""
    if best is None:
        return True
    if val_macro_f1 > best['val_macro_f1'] + 1e-12:
        return True
    if abs(val_macro_f1 - best['val_macro_f1']) <= 1e-12 and val_loss < best['val_loss'] - 1e-12:
        return True
    return False


def _checkpoint_payload(state_dict, variant, args_dict, epoch, metrics, class_names, class_weights, model_cfg) -> dict:
    return {
        'format_version': 'stgcn-b0c1c2-ckpt-v1',
        'state_dict': {k: v.detach().cpu() for k, v in state_dict.items()},
        'variant': str(variant),
        'epoch': int(epoch),
        'metrics': metrics,
        'args': args_dict,
        'class_names': list(class_names),
        'class_weights': None if class_weights is None else [float(w) for w in class_weights],
        'model_config': model_cfg,
        'selection': {'primary': 'val_macro_f1 (max)', 'tie_breaker': 'val_loss (min)'},
    }


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def run_train(args) -> dict:
    """Train one variant end-to-end on the real dataset (train + val only)."""
    started = time.perf_counter()
    data_dir = Path(args.data_dir) if args.data_dir else Path(DEFAULT_DATA_DIR)
    args.data_dir = str(data_dir)
    if not args.out_dir:
        args.out_dir = str(DEFAULT_RUNS_DIR / f'{args.variant}_seed{args.seed}')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # deterministic setup before model construction / data order
    set_seed(int(args.seed), bool(args.deterministic))
    device = resolve_device(args.device)

    meta = load_metadata(data_dir)
    class_names = list(meta['class_names'])

    # Training reads ONLY train + val. The test split is never opened here.
    x_train, y_train, _ = load_split(data_dir, 'train')
    x_val, y_val, _ = load_split(data_dir, 'val')
    train_counts = np.bincount(y_train, minlength=mv.NUM_CLASSES)
    val_counts = np.bincount(y_val, minlength=mv.NUM_CLASSES)

    class_weights = None
    if args.class_weighting == 'balanced':
        class_weights, _ = class_weights_from_labels(y_train, mv.NUM_CLASSES)
        if np.any(train_counts == 0):
            print('[warn] some classes have zero train windows; their balanced weight is 0: '
                  + str(np.where(train_counts == 0)[0].tolist()))

    model = mv.build_model(
        args.variant,
        norm_axis=args.c1_norm_axis,
        eps=args.c1_eps,
    )
    model_cfg = mv.model_config(args.variant, norm_axis=args.c1_norm_axis, eps=args.c1_eps)
    param_counts = mv.count_parameters(model)
    model.to(device)

    if class_weights is not None:
        w_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=w_t)
        criterion_desc = 'CrossEntropyLoss(weight=balanced class weights, computed from train labels only)'
    else:
        criterion = nn.CrossEntropyLoss()
        criterion_desc = 'CrossEntropyLoss(unweighted mean over samples)'

    optimizer, opt_desc = _make_optimizer(args, model)
    if args.optimizer == 'sgd' and args.nesterov and args.momentum <= 0:
        raise ValueError('nesterov SGD requires momentum > 0')

    train_loader = _make_loader(x_train, y_train, args.batch_size, True, seed=int(args.seed))
    val_loader = _make_loader(x_val, y_val, args.batch_size, False)

    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    run_config = {
        'format': 'stgcn-b0c1c2-run-config-v1',
        'created_at_utc': utc_now(),
        'args': args_dict,
        'variant': str(args.variant),
        'model_config': model_cfg,
        'param_counts': param_counts,
        'class_names': class_names,
        'num_classes': mv.NUM_CLASSES,
        'data': {
            'data_dir': str(data_dir),
            'train_windows': int(len(y_train)),
            'val_windows': int(len(y_val)),
            'input_shape': list(x_train.shape),
            'dtype': str(x_train.dtype),
            'train_class_counts': train_counts.astype(int).tolist(),
            'val_class_counts': val_counts.astype(int).tolist(),
            'train_data_sha256': _sha256_file(data_dir / 'train_data.npy'),
            'train_label_sha256': _sha256_file(data_dir / 'train_label.pkl'),
            'val_data_sha256': _sha256_file(data_dir / 'val_data.npy'),
            'val_label_sha256': _sha256_file(data_dir / 'val_label.pkl'),
            'metadata_schema_version': meta.get('schema_version'),
            'note': 'input arrays are already standardised and used as stored; no re-standardisation',
            'test_split_read_by_training': False,
        },
        'class_weighting': str(args.class_weighting),
        'class_weights': None if class_weights is None else [float(w) for w in class_weights],
        'criterion': criterion_desc,
        'optimizer': opt_desc,
        'selection': {'primary': 'val_macro_f1 (max)', 'tie_breaker': 'val_loss (min)', 'test_used': False},
        'seed': int(args.seed),
        'deterministic': bool(args.deterministic),
        'device': str(device),
        'versions': {
            'python': sys.version.split()[0],
            'torch': torch.__version__,
            'numpy': np.__version__,
            'sklearn': sklearn.__version__,
        },
        'files': {
            'run_config': 'run_config.json',
            'history': 'history.csv',
            'metrics': 'metrics.json',
            'best_checkpoint': 'best_model.pth',
            'last_checkpoint': 'last_model.pth',
        },
    }
    (out_dir / 'run_config.json').write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    print(f'[train] variant={args.variant} seed={args.seed} device={device} '
          f'train={len(y_train)} val={len(y_val)} params={param_counts["total"]} '
          f'optimizer={opt_desc["name"]} class_weighting={args.class_weighting}')
    print(f'[train] out_dir={out_dir}')

    history = []
    best = None  # {'epoch', 'val', 'train'}
    best_path = out_dir / 'best_model.pth'
    last_path = out_dir / 'last_model.pth'
    history_path = out_dir / 'history.csv'

    with open(history_path, 'w', newline='', encoding='utf-8') as hf:
        writer = csv.DictWriter(hf, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        hf.flush()
        for epoch in range(1, int(args.epochs) + 1):
            t0 = time.perf_counter()
            train_metrics = _run_train_epoch(
                model, train_loader, criterion, optimizer, device, class_names, args.grad_clip
            )
            t1 = time.perf_counter()
            val_metrics = _run_eval_epoch(model, val_loader, criterion, device, class_names)
            t2 = time.perf_counter()
            tr_time = t1 - t0
            va_time = t2 - t1
            ep_time = t2 - t0

            prev_best = None if best is None else {
                'val_macro_f1': best['val']['macro_f1'],
                'val_loss': best['val']['loss'],
            }
            is_best = _is_better_val(val_metrics['macro_f1'], val_metrics['loss'], prev_best)
            if is_best:
                best = {'epoch': epoch, 'val': val_metrics, 'train': train_metrics}
                payload = _checkpoint_payload(
                    model.state_dict(), args.variant, args_dict, epoch,
                    {'train': train_metrics, 'val': val_metrics},
                    class_names, class_weights, model_cfg,
                )
                torch.save(payload, best_path)

            last_payload = _checkpoint_payload(
                model.state_dict(), args.variant, args_dict, epoch,
                {'train': train_metrics, 'val': val_metrics},
                class_names, class_weights, model_cfg,
            )
            torch.save(last_payload, last_path)

            row = {
                'epoch': epoch,
                'train_loss': train_metrics['loss'],
                'train_loss_unweighted': train_metrics['loss_unweighted'],
                'train_acc': train_metrics['accuracy'],
                'train_macro_f1': train_metrics['macro_f1'],
                'val_loss': val_metrics['loss'],
                'val_loss_unweighted': val_metrics['loss_unweighted'],
                'val_acc': val_metrics['accuracy'],
                'val_macro_f1': val_metrics['macro_f1'],
                'train_time_s': tr_time,
                'val_time_s': va_time,
                'epoch_time_s': ep_time,
                'lr': float(args.lr),
            }
            history.append(row)
            writer.writerow(row)
            hf.flush()
            print(
                f"epoch {epoch:03d}/{args.epochs} | train loss={train_metrics['loss']:.4f} "
                f"acc={train_metrics['accuracy']:.4f} macro_f1={train_metrics['macro_f1']:.4f} | "
                f"val loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.4f} "
                f"macro_f1={val_metrics['macro_f1']:.4f} | {ep_time:.2f}s"
                + ('  *best*' if is_best else '')
            )

    assert best is not None
    best_epoch = int(best['epoch'])
    best_val = best['val']
    last_val = history[-1]

    # Independent reload of the best checkpoint on val: verifies save/load and
    # that the recorded metrics are reproducible in eval mode.
    reloaded = evaluate_checkpoint(
        best_path, data_dir=str(data_dir), split='val', device=str(device),
        batch_size=args.batch_size,
    )
    diffs = {
        'accuracy': abs(reloaded['accuracy'] - best_val['accuracy']),
        'macro_f1': abs(reloaded['macro_f1'] - best_val['macro_f1']),
        'loss': abs(reloaded['loss'] - best_val['loss']),
    }
    max_abs_diff = float(max(diffs.values()))
    reload_ok = max_abs_diff <= 1e-6

    total_time = time.perf_counter() - started
    metrics_doc = {
        'format': 'stgcn-b0c1c2-metrics-v1',
        'variant': str(args.variant),
        'seed': int(args.seed),
        'class_names': class_names,
        'selection_rule': 'highest val Macro-F1; exact tie (|diff| <= 1e-12) -> lowest val loss; test never used',
        'best_epoch': best_epoch,
        'best_val': best_val,
        'best_train': best['train'],
        'last_epoch': int(history[-1]['epoch']),
        'last_val': {
            'loss': last_val['val_loss'], 'loss_unweighted': last_val['val_loss_unweighted'],
            'accuracy': last_val['val_acc'], 'macro_f1': last_val['val_macro_f1'],
        },
        'reload_check': {
            'checkpoint': str(best_path),
            'split': 'val',
            'max_abs_diff': max_abs_diff,
            'metrics_match': bool(reload_ok),
            'diffs': diffs,
        },
        'class_weighting': str(args.class_weighting),
        'class_weights': None if class_weights is None else [float(w) for w in class_weights],
        'test_split_used_in_training_or_selection': False,
        'history': history,
        'total_time_s': float(total_time),
        'files': {
            'best_checkpoint': 'best_model.pth',
            'last_checkpoint': 'last_model.pth',
            'history': 'history.csv',
            'run_config': 'run_config.json',
        },
    }
    (out_dir / 'metrics.json').write_text(
        json.dumps(metrics_doc, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    run_config['finished_at_utc'] = utc_now()
    run_config['total_time_s'] = float(total_time)
    run_config['best_epoch'] = best_epoch
    run_config['best_val_macro_f1'] = float(best_val['macro_f1'])
    run_config['best_val_accuracy'] = float(best_val['accuracy'])
    run_config['reload_check_metrics_match'] = bool(reload_ok)
    (out_dir / 'run_config.json').write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    print(f'[train] done in {total_time:.1f}s | best epoch={best_epoch} '
          f'val macro_f1={best_val["macro_f1"]:.4f} val acc={best_val["accuracy"]:.4f} '
          f'val loss={best_val["loss"]:.4f} | reload_match={reload_ok} (max_abs_diff={max_abs_diff:.2e})')
    print(f'[train] wrote {out_dir}')
    return {'best_epoch': best_epoch, 'best_val': best_val, 'reload_check': metrics_doc['reload_check'], 'out_dir': str(out_dir)}


# --------------------------------------------------------------------------- #
# evaluation of a saved checkpoint (val / test)
# --------------------------------------------------------------------------- #
def evaluate_checkpoint(checkpoint_path, data_dir=None, split: str = 'val', device: str = 'auto',
                        batch_size: int = 64, out_path=None) -> dict:
    """Load a checkpoint and evaluate it on `val` or `test` (standalone entry).

    The model is rebuilt from the checkpoint's variant / model_config and the
    state_dict is loaded with strict=True.  Class names come from the
    checkpoint (must match dataset_meta.json).  `test` is only evaluated when
    explicitly requested here.
    """
    if split not in ('val', 'test'):
        raise ValueError("evaluate_checkpoint supports split='val' or 'test'")
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f'checkpoint not found: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if not isinstance(ckpt, dict) or 'state_dict' not in ckpt:
        raise ValueError(f'{ckpt_path}: not a train_eval checkpoint (missing state_dict)')
    variant = ckpt.get('variant') or ckpt.get('args', {}).get('variant')
    cfg = ckpt.get('model_config', {}) or {}
    if data_dir is None:
        data_dir = ckpt.get('args', {}).get('data_dir')
    if not data_dir:
        raise ValueError('no data_dir given and checkpoint has no args.data_dir')
    data_dir = Path(data_dir)

    meta = load_metadata(data_dir)
    class_names = list(ckpt.get('class_names') or meta['class_names'])
    if list(meta['class_names']) != class_names:
        raise ValueError('class_names in checkpoint and dataset_meta.json disagree')
    if len(class_names) != mv.NUM_CLASSES:
        raise ValueError(f'expected {mv.NUM_CLASSES} class names, got {len(class_names)}')

    model = mv.build_model(
        variant,
        in_channels=int(cfg.get('in_channels', mv.IN_CHANNELS)),
        num_class=int(cfg.get('num_class', mv.NUM_CLASSES)),
        graph_args=cfg.get('graph_args') or dict(mv.GRAPH_ARGS),
        edge_importance_weighting=bool(cfg.get('edge_importance_weighting', True)),
        norm_axis=(cfg.get('norm_axis') or mv.DEFAULT_NORM_AXIS),
        eps=float(cfg.get('eps') if cfg.get('eps') is not None else mv.DEFAULT_EPS),
        reliability_mode=(cfg.get('reliability_mode') or (ckpt.get('args') or {}).get('reliability_mode') or 'raw'),
        dropout=float(cfg.get('dropout') if cfg.get('dropout') is not None else (ckpt.get('args') or {}).get('dropout', 0.0) or 0.0),
    )
    model.load_state_dict(ckpt['state_dict'], strict=True)
    dev = resolve_device(device)
    model.to(dev).eval()

    clw = ckpt.get('class_weights')
    weight_t = None if clw is None else torch.tensor(clw, dtype=torch.float32, device=dev)
    # Tuning checkpoints may carry label smoothing (old / formal checkpoints have none -> 0.0
    # and the loss is exactly the historical unweighted / weighted CE).
    label_smoothing = float(ckpt.get('label_smoothing', (ckpt.get('args') or {}).get('label_smoothing', 0.0)) or 0.0)
    criterion = nn.CrossEntropyLoss(weight=weight_t, label_smoothing=label_smoothing)

    x, y, _ = load_split(data_dir, split)
    loader = _make_loader(x, y, int(batch_size), shuffle=False)
    m = _run_eval_epoch(model, loader, criterion, dev, class_names)

    result = {
        'format': 'stgcn-b0c1c2-eval-v1',
        'checkpoint': str(ckpt_path),
        'variant': str(variant),
        'epoch': int(ckpt.get('epoch', -1)),
        'split': split,
        'data_dir': str(data_dir),
        'n_samples': int(len(y)),
        'loss': m['loss'],
        'loss_unweighted': m['loss_unweighted'],
        'accuracy': m['accuracy'],
        'macro_f1': m['macro_f1'],
        'macro_precision': m['macro_precision'],
        'macro_recall': m['macro_recall'],
        'per_class': m['per_class'],
        'confusion_matrix': m['confusion_matrix'],
        'confusion_matrix_labels': m['confusion_matrix_labels'],
        'confusion_matrix_axis': m['confusion_matrix_axis'],
        'class_names': class_names,
        'class_weights': clw,
        'evaluated_at_utc': utc_now(),
        'device': str(dev),
        'used_test_split': bool(split == 'test'),
        'note': 'standalone checkpoint evaluation; test split is only read on explicit split=test',
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def run_eval(args) -> dict:
    """CLI wrapper around evaluate_checkpoint (writes eval_<split>_metrics.json)."""
    if not args.checkpoint:
        raise SystemExit('--mode eval requires --checkpoint PATH')
    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'eval_{args.eval_split}_metrics.json'
    res = evaluate_checkpoint(
        ckpt_path, data_dir=args.data_dir, split=args.eval_split,
        device=args.device, batch_size=args.batch_size, out_path=out_path,
    )
    print(f'[eval] split={res["split"]} variant={res["variant"]} epoch={res["epoch"]} '
          f'n={res["n_samples"]} loss={res["loss"]:.4f} acc={res["accuracy"]:.4f} '
          f'macro_f1={res["macro_f1"]:.4f}')
    print(f'[eval] wrote {out_path}')
    return res


# --------------------------------------------------------------------------- #
# synthetic-only smoke test
# --------------------------------------------------------------------------- #
SYNTH_CLASS_NAMES = [
    'walking', 'sitting', 'standing', 'operation',
    'stoop', 'lean_against', 'tumble', 'climb_over',
]
# imbalanced on purpose so class-weighting=balanced produces non-uniform weights
SYNTH_TRAIN_COUNTS = [8, 6, 5, 5, 3, 2, 2, 1]
SYNTH_VAL_COUNTS = [2, 2, 2, 2, 1, 1, 1, 1]
SYNTH_TEST_COUNTS = [1] * 8
# layer input T for the 10 st_gcn layers: L0-L4 T=8, L5-L7 T=4, L8-L9 T=2
EXPECTED_T_SEQUENCE = [8, 8, 8, 8, 8, 4, 4, 4, 2, 2]


class _SmokeRecorder:
    def __init__(self):
        self.checks = []

    def check(self, name, cond, detail=None) -> bool:
        ok = bool(cond)
        self.checks.append({'name': name, 'passed': ok, 'detail': detail})
        flag = 'PASS' if ok else 'FAIL'
        suffix = '' if detail is None else f' | {detail}'
        print(f'[smoke][{flag}] {name}{suffix}')
        return ok

    @property
    def failures(self):
        return [c['name'] for c in self.checks if not c['passed']]


def _state_dict_max_diff(m1, m2) -> float:
    s1, s2 = m1.state_dict(), m2.state_dict()
    if list(s1.keys()) != list(s2.keys()):
        return float('inf')
    mx = 0.0
    for k in s1:
        if s1[k].numel() == 0:
            continue
        mx = max(mx, float((s1[k].float() - s2[k].float()).abs().max().item()))
    return mx


def make_synthetic_dataset(root: Path, seed: int = 2026) -> Path:
    """Write a tiny synthetic dataset with the same file/shape contract as v2.

    No real data is read.  One window per split has valid_mask == 0 everywhere,
    so the zero-reliability / zero-weight fallback paths are exercised too.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    counts = {'train': SYNTH_TRAIN_COUNTS, 'val': SYNTH_VAL_COUNTS, 'test': SYNTH_TEST_COUNTS}
    for split, cnt in counts.items():
        labels = np.repeat(np.arange(mv.NUM_CLASSES, dtype=np.int64), cnt)
        rng.shuffle(labels)
        n = int(len(labels))
        xy = rng.normal(0.0, 0.35, size=(n, 2, 8, 14, 1)).astype(np.float32)
        conf = rng.uniform(0.05, 1.0, size=(n, 1, 8, 14, 1)).astype(np.float32)
        mask = (rng.random((n, 1, 8, 14, 1)) < 0.85).astype(np.float32)
        mask[0] = 0.0  # fully invalid window -> zero reliability / zero pooling weight
        x = np.zeros((n, 4, 8, 14, 1), dtype=np.float32)
        x[:, 0:2] = xy * mask
        x[:, 2:3] = conf * mask  # confidence channel zeroed where invalid (v2 contract)
        x[:, 3:4] = mask
        np.save(root / f'{split}_data.npy', x)
        names = [f'synth_{split}_{i:04d}' for i in range(n)]
        with open(root / f'{split}_label.pkl', 'wb') as f:
            pickle.dump((names, labels.tolist()), f)
    meta = {
        'schema_version': 'stgcn-dslmf-v2-synthetic-smoke',
        'class_names': list(SYNTH_CLASS_NAMES),
        'num_classes': mv.NUM_CLASSES,
        'num_keypoints': mv.NUM_NODES,
        'T': mv.T_FRAMES,
        'M': mv.M_INSTANCES,
        'channels': ['x_std', 'y_std', 'confidence', 'valid_mask'],
        'input_shape_NCTVM': [None, 4, 8, 14, 1],
        'note': 'synthetic smoke data only; no real recordings were read',
    }
    (root / 'dataset_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return root


def _smoke_core(rec: _SmokeRecorder, smoke_root: Path, device: torch.device, seed: int) -> dict:
    """Forward/backward, shape/gradient/param-count, dynamic-A and save/load checks."""
    result = {}
    batch = 4
    g = torch.Generator().manual_seed(int(seed) + 101)
    x = torch.randn(batch, 4, 8, 14, 1, generator=g)
    conf = torch.rand(batch, 1, 8, 14, 1, generator=g)
    mask = (torch.rand(batch, 1, 8, 14, 1, generator=g) < 0.8).float()
    r = conf * mask
    x[:, 0:2] = x[:, 0:2] * mask
    x[:, 2:3] = r
    x[:, 3:4] = mask
    y = torch.tensor([0, 2, 5, 7], dtype=torch.long)
    x_d = x.to(device)
    y_d = y.to(device)

    # ---- 1) instantiate all three variants from the same seed; params / state dict
    models = {}
    pc = {}
    for v in mv.VARIANTS:
        torch.manual_seed(int(seed) + 7)
        m = mv.build_model(v)
        models[v] = m
        pc[v] = mv.count_parameters(m)
    result['param_counts'] = pc
    rec.check('B0 is the official unmodified net.st_gcn.Model', type(models['B0']) is mv.Model, type(models['B0']).__name__)
    rec.check('C1 is ConfidenceAwareSTGCN subclass (same architecture/init)', isinstance(models['C1'], mv.ConfidenceAwareSTGCN), type(models['C1']).__name__)
    rec.check('exact parameter counts equal for B0/C1/C2', pc['B0'] == pc['C1'] == pc['C2'], f"total={pc['B0']['total']} trainable={pc['B0']['trainable']}")
    keys_b0 = list(models['B0'].state_dict().keys())
    rec.check('state_dict keys identical B0==C1', list(models['C1'].state_dict().keys()) == keys_b0)
    rec.check('state_dict keys identical B0==C2', list(models['C2'].state_dict().keys()) == keys_b0)
    rec.check('same-seed init equal B0==C1', _state_dict_max_diff(models['B0'], models['C1']) == 0.0, _state_dict_max_diff(models['B0'], models['C1']))
    rec.check('same-seed init equal B0==C2', _state_dict_max_diff(models['B0'], models['C2']) == 0.0, _state_dict_max_diff(models['B0'], models['C2']))

    # ---- 2) forward + backward on the synthetic batch for each variant
    fb = {}
    for v in mv.VARIANTS:
        torch.manual_seed(int(seed) + 7)
        m = mv.build_model(v).to(device)
        m.train()
        out = m(x_d)
        loss = F.cross_entropy(out, y_d)
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        n_none = int(sum(1 for gg in grads if gg is None))
        n_nonfinite = int(sum(int((~torch.isfinite(gg)).sum().item()) for gg in grads if gg is not None))
        grad_sq = sum((gg.detach().float() ** 2).sum() for gg in grads if gg is not None)
        grad_norm = float(torch.sqrt(grad_sq).item())
        adj_shapes = getattr(m, 'last_adjacency_shapes', None)
        fb[v] = {
            'output_shape': list(out.shape),
            'loss': float(loss.item()),
            'n_trainable_tensors': int(len(grads)),
            'grads_none': n_none,
            'grads_nonfinite': n_nonfinite,
            'grad_norm': grad_norm,
            'adjacency_shapes': adj_shapes,
            'reliability_t_sequence': getattr(m, 'last_reliability_t', None),
        }
        rec.check(f'{v} forward output shape == (4, 8)', tuple(out.shape) == (batch, mv.NUM_CLASSES), tuple(out.shape))
        rec.check(f'{v} loss finite', bool(np.isfinite(fb[v]['loss'])), round(fb[v]['loss'], 6))
        rec.check(f'{v} all trainable params received a gradient (none missing)', n_none == 0, f'{len(grads)} tensors')
        rec.check(f'{v} all gradients finite (no NaN/Inf)', n_nonfinite == 0, f'grad_norm={grad_norm:.4f}')
        rec.check(f'{v} gradient norm > 0', grad_norm > 0.0, round(grad_norm, 6))
        if v in ('C1', 'C2'):
            exp = [(batch, 1, t, 14, 14) for t in EXPECTED_T_SEQUENCE]
            rec.check(f'{v} dynamic adjacency T sequence 8,8,8,8,8,4,4,4,2,2 across 10 layers', adj_shapes == exp, str(adj_shapes))
            rec.check(f'{v} last layer runs at T=2', adj_shapes is not None and adj_shapes[-1][2] == 2, str(adj_shapes[-1]) if adj_shapes else None)
            rec.check(f'{v} reliability projected T matches layer input T', getattr(m, 'last_reliability_t', None) == EXPECTED_T_SEQUENCE, str(getattr(m, 'last_reliability_t', None)))
    result['forward_backward'] = fb

    # ---- 3) r == 1 must reduce C1 and C2 exactly to B0 (init edge importance = 1)
    x_one = x.clone()
    x_one[:, 2:4] = 1.0
    outs = {}
    for v in mv.VARIANTS:
        torch.manual_seed(int(seed) + 7)
        m = mv.build_model(v).to(device).eval()
        with torch.no_grad():
            outs[v] = m(x_one.to(device))
    d_c1 = float((outs['C1'] - outs['B0']).abs().max().item())
    d_c2 = float((outs['C2'] - outs['B0']).abs().max().item())
    result['r_equals_one'] = {'max_abs_diff_C1_vs_B0': d_c1, 'max_abs_diff_C2_vs_B0': d_c2}
    rec.check('r=1: C1 output equals B0 (max diff <= 1e-5)', d_c1 <= 1e-5, f'max_abs_diff={d_c1:.3e}')
    rec.check('r=1: C2 output equals B0 (max diff <= 1e-5)', d_c2 <= 1e-5, f'max_abs_diff={d_c2:.3e}')
    # sanity: with varying confidence the variants must actually differ from B0
    with torch.no_grad():
        torch.manual_seed(int(seed) + 7)
        b0 = mv.build_model('B0').to(device).eval()
        torch.manual_seed(int(seed) + 7)
        c1m = mv.build_model('C1').to(device).eval()
        torch.manual_seed(int(seed) + 7)
        c2m = mv.build_model('C2').to(device).eval()
        o0 = b0(x_d); o1 = c1m(x_d); o2 = c2m(x_d)
    d1 = float((o1 - o0).abs().max().item())
    d2 = float((o2 - o0).abs().max().item())
    result['varying_reliability_differs_from_B0'] = {'C1_vs_B0': d1, 'C2_vs_B0': d2}
    rec.check('varying reliability: C1 differs from B0 (gating active)', d1 > 1e-6, f'max_abs_diff={d1:.3e}')
    rec.check('varying reliability: C2 differs from B0 (gating active)', d2 > 1e-6, f'max_abs_diff={d2:.3e}')

    # ---- 4) dynamic adjacency maths: normalisation, zero columns, no NaN
    with torch.no_grad():
        a1 = c1m.A.to(device)
        k = a1.shape[0]
        g2 = torch.Generator().manual_seed(int(seed) + 202)
        rr = torch.rand(3, 8, 14, generator=g2)
        rr[0] = 0.0          # all-zero reliability
        rr[1, :, 0] = 0.0    # node 0 unreliable only
        rr[2] = 1.0          # all reliable
        ad = mv.build_dynamic_adjacency(a1, rr.to(device))
        col_abs = ad.abs().sum(dim=3)  # (N,K,T,V) sum over source/neighbour axis v
        nz = col_abs > 1e-6
        normalised_ok = bool(((col_abs[nz] - 1.0).abs() <= 1e-5).all().item())
        zero_all = bool(ad[0].abs().sum().item() == 0.0)
        zero_col = bool(ad[1, :, :, :, 0].abs().sum().item() == 0.0)
        other_cols_ok = bool(((col_abs[1][:, :, 1:] - 1.0).abs() <= 1e-5).all().item())
        ones_ok = bool(torch.allclose(ad[2], a1.unsqueeze(1).expand_as(ad[2]), atol=1e-7, rtol=0))
        da = {
            'shape': list(ad.shape),
            'K': int(k),
            'finite': bool(torch.isfinite(ad).all().item()),
            'normalised_nonzero_columns_sum_to_1': normalised_ok,
            'all_zero_reliability_gives_all_zero_adjacency': zero_all,
            'unreliable_target_node_gives_zero_column': zero_col,
            'other_columns_still_normalised': other_cols_ok,
            'all_ones_reliability_equals_A_base': ones_ok,
            'min_value': float(ad.min().item()),
            'max_value': float(ad.max().item()),
        }
        result['dynamic_adjacency'] = da
        rec.check('A_dyn finite (no NaN/Inf)', da['finite'])
        rec.check('A_dyn shape (N,K,T,V,V)', tuple(ad.shape) == (3, k, 8, 14, 14), tuple(ad.shape))
        rec.check('non-zero neighbour columns sum to 1 (abs, column-stochastic)', normalised_ok)
        rec.check('all-zero reliability -> all-zero adjacency (no NaN)', zero_all)
        rec.check('unreliable target node w -> its column is exactly zero', zero_col and other_cols_ok)
        rec.check('all-one reliability -> A_dyn == A_base exactly', ones_ok)

        # C2 pooling: uniform weights == mean; zero weights -> safe mean fallback
        xt = torch.randn(2, 3, 2, 14)
        pt = mv.reliable_global_pool(xt, torch.zeros(2, 2, 14))
        mean_t = xt.mean(dim=(2, 3))
        pu = mv.reliable_global_pool(xt, torch.ones(2, 2, 14))
        result['pool_fallback'] = {
            'zero_weight_equals_mean_max_diff': float((pt - mean_t).abs().max().item()),
            'uniform_weight_equals_mean_max_diff': float((pu - mean_t).abs().max().item()),
        }
        rec.check('C2 pool: zero weights safely fall back to uniform mean', bool(torch.allclose(pt, mean_t, atol=1e-6)))
        rec.check('C2 pool: uniform weights equal the plain mean', bool(torch.allclose(pu, mean_t, atol=1e-6)))

    # ---- 5) zero reliability end-to-end (all valid_mask=0): finite output/grads
    xz = x.clone()
    xz[:, 2:4] = 0.0
    zres = {}
    for v in ('C1', 'C2'):
        torch.manual_seed(int(seed) + 7)
        m = mv.build_model(v).to(device)
        m.train()
        out = m(xz.to(device))
        loss = F.cross_entropy(out, y_d)
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        n_none = int(sum(1 for gg in grads if gg is None))
        n_nonfinite = int(sum(int((~torch.isfinite(gg)).sum().item()) for gg in grads if gg is not None))
        zres[v] = {
            'loss': float(loss.item()),
            'output_finite': bool(torch.isfinite(out).all().item()),
            'grads_none': n_none,
            'grads_nonfinite': n_nonfinite,
        }
        rec.check(f'{v} all-zero reliability: output/loss finite', bool(np.isfinite(zres[v]['loss'])) and zres[v]['output_finite'], round(zres[v]['loss'], 6))
        rec.check(f'{v} all-zero reliability: gradients finite', n_nonfinite == 0 and n_none == 0, f'none={n_none} nonfinite={n_nonfinite}')
    result['zero_reliability'] = zres

    # ---- 6) save / load consistency (state_dict serialised and reloaded into a
    #         fresh model with a different initial seed -> identical eval output)
    ck_dir = Path(smoke_root) / 'core'
    ck_dir.mkdir(parents=True, exist_ok=True)
    sl = {}
    for v in mv.VARIANTS:
        torch.manual_seed(int(seed) + 7)
        m = mv.build_model(v).to(device).eval()
        with torch.no_grad():
            o1 = m(x_d)
        ckpt = {
            'state_dict': m.state_dict(),
            'variant': v,
            'epoch': 1,
            'args': {'smoke': True, 'variant': v},
            'metrics': {'smoke': True, 'note': 'core checkpoint roundtrip'},
            'class_names': list(SYNTH_CLASS_NAMES),
            'model_config': mv.model_config(v),
        }
        p = ck_dir / f'ckpt_{v}.pth'
        torch.save(ckpt, p)
        torch.manual_seed(int(seed) + 999)
        m2 = mv.build_model(v).to(device).eval()
        loaded = torch.load(p, map_location='cpu', weights_only=False)
        m2.load_state_dict(loaded['state_dict'], strict=True)
        with torch.no_grad():
            o2 = m2(x_d)
        md = float((o1 - o2).abs().max().item())
        sl[v] = {'max_abs_diff': md, 'checkpoint_bytes': int(p.stat().st_size)}
        rec.check(f'{v} save/reload state_dict -> identical eval output', md <= 1e-6, f'max_abs_diff={md:.3e}')
    result['save_load'] = sl
    return result


def _run_cli(cmd, log_path: Path):
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    dt = time.perf_counter() - t0
    text = f"$ {subprocess.list2cmdline(cmd)}\n\n" + (proc.stdout or '')
    if proc.stderr:
        text += '\n[stderr]\n' + proc.stderr
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(text, encoding='utf-8')
    return {'returncode': int(proc.returncode), 'seconds': float(dt), 'stdout_tail': (proc.stdout or '')[-3000:], 'stderr_tail': (proc.stderr or '')[-3000:], 'log': str(log_path)}


def _smoke_end_to_end(rec: _SmokeRecorder, smoke_root: Path, device: torch.device, seed: int) -> dict:
    """Tiny synthetic dataset -> real train CLI -> checkpoint -> eval CLI. No real data."""
    result = {'runs': {}}
    synth_dir = make_synthetic_dataset(smoke_root / 'synth_data', seed=int(seed) + 500)
    # Second copy WITHOUT test files: training runs point here, so a training run
    # that accidentally opened the test split would fail with FileNotFoundError.
    tv_dir = smoke_root / 'synth_data_trainval_only'
    if tv_dir.exists():
        for p in tv_dir.glob('*'):
            p.unlink()
    tv_dir.mkdir(parents=True, exist_ok=True)
    for name in ('train_data.npy', 'train_label.pkl', 'val_data.npy', 'val_label.pkl', 'dataset_meta.json'):
        (tv_dir / name).write_bytes((synth_dir / name).read_bytes())
    rec.check('training data dir has NO test files (proves train never reads test)', not any(tv_dir.glob('test_*')), str(tv_dir))
    result['synth_data_dir'] = str(synth_dir)
    result['training_data_dir'] = str(tv_dir)

    script = str(Path(__file__).resolve())
    logs = smoke_root / 'logs'
    base_train = [
        sys.executable, script, '--mode', 'train',
        '--data-dir', str(tv_dir),
        '--seed', str(seed), '--epochs', '2', '--batch-size', '8',
        '--lr', '1e-3', '--weight-decay', '1e-4',
        '--class-weighting', 'none', '--optimizer', 'adamw',
        '--device', str(device),
    ]
    best_paths = {}
    for v in mv.VARIANTS:
        run_dir = smoke_root / 'train' / v
        cmd = base_train + ['--variant', v, '--out-dir', str(run_dir)]
        r = _run_cli(cmd, logs / f'train_{v}.log')
        r['cmd'] = cmd
        r['out_dir'] = str(run_dir)
        r['files_exist'] = {n: (run_dir / n).is_file() for n in
                            ('run_config.json', 'history.csv', 'metrics.json', 'best_model.pth', 'last_model.pth')}
        result['runs'][v] = r
        rec.check(f'{v} synthetic train CLI exit code 0', r['returncode'] == 0, f"rc={r['returncode']} {r['log']}")
        rec.check(f'{v} wrote all 5 required artefacts', all(r['files_exist'].values()), str(r['files_exist']))
        if r['returncode'] != 0:
            continue
        with open(run_dir / 'history.csv', encoding='utf-8') as fh:
            hist = list(csv.DictReader(fh))
        cfg = json.loads((run_dir / 'run_config.json').read_text(encoding='utf-8'))
        met = json.loads((run_dir / 'metrics.json').read_text(encoding='utf-8'))
        r['history_rows'] = len(hist)
        r['history_columns'] = list(hist[0].keys()) if hist else []
        r['best_epoch'] = met.get('best_epoch')
        r['best_val_macro_f1'] = met['best_val']['macro_f1']
        r['best_val_accuracy'] = met['best_val']['accuracy']
        r['reload_check'] = met.get('reload_check')
        rec.check(f'{v} history.csv has 2 epochs x {len(HISTORY_COLUMNS)} columns', len(hist) == 2 and list(hist[0].keys()) == HISTORY_COLUMNS)
        # re-derive the selection independently from history.csv
        best_row, best_f1, best_loss = None, None, None
        for row in hist:
            f1 = float(row['val_macro_f1'])
            loss = float(row['val_loss'])
            better = (best_row is None) or _is_better_val(f1, loss, {'val_macro_f1': best_f1, 'val_loss': best_loss})
            if better:
                best_row, best_f1, best_loss = row, f1, loss
        expected_epoch = int(best_row['epoch']) if best_row else -1
        rec.check(f'{v} best epoch selected by (val Macro-F1 max, val loss tie-break) from val only', int(met['best_epoch']) == expected_epoch, f"best_epoch={met['best_epoch']} expected={expected_epoch}")
        rec.check(f'{v} val reload check matches recorded metrics', bool(met['reload_check']['metrics_match']), met['reload_check']['max_abs_diff'])
        rec.check(f'{v} run_config records test never used in training', bool(cfg['data']['test_split_read_by_training'] is False and cfg['selection']['test_used'] is False))
        rec.check(f'{v} recorded class names from dataset_meta.json', cfg['class_names'] == SYNTH_CLASS_NAMES, cfg['class_names'])
        ck = torch.load(run_dir / 'best_model.pth', map_location='cpu', weights_only=False)
        ck_ok = all(k in ck for k in ('state_dict', 'args', 'epoch', 'metrics', 'variant', 'class_names', 'model_config'))
        rec.check(f'{v} best_model.pth contains state_dict/args/epoch/metrics', ck_ok, f"epoch={ck.get('epoch')}")
        rec.check(f'{v} best_model.pth epoch matches metrics.json', int(ck['epoch']) == int(met['best_epoch']))
        last_ck = torch.load(run_dir / 'last_model.pth', map_location='cpu', weights_only=False)
        rec.check(f'{v} last_model.pth epoch == last history epoch (2)', int(last_ck['epoch']) == 2, int(last_ck['epoch']))
        best_paths[v] = run_dir / 'best_model.pth'

        # in-process independent reload of best checkpoint on validation
        ev = evaluate_checkpoint(run_dir / 'best_model.pth', data_dir=str(tv_dir), split='val', device=str(device), batch_size=8)
        diffs = {'accuracy': abs(ev['accuracy'] - met['best_val']['accuracy']), 'macro_f1': abs(ev['macro_f1'] - met['best_val']['macro_f1']), 'loss': abs(ev['loss'] - met['best_val']['loss'])}
        rec.check(f'{v} evaluate_checkpoint(best, val) reproduces metrics.json best_val', max(diffs.values()) <= 1e-6, {k: round(x, 9) for k, x in diffs.items()})
        r['eval_inprocess_diff'] = diffs

        # separate eval CLI on val (data dir omitted -> falls back to ckpt args.data_dir)
        eval_out = smoke_root / 'eval' / f'{v}_val'
        cmd_eval = [sys.executable, script, '--mode', 'eval', '--checkpoint', str(run_dir / 'best_model.pth'), '--eval-split', 'val', '--device', str(device), '--out-dir', str(eval_out)]
        er = _run_cli(cmd_eval, logs / f'eval_{v}_val.log')
        er['cmd'] = cmd_eval
        er['file_exists'] = (eval_out / 'eval_val_metrics.json').is_file()
        r['eval_cli_val'] = er
        rec.check(f'{v} standalone eval CLI (val) exit code 0 and wrote JSON', er['returncode'] == 0 and er['file_exists'], f"rc={er['returncode']}")
        if er['file_exists']:
            ejson = json.loads((eval_out / 'eval_val_metrics.json').read_text(encoding='utf-8'))
            rec.check(f'{v} eval CLI val metrics equal metrics.json best_val', abs(ejson['macro_f1'] - met['best_val']['macro_f1']) <= 1e-6 and abs(ejson['accuracy'] - met['best_val']['accuracy']) <= 1e-6, f"macro_f1={ejson['macro_f1']:.6f}")

    # ---- synthetic-only test path of the standalone eval CLI (proves the CLI
    #      supports split=test; this is synthetic data and NOT the real test set)
    if 'C1' in best_paths:
        eval_out = smoke_root / 'eval' / 'C1_test'
        cmd_t = [sys.executable, script, '--mode', 'eval', '--checkpoint', str(best_paths['C1']), '--eval-split', 'test', '--data-dir', str(synth_dir), '--device', str(device), '--out-dir', str(eval_out)]
        tr = _run_cli(cmd_t, logs / 'eval_C1_test.log')
        tr['cmd'] = cmd_t
        tr['synthetic_only'] = True
        result['eval_cli_synthetic_test'] = tr
        tj = eval_out / 'eval_test_metrics.json'
        rec.check('standalone eval CLI supports split=test (SYNTHETIC data only)', tr['returncode'] == 0 and tj.is_file(), f"rc={tr['returncode']}")
        if tj.is_file():
            te = json.loads(tj.read_text(encoding='utf-8'))
            rec.check('synthetic test eval reports used_test_split=True, n=8', te.get('used_test_split') is True and te.get('n_samples') == 8, f"n={te.get('n_samples')} macro_f1={te.get('macro_f1'):.4f}")

    # ---- class-weighting=balanced path on synthetic data
    bal_dir = smoke_root / 'train' / 'C1_balanced'
    cmd_b = base_train + ['--variant', 'C1', '--out-dir', str(bal_dir), '--epochs', '1', '--class-weighting', 'balanced']
    br = _run_cli(cmd_b, logs / 'train_C1_balanced.log')
    br['cmd'] = cmd_b
    br['file_exists'] = (bal_dir / 'metrics.json').is_file()
    result['balanced_run'] = br
    rec.check('class-weighting=balanced C1 CLI exit code 0', br['returncode'] == 0, f"rc={br['returncode']}")
    if br['file_exists']:
        bcfg = json.loads((bal_dir / 'run_config.json').read_text(encoding='utf-8'))
        w = bcfg.get('class_weights') or []
        counts = np.asarray(SYNTH_TRAIN_COUNTS, dtype=np.float64)
        n_tr = float(sum(SYNTH_TRAIN_COUNTS))
        exp_w = (n_tr / (8.0 * counts)).tolist()
        rec.check('balanced class weights equal n/(K*count) from train labels only', len(w) == 8 and np.allclose(w, exp_w, atol=1e-9), [round(x, 4) for x in w])
        rec.check('balanced weights are non-uniform (imbalanced synthetic train set)', len(set(round(x, 6) for x in w)) > 1)
    return result


def run_smoke(args) -> dict:
    """Synthetic-only self test; never opens the real dataset. Returns the report."""
    started = time.perf_counter()
    smoke_root = Path(args.out_dir) if args.out_dir else Path(DEFAULT_SMOKE_DIR)
    smoke_root.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    seed = int(args.seed)
    print(f'[smoke] SYNTHETIC-ONLY smoke (real data never read) | device={device} seed={seed} out_dir={smoke_root}')
    rec = _SmokeRecorder()
    report = {
        'format': 'stgcn-b0c1c2-smoke-v1',
        'synthetic_only': True,
        'real_dataset_read': False,
        'created_at_utc': utc_now(),
        'device': str(device),
        'seed': seed,
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'numpy': np.__version__,
        'sklearn': sklearn.__version__,
        'cuda_available': bool(torch.cuda.is_available()),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() and device.type == 'cuda' else None,
        'expected_T_sequence': EXPECTED_T_SEQUENCE,
        'checks': rec.checks,
    }
    print('[smoke] ---- core: forward/backward, shapes, gradients, params, adjacency, save/load ----')
    report['core'] = _smoke_core(rec, smoke_root, device, seed)
    print('[smoke] ---- end-to-end: synthetic dataset -> train CLI -> checkpoints -> eval CLI ----')
    report['end_to_end'] = _smoke_end_to_end(rec, smoke_root, device, seed)
    report['total_time_s'] = float(time.perf_counter() - started)
    report['n_checks'] = len(rec.checks)
    report['n_failed'] = len(rec.failures)
    report['all_passed'] = len(rec.failures) == 0
    report['failures'] = rec.failures
    report_path = smoke_root / 'smoke_report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[smoke] {len(rec.checks) - len(rec.failures)}/{len(rec.checks)} checks passed | all_passed={report["all_passed"]} | {report["total_time_s"]:.1f}s')
    print(f'[smoke] wrote {report_path}')
    if rec.failures:
        print('[smoke] FAILED: ' + ', '.join(rec.failures))
        raise SystemExit(1)
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description='DsLMF ST-GCN B0/C1/C2 training (val-selected) and checkpoint evaluation / synthetic smoke.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument('--mode', choices=['train', 'eval', 'smoke'], default=None,
                    help='train (default), eval a checkpoint, or synthetic smoke')
    ap.add_argument('--smoke', action='store_true', help='shorthand for --mode smoke (synthetic only, never reads real data)')
    ap.add_argument('--data-dir', default=None,
                    help=f'data dir (train default: {DEFAULT_DATA_DIR}); eval falls back to checkpoint args.data_dir')
    ap.add_argument('--variant', choices=list(mv.VARIANTS), default='B0', help='B0 official / C1 dynamic edges / C2 dynamic edges + reliable pooling')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--class-weighting', choices=['none', 'balanced'], default='none',
                    help='balanced = CE weights n/(K*count) computed from TRAIN labels only')
    ap.add_argument('--out-dir', default=None,
                    help='train default: stgcn_work/agent_training/runs/<variant>_seed<seed>; eval default: checkpoint dir; smoke default: stgcn_work/agent_training/smoke')
    ap.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0 ...')
    ap.add_argument('--optimizer', choices=['adamw', 'sgd'], default='adamw',
                    help='adamw: decoupled weight decay (default); sgd: momentum SGD with L2 weight decay')
    ap.add_argument('--momentum', type=float, default=0.9, help='SGD only')
    ap.add_argument('--nesterov', action='store_true', help='SGD only')
    ap.add_argument('--grad-clip', type=float, default=0.0, help='max global grad norm; 0 disables')
    ap.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=True,
                    help='fixed seed + deterministic algorithms (cudnn deterministic, benchmark off)')
    ap.add_argument('--c1-norm-axis', choices=['neighbor', 'outgoing'], default='neighbor',
                    help="C1/C2 normalisation axis: 'neighbor' = sum over source axis v for each target w (column-stochastic, default); 'outgoing' = sum over w per source v (ablation)")
    ap.add_argument('--c1-eps', type=float, default=mv.DEFAULT_EPS, help='tolerance eps for C1/C2 normalisation / C2 pooling fallback')
    ap.add_argument('--checkpoint', default=None, help='eval mode: path to best_model.pth / last_model.pth')
    ap.add_argument('--eval-split', choices=['val', 'test'], default='val', help='eval mode split (test only when explicitly requested)')
    return ap


def main(argv=None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    mode = args.mode
    if args.smoke:
        if mode not in (None, 'smoke'):
            ap.error('--smoke cannot be combined with --mode ' + str(mode))
        mode = 'smoke'
    if mode is None:
        mode = 'train'
    args.mode = mode
    if mode == 'train':
        if args.epochs < 1:
            ap.error('--epochs must be >= 1')
        if args.batch_size < 1:
            ap.error('--batch-size must be >= 1')
        if args.checkpoint is not None:
            ap.error('--checkpoint is only used with --mode eval')
        run_train(args)
    elif mode == 'eval':
        run_eval(args)
    else:
        run_smoke(args)


if __name__ == '__main__':
    main()
