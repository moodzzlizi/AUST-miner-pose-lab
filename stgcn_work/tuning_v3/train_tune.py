#!/usr/bin/env python
"""Tuning entrypoint for STGCN anti-overfitting experiments (tuning_v3).

This is a self-contained training loop that mirrors train_eval.run_train's
outputs and selection rule while adding training-only tuning knobs:
  --label-smoothing, --class-weighting none|mild|balanced, --augment,
  --dropout, --reliability-normalized (or variant aliases C1N/C2N),
  --fold-dir / --data-dir.

Only train and val splits of the given directory are read; the test split is
never opened.  With all new knobs at their defaults (label smoothing 0,
class weighting none, no augment, dropout 0, raw reliability) the run is the
same baseline as train_eval.py for B0/C1/C2 and stores the same artifact set:
run_config.json, history.csv, metrics.json, best_model.pth, last_model.pth.

Existing non-empty --out-dir paths are refused unless --overwrite is given,
so formal runs under stgcn_work/runs cannot be clobbered accidentally.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_STGCN_WORK = _HERE.parent
if str(_STGCN_WORK) not in sys.path:
    sys.path.insert(0, str(_STGCN_WORK))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import train_eval as te
import model_variants as mv
import augment_tuning as at
import model_tuning as mt

DEFAULT_RUNS_DIR = _HERE / 'runs'
ENTRYPOINT = 'tuning_v3/train_tune.py'
AUGMENT_SEED_OFFSET = 1000003
AUGMENT_DEFAULTS = {'p_mirror': 0.5, 'sigma': 0.01, 'p_joint_zero': 0.05}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description='STGCN anti-overfitting tuning entrypoint (train+val only; never test).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument('--data-dir', default=None,
                    help='dataset/fold directory with train_data.npy etc.; defaults to the v2 dataset')
    ap.add_argument('--fold-dir', default=None,
                    help='tuning fold directory, e.g. tuning_v3/folds/fold0 (alias/supersedes --data-dir)')
    ap.add_argument('--variant', choices=list(mt.VARIANT_CHOICES), default='B0',
                    help='B0/C1/C2; C1N/C2N alias C1/C2 with normalized reliability')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--label-smoothing', type=float, default=0.0,
                    help='CrossEntropyLoss label_smoothing (0.0 = old baseline)')
    ap.add_argument('--class-weighting', choices=list(mt.CLASS_WEIGHTING_MODES), default='none',
                    help='none=masked-free CE, mild=inverse-sqrt freq normalized mean 1, balanced=n/(K*n_c)')
    ap.add_argument('--augment', action='store_true',
                    help='train-only: p=.5 hflip, bbox-scale sigma=.01 jitter, p=.05 valid-point zeroing')
    ap.add_argument('--dropout', type=float, default=0.0,
                    help='st_gcn dropout; 0.0 preserves the pre-tuning baseline (candidates: 0.3/0.5)')
    ap.add_argument('--reliability-normalized', action='store_true',
                    help='C1/C2: replace r=conf*mask by per-window normalized rtilde (no new parameters)')
    ap.add_argument('--out-dir', default=None,
                    help='output directory; default tuning_v3/runs/<auto tag>')
    ap.add_argument('--overwrite', action='store_true',
                    help='allow writing into an existing non-empty out-dir')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--optimizer', choices=('adamw', 'sgd'), default='adamw')
    ap.add_argument('--momentum', type=float, default=0.9)
    ap.add_argument('--nesterov', action='store_true')
    ap.add_argument('--grad-clip', type=float, default=0.0)
    ap.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--c1-norm-axis', choices=('neighbor', 'outgoing'), default=mv.DEFAULT_NORM_AXIS)
    ap.add_argument('--c1-eps', type=float, default=mv.DEFAULT_EPS)
    return ap


# --------------------------------------------------------------------------- #
# settings / validation
# --------------------------------------------------------------------------- #
def resolve_run_settings(args):
    """Validate CLI knobs and resolve (data_dir, base_variant, reliability_mode)."""
    fold_dir = getattr(args, 'fold_dir', None)
    data_arg = getattr(args, 'data_dir', None)
    if fold_dir is not None:
        fold_path = Path(fold_dir)
        if data_arg is not None:
            data_path = Path(data_arg)
            if data_path.resolve() != fold_path.resolve():
                raise ValueError('--fold-dir and --data-dir were both given but point to different directories: '
                                 f'{fold_dir!r} vs {data_arg!r}')
        data_dir = fold_path
    elif data_arg is not None:
        data_dir = Path(data_arg)
    else:
        data_dir = Path(te.DEFAULT_DATA_DIR)
    data_dir = data_dir.resolve()

    base_variant, reliability_mode = mt.resolve_variant(
        args.variant, bool(getattr(args, 'reliability_normalized', False))
    )

    ls = float(args.label_smoothing)
    if not math.isfinite(ls) or not 0.0 <= ls < 1.0:
        raise ValueError(f'--label-smoothing must be finite and in [0,1), got {args.label_smoothing!r}')
    drop = float(args.dropout)
    if not math.isfinite(drop) or not 0.0 <= drop < 1.0:
        raise ValueError(f'--dropout must be finite and in [0,1), got {args.dropout!r}')
    if int(args.epochs) < 1:
        raise ValueError(f'--epochs must be >= 1, got {args.epochs!r}')
    if int(args.batch_size) < 1:
        raise ValueError(f'--batch-size must be >= 1, got {args.batch_size!r}')
    if float(args.lr) <= 0.0:
        raise ValueError(f'--lr must be > 0, got {args.lr!r}')
    if float(args.weight_decay) < 0.0:
        raise ValueError(f'--weight-decay must be >= 0, got {args.weight_decay!r}')
    if float(args.grad_clip) < 0.0:
        raise ValueError(f'--grad-clip must be >= 0, got {args.grad_clip!r}')
    if args.optimizer == 'sgd' and args.nesterov and float(args.momentum) <= 0.0:
        raise ValueError('nesterov SGD requires momentum > 0')
    return data_dir, base_variant, reliability_mode


def default_run_name(args, base_variant: str, reliability_mode: str) -> str:
    """Deterministic auto tag for --out-dir when not supplied explicitly."""
    parts = [mt.variant_label(base_variant, reliability_mode), f'seed{int(args.seed)}']
    if float(args.label_smoothing) != 0.0:
        parts.append(f'ls{float(args.label_smoothing):g}')
    if args.class_weighting != 'none':
        parts.append(str(args.class_weighting))
    if args.augment:
        parts.append('aug')
    if float(args.dropout) != 0.0:
        parts.append(f'dropout{float(args.dropout):g}')
    if float(args.weight_decay) != 1e-4:
        parts.append(f'wd{float(args.weight_decay):g}')
    if float(args.lr) != 1e-3:
        parts.append(f'lr{float(args.lr):g}')
    if int(args.epochs) != 30:
        parts.append(f'ep{int(args.epochs)}')
    if int(args.batch_size) != 32:
        parts.append(f'bs{int(args.batch_size)}')
    return '_'.join(parts)


def _prepare_out_dir(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise ValueError(f'--out-dir exists and is not a directory: {out_dir}')
        if any(out_dir.iterdir()) and not overwrite:
            raise FileExistsError(
                f'--out-dir is an existing non-empty directory: {out_dir}; '
                'refusing to overwrite without --overwrite'
            )
    out_dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# criterion and augmentation wiring
# --------------------------------------------------------------------------- #
def make_criterion(class_weights, label_smoothing: float = 0.0, device='cpu') -> nn.CrossEntropyLoss:
    """CrossEntropyLoss with optional saved class weights and label smoothing."""
    ls = float(label_smoothing)
    if not math.isfinite(ls) or not 0.0 <= ls < 1.0:
        raise ValueError(f'label_smoothing must be finite and in [0,1), got {label_smoothing!r}')
    weight = None
    if class_weights is not None:
        weight = torch.as_tensor(np.asarray(class_weights, dtype=np.float32), dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=ls)


def _criterion_description(class_weighting: str, class_weights, label_smoothing: float) -> str:
    if class_weights is None:
        desc = 'CrossEntropyLoss(unweighted mean over samples)'
    elif class_weighting == 'balanced':
        desc = ('CrossEntropyLoss(weight=balanced class weights n/(K*n_c), computed from train labels only)')
    else:
        desc = ('CrossEntropyLoss(weight=mild class weights w_c proportional to n_c^-0.5, '
                'mean 1 over present train classes, absent class weight 0, computed from train labels only)')
    if float(label_smoothing) > 0.0:
        desc += f'; label_smoothing={float(label_smoothing):g}'
    return desc


def _class_weighting_definition(mode: str) -> str:
    return {
        'none': 'unweighted CrossEntropyLoss (no class weights)',
        'balanced': 'w_c = n / (K * n_c) for train classes with n_c>0, absent class weight 0; identical to train_eval balanced',
        'mild': 'w_c proportional to n_c^-0.5 over classes present in this fold train labels; normalized so mean over present classes = 1; absent class weight 0',
    }[str(mode)]


def build_augment_config(enabled: bool, stats, seed) -> dict:
    return {
        'enabled': bool(enabled),
        'scope': 'train_batches_only',
        'applied_before_device_transfer': True,
        'p_mirror': float(AUGMENT_DEFAULTS['p_mirror']),
        'jitter_sigma_normalized': float(AUGMENT_DEFAULTS['sigma']),
        'jitter_units': 'bbox-normalized x/y (inverse-standardized with train-fold stats before adding noise, then re-standardized)',
        'p_joint_zero': float(AUGMENT_DEFAULTS['p_joint_zero']),
        'horizontal_flip_keypoint_pairs': [list(pair) for pair in at.HFLIP_PAIRS],
        'seed': None if seed is None else int(seed),
        'rng': 'dedicated CPU torch.Generator manual_seed(seed + 1000003); does not consume model-init or DataLoader shuffle randomness',
        'standardization': None if stats is None else stats.to_dict(),
        'standardization_source': 'dataset_meta.json:coordinate_normalization.standardization_train_only',
        'note': 'validation batches are never augmented; this block is disabled when enabled=false',
    }


def _make_augment_fn(stats, augment_seed: int):
    """Return the deterministic train-batch augmentation closure (CPU tensor in)."""
    gen = torch.Generator()
    gen.manual_seed(int(augment_seed))

    def _augment(xb: torch.Tensor) -> torch.Tensor:
        # Look up at.augment_batch at call time so tests can wrap/count calls.
        return at.augment_batch(
            xb, stats, generator=gen,
            p_mirror=AUGMENT_DEFAULTS['p_mirror'],
            sigma=AUGMENT_DEFAULTS['sigma'],
            p_joint_zero=AUGMENT_DEFAULTS['p_joint_zero'],
        )

    return _augment


# --------------------------------------------------------------------------- #
# train epoch (tuning copy: augmentation on training batches only)
# --------------------------------------------------------------------------- #
def _run_train_epoch_tuned(model, loader, criterion, optimizer, device, class_names,
                           grad_clip: float = 0.0, augment_fn=None):
    model.train()
    loss_sum = 0.0
    loss_unweighted_sum = 0.0
    seen = 0
    y_true, y_pred = [], []
    for xb, yb in loader:
        if augment_fn is not None:
            xb = augment_fn(xb)  # augmentation happens on CPU before the device transfer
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
    m = te.classification_metrics(y_true, y_pred, class_names)
    m['loss'] = float(loss_sum / max(seen, 1))
    m['loss_unweighted'] = float(loss_unweighted_sum / max(seen, 1))
    return m


def _tuning_checkpoint(model, base_variant, args_dict, epoch, train_metrics, val_metrics,
                       class_names, class_weights, model_cfg, args, reliability_mode,
                       augment_config):
    payload = te._checkpoint_payload(
        model.state_dict(), base_variant, args_dict, epoch,
        {'train': train_metrics, 'val': val_metrics},
        class_names, class_weights, model_cfg,
    )
    payload.update({
        'entrypoint': ENTRYPOINT,
        'variant_requested': str(args.variant),
        'reliability_mode': str(reliability_mode),
        'label_smoothing': float(args.label_smoothing),
        'dropout': float(args.dropout),
        'class_weighting': str(args.class_weighting),
        'augment': bool(args.augment),
        'augment_config': augment_config,
    })
    return payload


# --------------------------------------------------------------------------- #
# training run
# --------------------------------------------------------------------------- #
def run_train(args) -> dict:
    started = time.perf_counter()
    data_dir, base_variant, reliability_mode = resolve_run_settings(args)
    args.data_dir = str(data_dir)
    if getattr(args, 'fold_dir', None) is not None:
        args.fold_dir = str(args.fold_dir)
    if not getattr(args, 'out_dir', None):
        args.out_dir = str(DEFAULT_RUNS_DIR / default_run_name(args, base_variant, reliability_mode))
    out_dir = Path(args.out_dir)
    _prepare_out_dir(out_dir, bool(getattr(args, 'overwrite', False)))
    args.out_dir = str(out_dir)

    # deterministic setup before model construction / data order
    te.set_seed(int(args.seed), bool(args.deterministic))
    device = te.resolve_device(args.device)

    meta = te.load_metadata(data_dir)
    class_names = list(meta['class_names'])
    stats = at.stats_from_metadata(meta) if bool(args.augment) else None

    # Training reads ONLY train + val. The test split is never opened here.
    x_train, y_train, _ = te.load_split(data_dir, 'train')
    x_val, y_val, _ = te.load_split(data_dir, 'val')
    train_counts = np.bincount(y_train, minlength=mv.NUM_CLASSES).astype(int)
    val_counts = np.bincount(y_val, minlength=mv.NUM_CLASSES).astype(int)

    class_weights, weight_counts = mt.class_weights_from_labels(
        y_train, mode=str(args.class_weighting), num_classes=mv.NUM_CLASSES
    )
    if not np.array_equal(train_counts, weight_counts):
        raise AssertionError('class-weight counts disagree with train label counts')
    if class_weights is not None and np.any(train_counts == 0):
        print('[warn] some classes have zero train windows; their class weight is 0: '
              + str(np.where(train_counts == 0)[0].tolist()))

    model = mt.build_tuned_model(
        base_variant,
        norm_axis=args.c1_norm_axis,
        eps=args.c1_eps,
        reliability_mode=reliability_mode,
        dropout=float(args.dropout),
    )
    model_cfg = mt.tuning_model_config(
        base_variant,
        norm_axis=args.c1_norm_axis,
        eps=args.c1_eps,
        reliability_mode=reliability_mode,
        dropout=float(args.dropout),
    )
    param_counts = mv.count_parameters(model)
    model.to(device)

    criterion = make_criterion(class_weights, args.label_smoothing, device)
    criterion_desc = _criterion_description(str(args.class_weighting), class_weights, float(args.label_smoothing))

    optimizer, opt_desc = te._make_optimizer(args, model)
    if args.optimizer == 'sgd' and args.nesterov and float(args.momentum) <= 0.0:
        raise ValueError('nesterov SGD requires momentum > 0')

    train_loader = te._make_loader(x_train, y_train, args.batch_size, True, seed=int(args.seed))
    val_loader = te._make_loader(x_val, y_val, args.batch_size, False)

    augment_seed = (int(args.seed) + AUGMENT_SEED_OFFSET) if bool(args.augment) else None
    augment_fn = _make_augment_fn(stats, augment_seed) if bool(args.augment) else None
    augment_config = build_augment_config(bool(args.augment), stats, augment_seed)

    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    variant_label = mt.variant_label(base_variant, reliability_mode)
    data_note = (
        'input arrays are already standardised and used as stored; training-only augmentation '
        'inverse-standardises/re-standardises with this fold train stats; validation uses stored arrays unchanged'
        if bool(args.augment) else
        'input arrays are already standardised and used as stored; no re-standardisation'
    )
    run_config = {
        'format': 'stgcn-b0c1c2-run-config-v1',
        'created_at_utc': te.utc_now(),
        'entrypoint': ENTRYPOINT,
        'args': args_dict,
        'variant': base_variant,
        'variant_label': variant_label,
        'variant_requested': str(args.variant),
        'reliability_mode': reliability_mode,
        'reliability_normalized': bool(reliability_mode == 'normalized'),
        'model_config': model_cfg,
        'param_counts': param_counts,
        'class_names': class_names,
        'num_classes': mv.NUM_CLASSES,
        'data': {
            'data_dir': str(data_dir),
            'fold_dir': args_dict.get('fold_dir'),
            'train_windows': int(len(y_train)),
            'val_windows': int(len(y_val)),
            'input_shape': list(x_train.shape),
            'dtype': str(x_train.dtype),
            'train_class_counts': train_counts.tolist(),
            'val_class_counts': val_counts.tolist(),
            'train_data_sha256': te._sha256_file(data_dir / 'train_data.npy'),
            'train_label_sha256': te._sha256_file(data_dir / 'train_label.pkl'),
            'val_data_sha256': te._sha256_file(data_dir / 'val_data.npy'),
            'val_label_sha256': te._sha256_file(data_dir / 'val_label.pkl'),
            'metadata_schema_version': meta.get('schema_version'),
            'note': data_note,
            'test_split_read_by_training': False,
        },
        'class_weighting': str(args.class_weighting),
        'class_weighting_definition': _class_weighting_definition(str(args.class_weighting)),
        'class_weights': None if class_weights is None else [float(w) for w in class_weights],
        'label_smoothing': float(args.label_smoothing),
        'dropout': float(args.dropout),
        'augment': bool(args.augment),
        'augment_config': augment_config,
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

    print(f'[tune] variant={variant_label} (requested={args.variant}, reliability_mode={reliability_mode}) '
          f'seed={args.seed} device={device} train={len(y_train)} val={len(y_val)} '
          f'params={param_counts["total"]} optimizer={opt_desc["name"]} '
          f'class_weighting={args.class_weighting} label_smoothing={float(args.label_smoothing):g} '
          f'dropout={float(args.dropout):g} augment={bool(args.augment)}')
    print(f'[tune] out_dir={out_dir}')
    if bool(args.augment):
        print(f'[tune] augment train-only: p_mirror={AUGMENT_DEFAULTS["p_mirror"]} '
              f'sigma={AUGMENT_DEFAULTS["sigma"]} p_joint_zero={AUGMENT_DEFAULTS["p_joint_zero"]} '
              f'seed={augment_seed}; val untouched')

    history = []
    best = None  # {'epoch', 'val', 'train'}
    best_path = out_dir / 'best_model.pth'
    last_path = out_dir / 'last_model.pth'
    history_path = out_dir / 'history.csv'

    with open(history_path, 'w', newline='', encoding='utf-8') as hf:
        writer = csv.DictWriter(hf, fieldnames=te.HISTORY_COLUMNS)
        writer.writeheader()
        hf.flush()
        for epoch in range(1, int(args.epochs) + 1):
            t0 = time.perf_counter()
            train_metrics = _run_train_epoch_tuned(
                model, train_loader, criterion, optimizer, device, class_names,
                args.grad_clip, augment_fn=augment_fn,
            )
            t1 = time.perf_counter()
            val_metrics = te._run_eval_epoch(model, val_loader, criterion, device, class_names)
            t2 = time.perf_counter()
            tr_time = t1 - t0
            va_time = t2 - t1
            ep_time = t2 - t0

            prev_best = None if best is None else {
                'val_macro_f1': best['val']['macro_f1'],
                'val_loss': best['val']['loss'],
            }
            is_best = te._is_better_val(val_metrics['macro_f1'], val_metrics['loss'], prev_best)
            if is_best:
                best = {'epoch': epoch, 'val': val_metrics, 'train': train_metrics}
                payload = _tuning_checkpoint(
                    model, base_variant, args_dict, epoch, train_metrics, val_metrics,
                    class_names, class_weights, model_cfg, args, reliability_mode, augment_config,
                )
                torch.save(payload, best_path)

            last_payload = _tuning_checkpoint(
                model, base_variant, args_dict, epoch, train_metrics, val_metrics,
                class_names, class_weights, model_cfg, args, reliability_mode, augment_config,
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

    # Independent reload of the best checkpoint on val (same check as train_eval).
    reloaded = te.evaluate_checkpoint(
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
        'entrypoint': ENTRYPOINT,
        'variant': base_variant,
        'variant_label': variant_label,
        'variant_requested': str(args.variant),
        'reliability_mode': reliability_mode,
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
        'label_smoothing': float(args.label_smoothing),
        'dropout': float(args.dropout),
        'augment': bool(args.augment),
        'augment_config': augment_config,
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

    run_config['finished_at_utc'] = te.utc_now()
    run_config['total_time_s'] = float(total_time)
    run_config['best_epoch'] = best_epoch
    run_config['best_val_macro_f1'] = float(best_val['macro_f1'])
    run_config['best_val_accuracy'] = float(best_val['accuracy'])
    run_config['reload_check_metrics_match'] = bool(reload_ok)
    (out_dir / 'run_config.json').write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    print(f'[tune] done in {total_time:.1f}s | best epoch={best_epoch} '
          f'val macro_f1={best_val["macro_f1"]:.4f} val acc={best_val["accuracy"]:.4f} '
          f'val loss={best_val["loss"]:.4f} | reload_match={reload_ok} (max_abs_diff={max_abs_diff:.2e})')
    print(f'[tune] wrote {out_dir}')
    return {'best_epoch': best_epoch, 'best_val': best_val, 'reload_check': metrics_doc['reload_check'], 'out_dir': str(out_dir)}


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return run_train(args)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        ap.error(str(exc))


if __name__ == '__main__':
    main()
