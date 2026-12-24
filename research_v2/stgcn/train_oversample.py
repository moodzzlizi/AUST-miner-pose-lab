#!/usr/bin/env python
"""v2-stgcn: STGCN AUG baseline + rare-class oversampling via WeightedRandomSampler.

This entrypoint changes ONLY the training sampling distribution relative to the
frozen AUG baseline (tuning_v3/train_tune.py, variant B0 + augment):

  per-sample weight  w_i = n_{y_i}^{-alpha}  (n_c = train-fold class count)
  torch.utils.data.WeightedRandomSampler(weights=w, num_samples=len(train),
                                          replacement=True, generator=GEN)
  GEN = torch.Generator().manual_seed(seed + 2000003), persistent across epochs

Everything else is kept identical to the baseline: B0 model, dropout 0, LS 0,
wd 1e-4, AdamW lr 1e-3, epochs 30, batch 32, train-only AUG with the same
hyper-parameters and dedicated generator seed=seed+1000003, unweighted CE,
val distribution untouched, best checkpoint selected by val Macro-F1 (tie ->
val loss).  The old test split is never read.

Non-sampling hyper-parameters are enforced to the frozen baseline values unless
--allow-deviate is passed (only intended for short smoke tests).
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STGCN_WORK = REPO / 'stgcn_work'
TUNING = STGCN_WORK / 'tuning_v3'
for _p in (str(HERE), str(STGCN_WORK), str(TUNING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_eval as te  # noqa: E402
import model_variants as mv  # noqa: E402
import augment_tuning as at  # noqa: E402
import model_tuning as mt  # noqa: E402
import train_tune as tt  # noqa: E402
from oof_utils import predict_val, assert_matches_recorded, save_run_oof  # noqa: E402

ENTRYPOINT = 'research_v2/stgcn/train_oversample.py'
SAMPLER_SEED_OFFSET = 2000003
AUGMENT_SEED_OFFSET = 1000003  # same as train_tune.AUGMENT_SEED_OFFSET
FROZEN = {
    'variant': 'B0',
    'epochs': 30,
    'batch_size': 32,
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'label_smoothing': 0.0,
    'dropout': 0.0,
    'augment': True,
    'class_weighting': 'none',
    'optimizer': 'adamw',
    'grad_clip': 0.0,
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='STGCN AUG + class-frequency oversampling (WeightedRandomSampler).')
    ap.add_argument('--fold-dir', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--alpha', type=float, required=True, help='sampling exponent: w_c = n_c^{-alpha}')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--label-smoothing', type=float, default=0.0)
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--grad-clip', type=float, default=0.0)
    ap.add_argument('--allow-deviate', action='store_true',
                    help='allow non-frozen hyperparams (smoke tests only; marked in run_config)')
    ap.add_argument('--overwrite', action='store_true')
    return ap


class RecordingWeightedRandomSampler(WeightedRandomSampler):
    """WeightedRandomSampler that keeps the indices drawn on the last __iter__."""

    def __init__(self, weights, num_samples, replacement=True, generator=None):
        super().__init__(weights, num_samples, replacement=bool(replacement), generator=generator)
        self.last_indices = None

    def __iter__(self):
        idx = list(super().__iter__())
        self.last_indices = np.asarray(idx, dtype=np.int64)
        return iter(idx)


def sampling_statistics(y_train, class_names, alpha):
    """Per-class weights / expected draws / effective multiplier for n_c^{-alpha}."""
    y_train = np.asarray(y_train, dtype=np.int64)
    K = len(class_names)
    n = np.bincount(y_train, minlength=K).astype(np.float64)
    N = int(len(y_train))
    raw = np.zeros(K, dtype=np.float64)
    nz = n > 0
    raw[nz] = n[nz] ** (-float(alpha))
    per_sample = raw[y_train]
    total = float(per_sample.sum())
    prob_c = (n * raw) / total  # per-class sampling probability for a single draw
    expected = prob_c * N
    mult = np.where(n > 0, expected / n, 0.0)
    return {
        'n': n.astype(int), 'raw_weight': raw, 'per_sample_weight': per_sample,
        'class_probability': prob_c, 'expected_draws': expected,
        'effective_multiplier': mult, 'total_weight': total, 'num_samples': N,
    }


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, Path):
        return str(x)
    return x


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    started = time.perf_counter()

    # non-CLI (fixed) baseline attributes carried into args / checkpoints
    args.variant = 'B0'
    args.augment = True
    args.class_weighting = 'none'
    args.optimizer = 'adamw'
    args.reliability_normalized = False
    args.c1_norm_axis = 'neighbor'
    args.c1_eps = 1e-6

    # ---- validate frozen non-sampling hyper-parameters --------------------
    devs = []
    for k, v in FROZEN.items():
        got = getattr(args, k)
        if got != v:
            devs.append(f'{k}={got!r} (frozen {v!r})')
    if devs and not args.allow_deviate:
        ap.error('non-sampling hyper-parameters differ from the frozen AUG baseline: ' + ', '.join(devs))
    if args.alpha < 0:
        ap.error('--alpha must be >= 0')
    if not math.isfinite(args.alpha):
        ap.error('--alpha must be finite')
    if not args.allow_deviate and str(args.device).lower() != 'cuda':
        ap.error('formal runs must use CUDA (--device cuda)')

    data_dir = Path(args.fold_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    if HERE not in out_dir.parents:
        ap.error(f'--out-dir must be inside {HERE}, got {out_dir}')
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f'out-dir exists and is non-empty: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)
    fold = int(data_dir.name.replace('fold', '')) if data_dir.name.startswith('fold') else -1

    # ---- deterministic setup identical in spirit to train_tune.run_train ---
    te.set_seed(int(args.seed), True)
    device = te.resolve_device(args.device)
    meta = te.load_metadata(data_dir)
    class_names = list(meta['class_names'])
    K = len(class_names)
    stats = at.stats_from_metadata(meta)

    x_train, y_train, train_names = te.load_split(data_dir, 'train')
    x_val, y_val, val_names = te.load_split(data_dir, 'val')
    train_counts = np.bincount(y_train, minlength=K).astype(int)
    val_counts = np.bincount(y_val, minlength=K).astype(int)
    N = int(len(y_train))

    # ---- sampling distribution (THE ONLY CHANGED THING) --------------------
    st = sampling_statistics(y_train, class_names, float(args.alpha))
    sample_weights = st['per_sample_weight'].astype(np.float64)
    sampler_seed = int(args.seed) + SAMPLER_SEED_OFFSET
    sampler_gen = torch.Generator()
    sampler_gen.manual_seed(sampler_seed)
    sampler = RecordingWeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.float64),
        num_samples=N, replacement=True, generator=sampler_gen,
    )
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)),
                      torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))),
        batch_size=int(args.batch_size), shuffle=False, sampler=sampler,
        num_workers=0, drop_last=False,
    )
    val_loader = te._make_loader(x_val, y_val, int(args.batch_size), False)

    sampling_block = {
        'method': 'torch.utils.data.WeightedRandomSampler',
        'scope': 'train loader only; val loader is unchanged (shuffle=False, no sampler)',
        'alpha': float(args.alpha),
        'weight_formula': 'w_c = n_c ** (-alpha) for train-fold classes with n_c > 0; per-sample weight w_i = w_{y_i}',
        'weight_source': 'train labels only',
        'num_samples': N,
        'num_samples_rule': 'len(train) per epoch',
        'replacement': True,
        'resampled_each_epoch': True,
        'generator': f'torch.Generator(CPU) manual_seed(seed + {SAMPLER_SEED_OFFSET}) = {sampler_seed}; persistent across epochs',
        'generator_seed': sampler_seed,
        'class_names': class_names,
        'train_class_counts': st['n'].tolist(),
        'per_class_raw_weight': st['raw_weight'].tolist(),
        'per_class_sampling_probability': st['class_probability'].tolist(),
        'per_class_expected_draws': st['expected_draws'].tolist(),
        'per_class_effective_multiplier': st['effective_multiplier'].tolist(),
        'per_class_original_share': (st['n'] / max(N, 1)).tolist(),
        'per_class_effective_share': st['expected_draws'].tolist(),
        'effective_multiplier_definition': 'expected_draws_per_epoch / n_c = N * p_c / n_c',
        'note': 'sampling with replacement from the training fold only; validation distribution is untouched',
    }

    # ---- model / criterion / optimizer / augmentation: unchanged -----------
    model = mt.build_tuned_model('B0', norm_axis='neighbor', eps=1e-6, reliability_mode='raw', dropout=0.0)
    model_cfg = mt.tuning_model_config('B0', norm_axis='neighbor', eps=1e-6, reliability_mode='raw', dropout=0.0)
    param_counts = mv.count_parameters(model)
    model.to(device)
    criterion = nn.CrossEntropyLoss()  # unweighted, label_smoothing=0
    criterion_desc = 'CrossEntropyLoss(unweighted mean over samples)'
    optimizer_desc = {'name': 'AdamW', 'lr': 1e-3, 'weight_decay': 1e-4,
                      'weight_decay_semantics': 'decoupled weight decay (torch.optim.AdamW)',
                      'betas': [0.9, 0.999], 'eps': 1e-8}
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    augment_seed = int(args.seed) + AUGMENT_SEED_OFFSET
    augment_fn = tt._make_augment_fn(stats, augment_seed)
    augment_config = tt.build_augment_config(True, stats, augment_seed)

    args_dict = _jsonable(vars(args))
    args_dict['data_dir'] = str(data_dir)
    args_dict['fold_dir'] = str(data_dir)
    args_dict['out_dir'] = str(out_dir)

    baseline_ref = (str(TUNING / 'cv_grid1' / 'AUG' / f'fold{fold}') if int(args.seed) == 42
                    else str(TUNING / 'cv_grid2' / 'AUG' / f'seed{int(args.seed)}' / f'fold{fold}'))

    run_config = {
        'format': 'v2-stgcn-oversample-run-config-v1',
        'created_at_utc': te.utc_now(),
        'entrypoint': ENTRYPOINT,
        'experiment': 'v2-stgcn rare-class oversampling on frozen AUG baseline',
        'only_change_vs_baseline': 'training sampler: WeightedRandomSampler with per-sample weight n_c^{-alpha}, replacement=True, num_samples=len(train)',
        'alpha': float(args.alpha),
        'args': args_dict,
        'allow_deviate': bool(args.allow_deviate),
        'variant': 'B0',
        'variant_label': 'B0',
        'reliability_mode': 'raw',
        'model_config': model_cfg,
        'param_counts': param_counts,
        'class_names': class_names,
        'num_classes': K,
        'sampling': sampling_block,
        'data': {
            'data_dir': str(data_dir),
            'fold_dir': str(data_dir),
            'train_windows': N,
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
            'note': 'stored arrays used as-is; training-only AUG uses this fold train stats (unchanged); val untouched',
            'test_split_read_by_training': False,
        },
        'class_weighting': 'none',
        'class_weights': None,
        'label_smoothing': 0.0,
        'dropout': 0.0,
        'augment': True,
        'augment_config': augment_config,
        'criterion': criterion_desc,
        'optimizer': optimizer_desc,
        'selection': {'primary': 'val_macro_f1 (max)', 'tie_breaker': 'val_loss (min)', 'test_used': False},
        'seed': int(args.seed),
        'fold': int(fold),
        'deterministic': True,
        'device': str(device),
        'baseline_reference_run': baseline_ref,
        'versions': {'python': sys.version.split()[0], 'torch': torch.__version__,
                     'numpy': np.__version__, 'sklearn': __import__('sklearn').__version__},
        'files': {'run_config': 'run_config.json', 'history': 'history.csv', 'metrics': 'metrics.json',
                  'best_checkpoint': 'best_model.pth', 'last_checkpoint': 'last_model.pth',
                  'sampling_history': 'sampling_history.csv', 'oof_prob': 'oof_prob.npz',
                  'oof_predictions': 'oof_predictions.csv', 'oof_metrics': 'oof_metrics.json'},
    }
    (out_dir / 'run_config.json').write_text(json.dumps(_jsonable(run_config), ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'[v2-stgcn] alpha={args.alpha} seed={args.seed} fold={fold} device={device} train={N} val={len(y_val)} '
          f'class_counts={train_counts.tolist()}', flush=True)
    print(f'[v2-stgcn] expected_draws={np.round(st["expected_draws"], 1).tolist()} '
          f'effective_multiplier={np.round(st["effective_multiplier"], 3).tolist()}', flush=True)
    print(f'[v2-stgcn] out_dir={out_dir}', flush=True)

    history = []
    sampling_history = []
    best = None
    best_path = out_dir / 'best_model.pth'
    last_path = out_dir / 'last_model.pth'
    history_path = out_dir / 'history.csv'
    sampling_history_path = out_dir / 'sampling_history.csv'

    with open(history_path, 'w', newline='', encoding='utf-8') as hf, \
         open(sampling_history_path, 'w', newline='', encoding='utf-8') as sf:
        writer = csv.DictWriter(hf, fieldnames=te.HISTORY_COLUMNS)
        writer.writeheader()
        hf.flush()
        swriter = csv.writer(sf)
        swriter.writerow(['epoch'] + [f'draws_{c}' for c in class_names] + ['total_draws'])
        sf.flush()
        for epoch in range(1, int(args.epochs) + 1):
            t0 = time.perf_counter()
            train_metrics = tt._run_train_epoch_tuned(
                model, train_loader, criterion, optimizer, device, class_names,
                grad_clip=float(args.grad_clip), augment_fn=augment_fn,
            )
            t1 = time.perf_counter()
            val_metrics = te._run_eval_epoch(model, val_loader, criterion, device, class_names)
            t2 = time.perf_counter()
            idx = sampler.last_indices
            if idx is None or len(idx) != N:
                raise AssertionError(f'sampler drew {None if idx is None else len(idx)} indices, expected {N}')
            realized = np.bincount(y_train[idx], minlength=K).astype(int)
            if len(realized) < K:
                realized = np.pad(realized, (0, K - len(realized))).astype(int)
            sampling_history.append({'epoch': epoch, 'draws': realized.tolist()})
            swriter.writerow([epoch] + realized.tolist() + [int(realized.sum())])
            sf.flush()

            prev_best = None if best is None else {'val_macro_f1': best['val']['macro_f1'], 'val_loss': best['val']['loss']}
            is_best = te._is_better_val(val_metrics['macro_f1'], val_metrics['loss'], prev_best)
            if is_best:
                best = {'epoch': epoch, 'val': val_metrics, 'train': train_metrics}
                payload = tt._tuning_checkpoint(
                    model, 'B0', args_dict, epoch, train_metrics, val_metrics,
                    class_names, None, model_cfg, args, 'raw', augment_config,
                )
                payload['entrypoint'] = ENTRYPOINT
                payload['alpha'] = float(args.alpha)
                payload['sampling'] = sampling_block
                payload['seed'] = int(args.seed)
                payload['only_change_vs_baseline'] = run_config['only_change_vs_baseline']
                torch.save(payload, best_path)
            last_payload = tt._tuning_checkpoint(
                model, 'B0', args_dict, epoch, train_metrics, val_metrics,
                class_names, None, model_cfg, args, 'raw', augment_config,
            )
            last_payload['entrypoint'] = ENTRYPOINT
            last_payload['alpha'] = float(args.alpha)
            last_payload['sampling'] = sampling_block
            last_payload['seed'] = int(args.seed)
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
                'train_time_s': t1 - t0,
                'val_time_s': t2 - t1,
                'epoch_time_s': t2 - t0,
                'lr': float(args.lr),
            }
            history.append(row)
            writer.writerow(row)
            hf.flush()
            print(f"epoch {epoch:03d}/{args.epochs} | train loss={train_metrics['loss']:.4f} "
                  f"acc={train_metrics['accuracy']:.4f} macro_f1={train_metrics['macro_f1']:.4f} | "
                  f"val loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']:.4f} "
                  f"macro_f1={val_metrics['macro_f1']:.4f} | {t2 - t0:.2f}s"
                  + ('  *best*' if is_best else ''), flush=True)

    assert best is not None
    best_epoch = int(best['epoch'])
    best_val = best['val']

    # ---- independent reload of the best checkpoint on val ------------------
    reloaded = te.evaluate_checkpoint(
        best_path, data_dir=str(data_dir), split='val', device=str(device),
        batch_size=int(args.batch_size),
    )
    diffs = {k: abs(float(reloaded[k]) - float(best_val[k])) for k in ('accuracy', 'macro_f1', 'loss')}
    max_abs_diff = float(max(diffs.values()))
    reload_ok = max_abs_diff <= 1e-6
    if not reload_ok:
        raise AssertionError(f'best checkpoint reload does not reproduce best_val: {diffs}')

    # ---- OOF predictions for this fold (val split) -------------------------
    pred = predict_val(best_path, data_dir, device=str(device), batch_size=int(args.batch_size))
    assert_matches_recorded(pred, out_dir / 'metrics.json') if (out_dir / 'metrics.json').exists() else None
    pred['fold'] = fold
    oof_doc = save_run_oof(out_dir, pred, fold)

    total_time = time.perf_counter() - started
    realized_arr = np.asarray([h['draws'] for h in sampling_history], dtype=int)
    sampling_block['realized_draws_per_epoch'] = realized_arr.tolist()
    sampling_block['realized_draws_mean_per_epoch'] = realized_arr.mean(axis=0).round(3).tolist()
    sampling_block['realized_draws_min_per_epoch'] = realized_arr.min(axis=0).tolist()
    sampling_block['realized_draws_max_per_epoch'] = realized_arr.max(axis=0).tolist()
    sample_draw_counts = (st['expected_draws']).tolist()
    metrics_doc = {
        'format': 'v2-stgcn-oversample-metrics-v1',
        'entrypoint': ENTRYPOINT,
        'variant': 'B0',
        'alpha': float(args.alpha),
        'seed': int(args.seed),
        'fold': fold,
        'class_names': class_names,
        'selection_rule': 'highest val Macro-F1; exact tie (|diff| <= 1e-12) -> lowest val loss; test never used',
        'best_epoch': best_epoch,
        'best_val': best_val,
        'best_train': best['train'],
        'last_epoch': int(history[-1]['epoch']),
        'last_val': {'loss': history[-1]['val_loss'], 'loss_unweighted': history[-1]['val_loss_unweighted'],
                     'accuracy': history[-1]['val_acc'], 'macro_f1': history[-1]['val_macro_f1']},
        'reload_check': {'checkpoint': str(best_path), 'split': 'val', 'max_abs_diff': max_abs_diff,
                         'metrics_match': bool(reload_ok), 'diffs': diffs},
        'class_weighting': 'none',
        'class_weights': None,
        'label_smoothing': 0.0,
        'dropout': 0.0,
        'augment': True,
        'augment_config': augment_config,
        'sampling': sampling_block,
        'oof': {'files': {'prob_npz': 'oof_prob.npz', 'predictions_csv': 'oof_predictions.csv',
                          'metrics_json': 'oof_metrics.json'},
                'best_epoch': oof_doc['best_epoch'], 'n_samples': len(pred['y_true']),
                'accuracy': oof_doc['metrics']['accuracy'], 'macro_f1': oof_doc['metrics']['macro_f1']},
        'test_split_used_in_training_or_selection': False,
        'total_time_s': float(total_time),
        'history': history,
        'files': {'best_checkpoint': 'best_model.pth', 'last_checkpoint': 'last_model.pth',
                  'history': 'history.csv', 'run_config': 'run_config.json',
                  'sampling_history': 'sampling_history.csv', 'oof_prob': 'oof_prob.npz',
                  'oof_predictions': 'oof_predictions.csv', 'oof_metrics': 'oof_metrics.json'},
    }
    (out_dir / 'metrics.json').write_text(json.dumps(_jsonable(metrics_doc), ensure_ascii=False, indent=2), encoding='utf-8')
    assert_matches_recorded(pred, out_dir / 'metrics.json')

    run_config['finished_at_utc'] = te.utc_now()
    run_config['total_time_s'] = float(total_time)
    run_config['best_epoch'] = best_epoch
    run_config['best_val_macro_f1'] = float(best_val['macro_f1'])
    run_config['best_val_accuracy'] = float(best_val['accuracy'])
    run_config['reload_check_metrics_match'] = bool(reload_ok)
    run_config['sampling'] = sampling_block
    (out_dir / 'run_config.json').write_text(json.dumps(_jsonable(run_config), ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'[v2-stgcn] done in {total_time:.1f}s | best epoch={best_epoch} '
          f'val macro_f1={best_val["macro_f1"]:.4f} val acc={best_val["accuracy"]:.4f} '
          f'val loss={best_val["loss"]:.4f} | reload_match={reload_ok}', flush=True)
    print(f'[v2-stgcn] wrote {out_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
