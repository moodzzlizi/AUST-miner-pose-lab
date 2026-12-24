#!/usr/bin/env python
"""OOF prediction helpers for v2-stgcn oversampling experiments.

Reads a best_model.pth checkpoint, runs eval-mode inference on the fold's val
split (never test), verifies the metrics against the recorded best_val, and
writes oof_prob.npz / oof_predictions.csv / oof_metrics.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
STGCN_WORK = REPO / 'stgcn_work'
TUNING = STGCN_WORK / 'tuning_v3'
FOLDS_DIR = TUNING / 'folds'

for p in (str(STGCN_WORK), str(TUNING)):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_eval as te  # noqa: E402
import model_variants as mv  # noqa: E402


def resolve_device(device: str = 'cuda') -> torch.device:
    return te.resolve_device(device)


def load_checkpoint_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt.get('model_config', {}) or {}
    variant = ckpt.get('variant') or ckpt.get('args', {}).get('variant')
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
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict_val(ckpt_path, data_dir, device='cuda', batch_size=32):
    """Eval-mode predictions on the fold val split; returns dict with probs."""
    ckpt_path = Path(ckpt_path)
    data_dir = Path(data_dir)
    dev = resolve_device(device)
    model, ckpt = load_checkpoint_model(ckpt_path, dev)
    meta = te.load_metadata(data_dir)
    class_names = list(meta['class_names'])
    x, y, names = te.load_split(data_dir, 'val')
    loader = te._make_loader(x, y, int(batch_size), shuffle=False)
    logits_all, y_all = [], []
    for xb, yb in loader:
        out = model(xb.to(dev))
        logits_all.append(out.detach().cpu().numpy())
        y_all.append(yb.numpy())
    logits = np.concatenate(logits_all, axis=0).astype(np.float64)
    y_true = np.concatenate(y_all, axis=0).astype(np.int64)
    if not np.array_equal(y_true, y):
        raise AssertionError('prediction order does not match val label order')
    prob = F.softmax(torch.from_numpy(logits), dim=1).numpy()
    y_pred = prob.argmax(axis=1).astype(np.int64)
    m = te.classification_metrics(y_true, y_pred, class_names)
    m['loss_unweighted'] = float(F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y_true), reduction='mean').item())
    return {
        'names': list(names), 'y_true': y_true, 'y_pred': y_pred,
        'prob': prob.astype(np.float32), 'logits': logits.astype(np.float32),
        'metrics': m, 'best_epoch': int(ckpt.get('epoch', -1)),
        'class_names': class_names, 'checkpoint': str(ckpt_path),
        'data_dir': str(data_dir),
    }


def assert_matches_recorded(pred, metrics_json_path, tol=1e-9):
    """Assert our re-evaluated val metrics equal the recorded best_val metrics."""
    doc = json.loads(Path(metrics_json_path).read_text(encoding='utf-8'))
    bv = doc['best_val']
    got = pred['metrics']
    diffs = {k: abs(float(got[k]) - float(bv[k])) for k in ('accuracy', 'macro_f1')}
    if max(diffs.values()) > tol:
        raise AssertionError(f're-evaluated val metrics differ from recorded best_val: {diffs}')
    # per-class f1 must match too
    for a, b in zip(got['per_class'], bv['per_class']):
        if abs(float(a['f1']) - float(b['f1'])) > tol:
            raise AssertionError(f'per-class f1 mismatch: {a} vs {b}')
    if got['confusion_matrix'] != bv['confusion_matrix']:
        raise AssertionError('confusion matrix mismatch vs recorded best_val')
    return doc


def save_run_oof(run_dir, pred, fold: int, write_pooled_helpers=True):
    """Write oof_prob.npz, oof_predictions.csv, oof_metrics.json into run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    names = np.asarray(pred['names'], dtype=object).astype(str)
    np.savez_compressed(
        run_dir / 'oof_prob.npz',
        clip_name=names, y_true=pred['y_true'].astype(np.int64), y_pred=pred['y_pred'].astype(np.int64),
        prob=pred['prob'].astype(np.float32), logits=pred['logits'].astype(np.float32),
        fold=np.full(len(names), int(fold), dtype=np.int64),
        class_names=np.asarray(pred['class_names'], dtype=object).astype(str),
    )
    n_cls = pred['prob'].shape[1]
    with open(run_dir / 'oof_predictions.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['fold', 'index', 'clip_name', 'y_true', 'y_pred'] + [f'prob_{i}' for i in range(n_cls)])
        for i in range(len(names)):
            w.writerow([int(fold), i, str(names[i]), int(pred['y_true'][i]), int(pred['y_pred'][i])] + [f'{float(p):.8f}' for p in pred['prob'][i]])
    doc = {
        'format': 'v2-stgcn-oof-metrics-v1',
        'fold': int(fold),
        'checkpoint': str(pred['checkpoint']),
        'data_dir': str(pred['data_dir']),
        'best_epoch': int(pred['best_epoch']),
        'split': 'val (out-of-fold for this fold; test never read)',
        'metrics': pred['metrics'],
        'class_names': pred['class_names'],
    }
    (run_dir / 'oof_metrics.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    return doc


def pool_predictions(pred_list, class_names):
    """Pool per-fold OOF predictions -> pooled metrics + per-fold metrics."""
    y_true = np.concatenate([p['y_true'] for p in pred_list])
    y_pred = np.concatenate([p['y_pred'] for p in pred_list])
    prob = np.concatenate([p['prob'] for p in pred_list])
    pooled = te.classification_metrics(y_true, y_pred, class_names)
    pooled['n_samples'] = int(len(y_true))
    per_fold = []
    for i, p in enumerate(pred_list):
        m = p['metrics'] if 'metrics' in p else te.classification_metrics(p['y_true'], p['y_pred'], class_names)
        per_fold.append({
            'fold': int(p.get('fold', i)),
            'n_samples': int(len(p['y_true'])),
            'accuracy': float(m['accuracy']),
            'macro_f1': float(m['macro_f1']),
            'per_class_f1': [float(c['f1']) for c in m['per_class']],
            'per_class_recall': [float(c['recall']) for c in m['per_class']],
            'per_class_precision': [float(c['precision']) for c in m['per_class']],
            'confusion_matrix': m['confusion_matrix'],
        })
    return {'pooled': pooled, 'per_fold': per_fold, 'y_true': y_true, 'y_pred': y_pred, 'prob': prob}


def save_pooled(pooled_dict, out_dir, class_names, prefix='pooled_oof'):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f'{prefix}_prob.npz',
        y_true=pooled_dict['y_true'].astype(np.int64), y_pred=pooled_dict['y_pred'].astype(np.int64),
        prob=pooled_dict['prob'].astype(np.float32),
        class_names=np.asarray(class_names, dtype=object).astype(str),
    )
    doc = {
        'format': 'v2-stgcn-pooled-oof-metrics-v1',
        'pooled': pooled_dict['pooled'],
        'per_fold': pooled_dict['per_fold'],
        'class_names': class_names,
    }
    (out_dir / f'{prefix}_metrics.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    return doc
