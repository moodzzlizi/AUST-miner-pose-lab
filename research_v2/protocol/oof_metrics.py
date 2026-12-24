#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared OOF metrics + promotion-gate helper for v2 (task-8 protocol).

Pure NumPy; no dependency on sklearn / torch. Reads one or more OOF NPZ files
with keys: y_true (n,), y_pred (n,), prob|probs (n,8) [optional], class_names
[optional], fold [optional], row_index [optional].  y_pred is recomputed from
prob when absent and must equal prob.argmax(1) otherwise (standard decision
rule).  When multiple NPZs are given they are concatenated; fold ids must then
be present and disjoint.

Usage (MLP full OOF, row order = row_index 0..28283):
  python oof_metrics.py --npz mlp_oof_pooled.npz --folds-json ../protocol/mlp_folds.json \
        --baseline baseline_oof_pooled.npz --out oof_metrics.json
Usage (ST-GCN per-fold oof_prob.npz files):
  python oof_metrics.py --npz fold0/oof_prob.npz fold1/oof_prob.npz fold2/oof_prob.npz \
        --baseline fold0_base/oof_prob.npz fold1_base/oof_prob.npz fold2_base/oof_prob.npz \
        --out oof_metrics.json

Definitions are frozen in PROTOCOL.md: pooled OOF Macro-F1 is the primary
headline metric; mean-fold Macro-F1 is the gate statistic; macro-F1 is the
unweighted mean of the 8 per-class F1s (zero_division=0).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = 'v2-oof-metrics-v1'
CLASS_NAMES = ['walking', 'sitting', 'standing', 'operation', 'stoop', 'lean_against', 'tumble', 'climb_over']
RARE_CLASSES = ['operation', 'tumble', 'climb_over']
N_CLASSES = len(CLASS_NAMES)

# Gate thresholds (WORKFLOW.md 门限 operationalised; see PROTOCOL.md)
GATE = {
    'mean_fold_macro_f1_gain_pp_min': 2.0,
    'pooled_macro_f1_gain_pp_min': 2.0,
    'folds_improved_min': 2,
    'accuracy_drop_pp_max': 1.0,
    'rare_class_f1_gain_pp_min': 5.0,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def compute_metrics(y_true, y_pred, class_names=CLASS_NAMES) -> dict:
    """Pooled classification metrics from label vectors (8x8 confusion)."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f'y_true {y_true.shape} != y_pred {y_pred.shape}')
    if y_true.size == 0:
        raise ValueError('empty label vector')
    k = len(class_names)
    if y_true.min() < 0 or y_true.max() >= k or y_pred.min() < 0 or y_pred.max() >= k:
        raise ValueError(f'labels outside [0,{k - 1}]')
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1)
    precision = np.divide(tp, tp + fp, out=np.zeros(k), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(k), where=(tp + fn) > 0)
    f1 = np.divide(2.0 * tp, 2.0 * tp + fp + fn, out=np.zeros(k), where=(2.0 * tp + fp + fn) > 0)
    per_class = [{'class_id': i, 'class_name': class_names[i], 'precision': float(precision[i]),
                  'recall': float(recall[i]), 'f1': float(f1[i]), 'support': int(support[i])} for i in range(k)]
    return {
        'n_samples': int(y_true.size),
        'accuracy': float(tp.sum() / y_true.size),
        'macro_f1': float(f1.mean()),
        'macro_precision': float(precision.mean()),
        'macro_recall': float(recall.mean()),
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_convention': 'rows = true class (0..7), cols = predicted class (0..7)',
        'class_names': list(class_names),
    }


def summarize_oof(y_true, y_pred, fold=None, class_names=CLASS_NAMES) -> dict:
    """Pooled metrics + per-fold metrics + mean-fold aggregates."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    out = {'schema': SCHEMA, 'n_samples': int(y_true.size), 'class_names': list(class_names),
           'pooled': compute_metrics(y_true, y_pred, class_names)}
    if fold is not None:
        fold = np.asarray(fold, dtype=np.int64).ravel()
        if fold.shape != y_true.shape:
            raise ValueError('fold length mismatch')
        ids = sorted(int(x) for x in np.unique(fold))
        per = {}
        for f in ids:
            mask = fold == f
            m = compute_metrics(y_true[mask], y_pred[mask], class_names)
            per[str(f)] = {'fold': f, **m}
        f1s = [per[str(f)]['macro_f1'] for f in ids]
        accs = [per[str(f)]['accuracy'] for f in ids]
        out['per_fold'] = per
        out['fold_ids'] = ids
        out['mean_fold_macro_f1'] = float(np.mean(f1s))
        out['sd_fold_macro_f1'] = float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0
        out['mean_fold_accuracy'] = float(np.mean(accs))
        out['sd_fold_accuracy'] = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
    return out


def _norm_per_fold(pf):
    """Accept dict {'0': {...}} or list [{fold:0,...}] -> {'0': {...}}."""
    if isinstance(pf, dict):
        return {str(k): v for k, v in pf.items()}
    return {str(int(v['fold'])): v for v in pf}


def gate_assessment(cand: dict, base: dict) -> dict:
    """Compare candidate OOF summary with same-fold seed baseline summary."""
    cp, bp = cand['pooled'], base['pooled']
    cpf, bpf = _norm_per_fold(cand['per_fold']), _norm_per_fold(base['per_fold'])
    folds = sorted(set(cpf) & set(bpf), key=int)
    if len(folds) != 3:
        raise ValueError(f'gate needs 3 matched folds, got {folds}')
    fold_delta_pp = {f: 100.0 * (float(cpf[f]['macro_f1']) - float(bpf[f]['macro_f1'])) for f in folds}
    folds_improved = [int(f) for f in folds if fold_delta_pp[f] > 0]
    mean_fold_gain_pp = 100.0 * (cand['mean_fold_macro_f1'] - base['mean_fold_macro_f1'])
    pooled_gain_pp = 100.0 * (cp['macro_f1'] - bp['macro_f1'])
    acc_delta_pp = 100.0 * (cp['accuracy'] - bp['accuracy'])
    cpc = {c['class_name']: c for c in cp['per_class']}
    bpc = {c['class_name']: c for c in bp['per_class']}
    per_class_delta = {name: {'f1_delta_pp': 100.0 * (cpc[name]['f1'] - bpc[name]['f1']),
                              'recall_delta_pp': 100.0 * (cpc[name]['recall'] - bpc[name]['recall']),
                              'precision_delta_pp': 100.0 * (cpc[name]['precision'] - bpc[name]['precision']),
                              'f1': cpc[name]['f1'], 'recall': cpc[name]['recall'],
                              'support': cpc[name]['support']} for name in CLASS_NAMES}
    rare_improved = [n for n in RARE_CLASSES
                     if per_class_delta[n]['f1_delta_pp'] >= GATE['rare_class_f1_gain_pp_min']
                     and per_class_delta[n]['recall_delta_pp'] > 0]
    crit = {
        'mean_fold_macro_f1_gain_pp_ge_2': bool(mean_fold_gain_pp >= GATE['mean_fold_macro_f1_gain_pp_min']),
        'pooled_macro_f1_gain_pp_ge_2': bool(pooled_gain_pp >= GATE['pooled_macro_f1_gain_pp_min']),
        'at_least_2_of_3_folds_improved': bool(len(folds_improved) >= GATE['folds_improved_min']),
        'accuracy_drop_pp_le_1': bool(acc_delta_pp >= -GATE['accuracy_drop_pp_max']),
        'at_least_one_rare_class_clearly_improved': bool(len(rare_improved) > 0),
    }
    return {
        'gate_thresholds': dict(GATE),
        'baseline_mean_fold_macro_f1': float(base['mean_fold_macro_f1']),
        'candidate_mean_fold_macro_f1': float(cand['mean_fold_macro_f1']),
        'mean_fold_macro_f1_gain_pp': float(mean_fold_gain_pp),
        'pooled_macro_f1_gain_pp': float(pooled_gain_pp),
        'pooled_accuracy_delta_pp': float(acc_delta_pp),
        'fold_macro_f1_delta_pp': fold_delta_pp,
        'folds_improved': folds_improved,
        'n_folds_improved': len(folds_improved),
        'per_class_delta': per_class_delta,
        'rare_classes_improved': rare_improved,
        'criteria': crit,
        'gate_pass': bool(all(crit.values())),
        'note': ('gate = mean-fold macro-F1 +2pp AND pooled macro-F1 +2pp (dual aggregate), '
                 '>=2/3 folds positive, pooled Acc drop <=1pp, and >=1 rare class F1 +5pp with recall up. '
                 'seed42 screen only; final 3-seed mean must pass the same gate after 43/44.')
    }


def load_oof_npz(path) -> dict:
    """Load an OOF npz (single or per-fold) into a summary dict + arrays."""
    z = np.load(str(path), allow_pickle=True)
    keys = set(z.files)
    if 'y_true' not in keys:
        raise ValueError(f'{path}: missing y_true (keys={sorted(keys)})')
    y_true = np.asarray(z['y_true']).astype(np.int64).ravel()
    pkey = 'prob' if 'prob' in keys else ('probs' if 'probs' in keys else None)
    prob = np.asarray(z[pkey]).astype(np.float64) if pkey else None
    if 'y_pred' in keys:
        y_pred = np.asarray(z['y_pred']).astype(np.int64).ravel()
    elif prob is not None:
        y_pred = prob.argmax(axis=1).astype(np.int64)
    else:
        raise ValueError(f'{path}: need y_pred or prob')
    n = y_true.size
    if y_pred.size != n:
        raise ValueError(f'{path}: y_pred length {y_pred.size} != {n}')
    if prob is not None:
        if prob.shape != (n, N_CLASSES):
            raise ValueError(f'{path}: prob shape {prob.shape} != ({n},{N_CLASSES})')
        if not np.all(np.isfinite(prob)):
            raise ValueError(f'{path}: non-finite prob')
        sd = prob.sum(axis=1)
        if np.abs(sd - 1.0).max() > 1e-3:
            raise ValueError(f'{path}: prob rows do not sum to 1 (max dev {np.abs(sd - 1).max():.3g})')
        bad = int((prob.argmax(axis=1) != y_pred).sum())
        if bad:
            raise ValueError(f'{path}: y_pred != prob.argmax for {bad} rows (non-argmax decision rule not allowed)')
    class_names = [str(x) for x in z['class_names']] if 'class_names' in keys else list(CLASS_NAMES)
    if class_names != list(CLASS_NAMES):
        raise ValueError(f'{path}: class_names {class_names} != protocol order')
    fold = np.asarray(z['fold']).astype(np.int64).ravel() if 'fold' in keys else None
    row_index = None
    for rk in ('row_index', 'row_indices', 'index', 'row'):
        if rk in keys:
            row_index = np.asarray(z[rk]).astype(np.int64).ravel()
            break
    if fold is not None and fold.size != n:
        raise ValueError(f'{path}: fold length mismatch')
    if row_index is not None and row_index.size != n:
        raise ValueError(f'{path}: row_index length mismatch')
    if row_index is not None and len(np.unique(row_index)) != n:
        raise ValueError(f'{path}: duplicate row_index values')
    return {'path': str(path), 'y_true': y_true, 'y_pred': y_pred, 'prob': prob,
            'fold': fold, 'row_index': row_index, 'class_names': class_names}


def concat_npz(paths) -> dict:
    """Concatenate one or more OOF npz files (e.g. per-fold ST-GCN files)."""
    parts = [load_oof_npz(p) for p in paths]
    if len(parts) == 1:
        return parts[0]
    has_fold = all(p['fold'] is not None for p in parts)
    folds = np.concatenate([p['fold'] for p in parts]) if has_fold else None
    if has_fold and len(set(folds.tolist())) != sum(len(set(p['fold'].tolist())) for p in parts):
        raise ValueError('duplicate fold id across npz parts')
    ri = None
    if all(p['row_index'] is not None for p in parts):
        ri = np.concatenate([p['row_index'] for p in parts])
        if len(np.unique(ri)) != ri.size:
            raise ValueError('duplicate row_index across npz parts')
    return {'path': ' + '.join(str(p) for p in paths),
            'y_true': np.concatenate([p['y_true'] for p in parts]),
            'y_pred': np.concatenate([p['y_pred'] for p in parts]),
            'prob': np.concatenate([p['prob'] for p in parts]) if all(p['prob'] is not None for p in parts) else None,
            'fold': folds, 'row_index': ri, 'class_names': parts[0]['class_names']}


def apply_folds_json(oof: dict, folds_json) -> dict:
    """Attach fold from mlp_folds.json (row_to_fold) and verify full coverage."""
    proto = json.load(open(folds_json, encoding='utf-8'))
    rtf = np.asarray(proto['row_to_fold'], dtype=np.int64)
    n = oof['y_true'].size
    ri = oof['row_index']
    if n == rtf.size and (ri is None or np.array_equal(np.sort(ri), np.arange(n))):
        order = np.arange(n) if ri is None else ri
        expected = rtf[order] if ri is not None else rtf
    elif ri is not None:
        if ri.min() < 0 or ri.max() >= rtf.size:
            raise ValueError('row_index outside mlp_folds.json row_to_fold')
        expected = rtf[ri]
    else:
        raise ValueError('cannot map folds: npz has no row_index and row count != 28284')
    if oof['fold'] is not None and not np.array_equal(oof['fold'], expected):
        raise ValueError('npz fold column disagrees with mlp_folds.json row_to_fold')
    oof['fold'] = expected
    if n == rtf.size and ri is not None:
        if not np.array_equal(np.sort(ri), np.arange(n)):
            raise ValueError('row_index is not a permutation of 0..28283')
    return oof


def summarize_arrays(oof: dict) -> dict:
    doc = summarize_oof(oof['y_true'], oof['y_pred'], oof['fold'], oof['class_names'])
    doc['source'] = oof.get('path', '')
    doc['generated_utc'] = utc_now()
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz', nargs='+', required=True, help='OOF npz file(s); multiple are concatenated')
    ap.add_argument('--folds-json', default=None, help='mlp_folds.json; attach/verify fold via row_to_fold (MLP 28284-row OOF)')
    ap.add_argument('--baseline', nargs='+', default=None, help='baseline OOF npz file(s) for same-fold gate assessment')
    ap.add_argument('--out', default=None, help='write JSON result here')
    ap.add_argument('--no-gate', action='store_true', help='skip gate even if --baseline is given')
    args = ap.parse_args(argv)

    oof = concat_npz(args.npz)
    if args.folds_json:
        oof = apply_folds_json(oof, args.folds_json)
    doc = summarize_arrays(oof)
    if args.baseline and not args.no_gate:
        boof = concat_npz(args.baseline)
        if args.folds_json:
            boof = apply_folds_json(boof, args.folds_json)
        bdoc = summarize_arrays(boof)
        if doc.get('per_fold') is None or bdoc.get('per_fold') is None:
            raise SystemExit('gate needs fold ids: give per-fold npz files with fold column or --folds-json')
        doc['baseline_source'] = bdoc.get('source', '')
        doc['gate'] = gate_assessment(doc, bdoc)
    text = json.dumps(doc, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding='utf-8')
        print(f'wrote {args.out}')
    c = doc['pooled']
    print(f"n={doc['n_samples']} pooled acc={c['accuracy']:.6f} macroF1={c['macro_f1']:.6f}" +
          (f" meanFoldF1={doc['mean_fold_macro_f1']:.6f}" if 'mean_fold_macro_f1' in doc else ''))
    if 'gate' in doc:
        g = doc['gate']
        print(f"gate_pass={g['gate_pass']} meanFoldGain={g['mean_fold_macro_f1_gain_pp']:+.2f}pp "
              f"pooledGain={g['pooled_macro_f1_gain_pp']:+.2f}pp accDelta={g['pooled_accuracy_delta_pp']:+.2f}pp "
              f"foldsImproved={g['folds_improved']} rareImproved={g['rare_classes_improved']}")
        print('criteria: ' + json.dumps(g['criteria']))
    if not args.out:
        print(text[:4000])
    return 0


if __name__ == '__main__':
    sys.exit(main())