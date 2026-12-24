#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-fold horizontal-flip TTA probe for the MLP baseline and alpha0.50 (fold 0).

This is an exploratory, single-fold probe, NOT a protocol gate evaluation.  It
reuses the frozen cv_train_mlp feature builder and checkpoints read-only and
writes only under research_v2/postprocess/.

Flip definition (dataset_meta keypoint order 0..13):
  joint pairs: (0,1),(2,3),(4,5),(6,7),(8,9),(10,11); 12=top_head,13=neck fixed
  raw normalized x: x_norm -> -x_norm (bbox centre is on the mirror axis), y unchanged
  after per-fold standardization x_new=(x_norm-mx)/sx, so:
      x_new_flip = -x_new - 2*mx/sx
  then swap the paired joints as 4-channel blocks (x, y, conf, valid_mask).
  Invalid joints remain all-zero (x, y, conf, mask untouched except block swap).
"""
from __future__ import annotations

import os
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import sys
sys.dont_write_bytecode = True

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
MLP_DIR = RESEARCH / 'mlp'
DATA_DIR = ROOT / 'data' / 'mlp_dslmf_v1'
PROTOCOL_DIR = RESEARCH / 'protocol'
FOLDS_JSON = PROTOCOL_DIR / 'mlp_folds.json'
OUT_JSON = HERE / 'tta_probe.json'
OUT_NPZ = HERE / 'tta_fold0_probe.npz'
SEED = 42
FOLD = 0
CONFIGS = ['baseline', 'alpha0.50']
N_JOINTS = 14
N_CHANNELS = 4
PERM = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12, 13], dtype=np.int64)

sys.path.insert(0, str(MLP_DIR))
sys.path.insert(0, str(PROTOCOL_DIR))
import cv_train_mlp as cv  # noqa: E402 (read-only reuse)
import oof_metrics as om  # noqa: E402


def utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def flip_xy_features(X_new, norm_doc):
    """Horizontal flip in per-fold-standardized feature space, then pair swap."""
    n = X_new.shape[0]
    f = X_new.reshape(n, N_JOINTS, N_CHANNELS).astype(np.float64).copy()
    mx, my = [float(v) for v in norm_doc['fold_train_mean']]
    sx, sy = [float(v) for v in norm_doc['fold_train_std']]
    mask = f[:, :, 3] > 0.5
    xflip = -f[:, :, 0] - 2.0 * mx / sx
    f[:, :, 0] = np.where(mask, xflip, 0.0)
    # y, confidence, valid_mask are unchanged; then swap paired joints
    f = f[:, PERM, :]
    return np.ascontiguousarray(f.reshape(n, N_JOINTS * N_CHANNELS).astype(np.float32))


def infer_logits(model, X, batch_size=512):
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size]))
            out = model.forward_logits(xb)
            parts.append(out.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=0)


def metrics_dict(y, pred):
    m = om.compute_metrics(y, pred, class_names=om.CLASS_NAMES)
    return {
        'n_samples': int(m['n_samples']),
        'accuracy_pct': float(m['accuracy'] * 100.0),
        'macro_f1_pct': float(m['macro_f1'] * 100.0),
        'macro_precision_pct': float(m['macro_precision'] * 100.0),
        'macro_recall_pct': float(m['macro_recall'] * 100.0),
        'per_class': [
            {'class_id': int(c['class_id']), 'class_name': c['class_name'],
             'precision_pct': float(c['precision'] * 100.0),
             'recall_pct': float(c['recall'] * 100.0),
             'f1_pct': float(c['f1'] * 100.0), 'support': int(c['support'])}
            for c in m['per_class']
        ],
    }


def delta_pp(new, old):
    out = {
        'accuracy_pp': new['accuracy_pct'] - old['accuracy_pct'],
        'macro_f1_pp': new['macro_f1_pct'] - old['macro_f1_pct'],
        'per_class_f1_pp': {},
        'per_class_recall_pp': {},
    }
    for cn, co in zip(new['per_class'], old['per_class']):
        assert cn['class_name'] == co['class_name']
        out['per_class_f1_pp'][cn['class_name']] = cn['f1_pct'] - co['f1_pct']
        out['per_class_recall_pp'][cn['class_name']] = cn['recall_pct'] - co['recall_pct']
    return out


def main():
    t0 = time.perf_counter()
    meta = json.load(open(DATA_DIR / 'dataset_meta.json', 'r', encoding='utf-8'))
    features = np.load(DATA_DIR / 'features.npy', allow_pickle=False)
    labels = np.load(DATA_DIR / 'labels.npy', allow_pickle=False).astype(np.int64)
    samples = [json.loads(line) for line in open(DATA_DIR / 'samples.jsonl', 'r', encoding='utf-8')]
    clip_ids = np.array([str(s['clip_id']) for s in samples])
    fr = cv.load_fold_rows(FOLDS_JSON, FOLD, samples)
    val_idx = fr['val_idx']
    y_val = labels[val_idx]
    X_new, norm_doc = cv.build_fold_features(features, labels, fr['train_idx'], val_idx, meta)
    X_val = np.ascontiguousarray(X_new[val_idx])
    X_flip = flip_xy_features(X_val, norm_doc)
    X_flip2 = flip_xy_features(X_flip, norm_doc)

    # --- direct-from-raw flip check (independent of, and equal to, the formula) ---
    raw = features[val_idx].reshape(len(val_idx), N_JOINTS, N_CHANNELS).astype(np.float64)
    old = meta['standardization']
    old_mx, old_sx = float(old['mean_x']), float(old['std_x'])
    old_my, old_sy = float(old['mean_y']), float(old['std_y'])
    m = raw[:, :, 3] > 0.5
    xn = np.zeros_like(raw[:, :, 0]); yn = np.zeros_like(raw[:, :, 1])
    xn[m] = raw[:, :, 0][m] * old_sx + old_mx
    yn[m] = raw[:, :, 1][m] * old_sy + old_my
    fmx, fsx = [float(v) for v in norm_doc['fold_train_mean']], [float(v) for v in norm_doc['fold_train_std']]
    fx = np.zeros_like(xn); fy = np.zeros_like(yn)
    fx[m] = (-xn[m] - fmx[0]) / fsx[0]
    fy[m] = (yn[m] - fmx[1]) / fsx[1]
    direct = np.zeros((len(val_idx), N_JOINTS, N_CHANNELS), dtype=np.float64)
    direct[:, :, 0] = fx; direct[:, :, 1] = fy; direct[:, :, 2] = raw[:, :, 2]; direct[:, :, 3] = raw[:, :, 3]
    direct = direct[:, PERM, :].reshape(len(val_idx), -1).astype(np.float32)
    flip_formula_maxdiff = float(np.abs(direct.astype(np.float64) - X_flip.astype(np.float64)).max())
    double_flip_maxdiff = float(np.abs(X_flip2.astype(np.float64) - X_val.astype(np.float64)).max())
    assert flip_formula_maxdiff < 1e-5, flip_formula_maxdiff
    assert double_flip_maxdiff < 1e-5, double_flip_maxdiff
    # invalid points stay all-zero after flip; mask is only joint-swapped
    fm = X_flip.reshape(-1, N_JOINTS, N_CHANNELS)[:, :, 3] > 0.5
    assert np.array_equal(fm, m[:, PERM])
    assert np.all(X_flip.reshape(-1, N_JOINTS, N_CHANNELS)[~fm] == 0.0)

    report = {
        'format': 'v2-postprocess-tta-probe-v1',
        'generated_utc': utc_now(),
        'purpose': 'one-fold horizontal-flip TTA feasibility probe (exploratory; not a 3-fold gate evaluation)',
        'seed': SEED, 'fold': FOLD, 'configs': CONFIGS,
        'n_val': int(len(val_idx)), 'clip_ids': sorted(set(clip_ids[val_idx].tolist()))[:0],
        'n_val_clips': int(len(set(clip_ids[val_idx].tolist()))),
        'method': {
            'flip': 'x_norm -> -x_norm in raw normalized coords; equivalently x_new -> -x_new - 2*mean_x_fold/std_x_fold; then swap joint pairs (0,1),(2,3),(4,5),(6,7),(8,9),(10,11), head(12)/neck(13) fixed; y, confidence, valid_mask unchanged except the same joint-block swap; invalid stay all-zero',
            'joint_permutation': PERM.tolist(),
            'tta_prob': '0.5*p_orig + 0.5*p_flip (probability averaging)',
            'tta_logit': 'softmax(0.5*logits_orig + 0.5*logits_flip) (secondary, diagnostic only)',
            'selection': 'none: this is a single-fold probe, no gate verdict and no tuning on results',
        },
        'normalization': {k: norm_doc[k] for k in ('fold_train_mean', 'fold_train_std', 'n_train_rows', 'n_val_rows', 'n_train_valid_points', 'leakage_guard')},
        'flip_checks': {
            'max_abs_diff_direct_raw_flip_vs_formula': flip_formula_maxdiff,
            'max_abs_diff_double_flip_vs_original': double_flip_maxdiff,
            'invalid_points_all_zero_after_flip': True,
        },
        'configs_result': {}, 'deltas_vs_orig': {},
    }

    npz_payload = {'row_indices': val_idx.astype(np.int64), 'y_true': y_val.astype(np.int64),
                   'fold': np.full(len(val_idx), FOLD, dtype=np.int64),
                   'clip_ids': clip_ids[val_idx]}
    for cfg in CONFIGS:
        run_dir = MLP_DIR / 'runs' / f'seed{SEED}' / f'fold{FOLD}' / cfg
        payload = cv.load_checkpoint(run_dir / 'best_model.pth', map_location='cpu')
        model = cv.model_from_checkpoint(payload, strict=True)
        logits_o = infer_logits(model, X_val)
        logits_f = infer_logits(model, X_flip)
        p_o = softmax(logits_o); p_f = softmax(logits_f)
        p_tta = 0.5 * p_o + 0.5 * p_f
        p_tta_logit = softmax(0.5 * logits_o.astype(np.float64) + 0.5 * logits_f.astype(np.float64))
        variants = {
            'orig': p_o.argmax(1),
            'flip': p_f.argmax(1),
            'tta_prob': p_tta.argmax(1),
            'tta_logit': p_tta_logit.argmax(1),
        }
        vp = np.load(run_dir / 'val_predictions.npz', allow_pickle=True)
        assert np.array_equal(vp['row_indices'], val_idx)
        assert np.array_equal(vp['y_true'], y_val)
        maxdiff_vp = float(np.abs(vp['probs'].astype(np.float64) - p_o).max())
        argmax_vp_eq = bool(np.array_equal(vp['probs'].argmax(1), p_o.argmax(1)))
        z = np.load(MLP_DIR / 'oof' / f'{cfg}_seed{SEED}.npz', allow_pickle=True)
        zr = np.flatnonzero(z['fold'] == FOLD)
        zr = zr[np.argsort(z['row_indices'][zr])]
        assert np.array_equal(z['row_indices'][zr], val_idx)
        assert np.array_equal(z['y_true'][zr], y_val)
        official_fold = om.compute_metrics(y_val, z['y_pred'][zr], class_names=om.CLASS_NAMES)
        maxdiff_oof = float(np.abs(z['probs'][zr].astype(np.float64) - p_o).max())
        assert maxdiff_vp < 2e-5 and maxdiff_oof < 2e-5 and argmax_vp_eq
        assert abs(official_fold['macro_f1'] - om.compute_metrics(y_val, p_o.argmax(1))['macro_f1']) < 1e-12

        res = {name: metrics_dict(y_val, pred) for name, pred in variants.items()}
        report['configs_result'][cfg] = {
            'best_epoch': int(payload['epoch']) if isinstance(payload.get('epoch'), (int, np.integer)) else payload.get('epoch'),
            'checkpoint_sha256': sha256(run_dir / 'best_model.pth'),
            'orig_reproduction': {'max_abs_prob_diff_vs_val_predictions': maxdiff_vp,
                                   'max_abs_prob_diff_vs_oof': maxdiff_oof,
                                   'argmax_equal_to_stored': argmax_vp_eq,
                                   'official_fold_metrics_match': True},
            'agreement_orig_vs_flip_argmax_pct': float((p_o.argmax(1) == p_f.argmax(1)).mean() * 100.0),
            'variants': res,
        }
        report['deltas_vs_orig'][cfg] = {k: delta_pp(res[k], res['orig']) for k in ('flip', 'tta_prob', 'tta_logit')}
        for name, p in (('orig', p_o), ('flip', p_f), ('tta_prob', p_tta), ('tta_logit', p_tta_logit)):
            npz_payload[f'probs_{name}_{cfg.replace(".", "").replace("-", "_")}'] = p.astype(np.float32)
        print(f'[{cfg}] orig Acc {res["orig"]["accuracy_pct"]:.3f} F1 {res["orig"]["macro_f1_pct"]:.3f} | flip Acc {res["flip"]["accuracy_pct"]:.3f} F1 {res["flip"]["macro_f1_pct"]:.3f} | TTA_prob Acc {res["tta_prob"]["accuracy_pct"]:.3f} F1 {res["tta_prob"]["macro_f1_pct"]:.3f} | TTA_logit Acc {res["tta_logit"]["accuracy_pct"]:.3f} F1 {res["tta_logit"]["macro_f1_pct"]:.3f}', flush=True)

    np.savez_compressed(OUT_NPZ, **npz_payload)
    report['outputs'] = {'json': str(OUT_JSON), 'npz': str(OUT_NPZ), 'npz_sha256': sha256(OUT_NPZ)}
    report['elapsed_sec'] = round(time.perf_counter() - t0, 3)
    with open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print('wrote', OUT_JSON, OUT_NPZ, 'elapsed', report['elapsed_sec'], 's', flush=True)


if __name__ == '__main__':
    main()

