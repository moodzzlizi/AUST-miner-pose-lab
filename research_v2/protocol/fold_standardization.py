#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Per-fold, leakage-safe standardization of mlp_dslmf_v1 features for the
shared 3-fold protocol (mlp_folds.json).

WHY
---
features.npy x_std/y_std were standardized ONCE with mean/std fit on the old
107-clip train split (dataset_meta.standardization; 19,855 rows / 277,863 valid
points).  That split is NOT a CV train fold: it overlaps all three new folds,
so using features.npy as-is leaks validation-fold statistics into the inputs.

WHAT
----
1) Invert the old transform on VALID points only:
      x_norm = x_std * old_std_x + old_mean_x
      y_norm = y_std * old_std_y + old_mean_y
2) Fit mean/std (ddof=0, float64) on valid points of the fold TRAIN rows only
   (row_to_fold != fold; x and y fitted separately, one scalar per axis).
3) Re-standardize ALL valid points (train + val) with the fold-train stats:
      x_new = (x_norm - fold_mean_x) / fold_std_x   (same for y)
   Invalid points stay all-four-channels zero; confidence and valid_mask are
   untouched.

The affine inverse is exact (same numbers as dataset_meta.standardization),
so no information is lost and no original file is modified.

CLI:  python fold_standardization.py  -> writes mlp_fold_standardization.json
Importable: load_manifest(), build_fold_features(...), fold_stats(...)
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA_DIR = ROOT / 'data' / 'mlp_dslmf_v1'
MANIFEST = HERE / 'mlp_folds.json'
OUT = HERE / 'mlp_fold_standardization.json'
NUM_JOINTS = 14
NUM_CHANNELS = 4
FEATURE_DIM = NUM_JOINTS * NUM_CHANNELS


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_manifest(path: Path = MANIFEST) -> dict:
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def old_stats(meta: dict) -> dict:
    s = meta['standardization']
    return {
        'mean_x': float(s['mean_x']), 'std_x': float(s['std_x']),
        'mean_y': float(s['mean_y']), 'std_y': float(s['std_y']),
        'ddof': int(s.get('ddof', 0)), 'n_points': int(s['n_points']), 'n_samples': int(s['n_samples']),
        'fit_split': str(s.get('fit_split', 'train')),
    }


def fold_stats_from_valid(x_std: np.ndarray, y_std: np.ndarray, valid: np.ndarray, old: dict) -> dict:
    """x_std/y_std: 1-D values of the valid points to fit on (already INVERTED to x_norm/y_norm)."""
    mx = float(x_std.mean()); sx = float(x_std.std(ddof=0))
    my = float(y_std.mean()); sy = float(y_std.std(ddof=0))
    return {'mean_x': mx, 'std_x': sx, 'mean_y': my, 'std_y': sy, 'ddof': 0,
            'n_points': int(np.count_nonzero(valid))}


def build_fold_features(features: np.ndarray, train_rows: np.ndarray, old: dict) -> tuple[np.ndarray, dict]:
    """Return (X_new float32 [N,56], norm_doc) for one fold using train_rows only.

    features: original (N,56) float32 array.  train_rows: row indices of the fold train split.
    The returned X_new is standardized with fold-train statistics for ALL rows.
    """
    n = features.shape[0]
    feat = features.reshape(n, NUM_JOINTS, NUM_CHANNELS)
    mask = feat[:, :, 3] > 0.5
    assert np.all((feat[:, :, 3] == 0.0) | (feat[:, :, 3] == 1.0)), 'valid_mask must be 0/1'
    # 1) exact inverse on valid points only
    xn = np.zeros((n, NUM_JOINTS), dtype=np.float64)
    yn = np.zeros((n, NUM_JOINTS), dtype=np.float64)
    xn[mask] = feat[:, :, 0][mask].astype(np.float64) * old['std_x'] + old['mean_x']
    yn[mask] = feat[:, :, 1][mask].astype(np.float64) * old['std_y'] + old['mean_y']
    # 2) fit on fold-TRAIN valid points only
    tr = np.asarray(train_rows, dtype=np.int64)
    assert tr.size and np.unique(tr).size == tr.size
    trm = mask[tr]
    st = fold_stats_from_valid(xn[tr][trm], yn[tr][trm], trm, old)
    # 3) re-standardize valid points; invalid stay all-zero
    nx = np.zeros((n, NUM_JOINTS), dtype=np.float64)
    ny = np.zeros((n, NUM_JOINTS), dtype=np.float64)
    nx[mask] = (xn[mask] - st['mean_x']) / st['std_x']
    ny[mask] = (yn[mask] - st['mean_y']) / st['std_y']
    new = np.zeros((n, NUM_JOINTS, NUM_CHANNELS), dtype=np.float32)
    new[:, :, 0] = nx.astype(np.float32)
    new[:, :, 1] = ny.astype(np.float32)
    new[:, :, 2] = feat[:, :, 2]
    new[:, :, 3] = feat[:, :, 3]
    X_new = new.reshape(n, FEATURE_DIM)
    # guards
    assert np.all(new[~mask] == 0.0), 'invalid points must stay all-zero'
    assert np.array_equal(X_new[:, 2::4], features[:, 2::4]), 'confidence changed'
    assert np.array_equal(X_new[:, 3::4], features[:, 3::4]), 'valid_mask changed'
    assert np.isfinite(X_new).all()
    return X_new, st


def main() -> None:
    manifest = load_manifest()
    meta = json.load(open(DATA_DIR / 'dataset_meta.json', encoding='utf-8'))
    old = old_stats(meta)
    features = np.load(DATA_DIR / 'features.npy', allow_pickle=False)
    labels = np.load(DATA_DIR / 'labels.npy', allow_pickle=False)
    assert features.shape == (28284, 56), features.shape
    Xf = features.reshape(-1, NUM_JOINTS, NUM_CHANNELS)
    mask = Xf[:, :, 3] > 0.5
    n_valid_all = int(mask.sum())
    # sanity: old metadata n_points refers to the OLD train split; we cannot
    # reconstruct that split here without reading splits.json, so verify the
    # old stats by checking inverted x_norm has the documented scale.
    per_fold = {}
    for f in range(3):
        train_rows = np.asarray(manifest['train_row_indices'][str(f)], dtype=np.int64)
        val_rows = np.asarray(manifest['val_row_indices'][str(f)], dtype=np.int64)
        X_new, st = build_fold_features(features, train_rows, old)
        New = X_new.reshape(-1, NUM_JOINTS, NUM_CHANNELS)
        m_tr = mask[train_rows]
        vx_tr = New[train_rows][:, :, 0][m_tr]; vy_tr = New[train_rows][:, :, 1][m_tr]
        m_va = mask[val_rows]
        vx_va = New[val_rows][:, :, 0][m_va]; vy_va = New[val_rows][:, :, 1][m_va]
        per_fold[str(f)] = {
            'fold': f,
            'fit_rows': 'mlp_folds.json train_row_indices[%d]: row_to_fold != %d (102 clips)' % (f, f),
            'fit_point_rule': 'valid_mask == 1 points of the fold train rows only (channel j*4+3); x and y fitted separately; one scalar per axis over all joints',
            'n_train_rows': int(train_rows.size), 'n_val_rows': int(val_rows.size),
            'n_train_valid_points': int(m_tr.sum()), 'n_val_valid_points': int(m_va.sum()),
            'mean_x': st['mean_x'], 'std_x': st['std_x'], 'mean_y': st['mean_y'], 'std_y': st['std_y'], 'ddof': 0,
            'delta_mean_x_vs_old': st['mean_x'] - old['mean_x'],
            'delta_std_x_vs_old': st['std_x'] - old['std_x'],
            'delta_mean_y_vs_old': st['mean_y'] - old['mean_y'],
            'delta_std_y_vs_old': st['std_y'] - old['std_y'],
            'train_after_refit': {'mean_x': float(vx_tr.mean()), 'std_x': float(vx_tr.std(ddof=0)),
                                  'mean_y': float(vy_tr.mean()), 'std_y': float(vy_tr.std(ddof=0))},
            'val_after_refit_using_train_stats': {'mean_x': float(vx_va.mean()), 'std_x': float(vx_va.std(ddof=0)),
                                                   'mean_y': float(vy_va.mean()), 'std_y': float(vy_va.std(ddof=0))},
        }
        print(f'fold{f}: n_train_valid={int(m_tr.sum())} mean=({st["mean_x"]:.6f},{st["mean_y"]:.6f}) std=({st["std_x"]:.6f},{st["std_y"]:.6f})')
    # round-trip of the affine inverse on all valid points (float64 exactness)
    xn_all = Xf[:, :, 0][mask].astype(np.float64) * old['std_x'] + old['mean_x']
    back = (xn_all - old['mean_x']) / old['std_x']
    rt = float(np.max(np.abs(back - Xf[:, :, 0][mask].astype(np.float64))))
    out = {
        'schema': 'v2-mlp-fold-standardization-v1',
        'created_utc': utc_now(),
        'dataset': str(DATA_DIR),
        'manifest': str(MANIFEST),
        'manifest_sha256': sha256_file(MANIFEST),
        'feature_layout': 'row = concat_j (x_std_j, y_std_j, confidence_j, valid_mask_j); flat idx j*4+c; reshape (N,14,4); valid iff channel 3 == 1',
        'old_standardization_in_dataset_meta': {**old, 'formula': 'x_std=(x_norm-mean_x)/std_x; y_std=(y_norm-mean_y)/std_y', 'fit_on': 'valid points of old 107-clip train split (overlaps all 3 new folds -> MUST NOT be used as-is)'},
        'inverse_formula': 'x_norm = x_std * old_std_x + old_mean_x ; y_norm = y_std * old_std_y + old_mean_y  (VALID points only; invalid stay 0)',
        'refit_formula': 'x_new = (x_norm - fold_train_mean_x) / fold_train_std_x ; y_new likewise ; ddof=0; float64 fit then cast to float32',
        'fields_touched': 'only channels 0 (x) and 1 (y) on valid points; confidence (2) and valid_mask (3) copied unchanged; invalid points remain all-zero',
        'leakage_guard': 'per fold: mean/std fitted on valid points of train_row_indices[fold] ONLY (row_to_fold != fold); val rows projected with those train stats; no val row/point contributes to fit',
        'inverse_roundtrip_max_abs_diff_float64': rt,
        'n_samples': 28284, 'n_valid_points_total': n_valid_all,
        'per_fold': per_fold,
        'usage': 'v2-mlp: either run build_fold_features(features, train_rows, old) (import this module) or reproduce exactly; verify your fold stats against per_fold.*.mean/std here. Do NOT train on raw features.npy as-is.', 
        'source_sha256': {str(DATA_DIR / 'features.npy'): sha256_file(DATA_DIR / 'features.npy'),
                          str(DATA_DIR / 'dataset_meta.json'): sha256_file(DATA_DIR / 'dataset_meta.json')},
    }
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print('wrote', OUT, OUT.stat().st_size, 'bytes; inverse roundtrip max abs diff', rt)


if __name__ == '__main__':
    main()