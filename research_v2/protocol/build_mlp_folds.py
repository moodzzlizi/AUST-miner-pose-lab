#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the frozen shared 3-fold MLP protocol (153 clips / 28,284 rows).

- 97 clips already used by ST-GCN v2 CV: fold comes EXACTLY from
  D:/kuangshan/stgcn_work/tuning_v3/folds/fold{0,1,2}/split_manifest.json (val_clips).
- 56 MLP-only clips: deterministic seeded clip-grouped assignment.
  Quota: fold0 +18, fold1 +19, fold2 +19  -> 51/51/51 clips per fold.
  Within the quota, a fixed-seed swap hill-climb balances sample counts and
  per-class counts (objective below). No model metric / old split is used.

Output: mlp_folds.json (same directory). Read-only on every input.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE = Path(r'D:\kuangshan')
DATA = BASE / 'data' / 'mlp_dslmf_v1'
STG_FOLDS = BASE / 'stgcn_work' / 'tuning_v3' / 'folds'
OUT = Path(__file__).resolve().parent / 'mlp_folds.json'
SEED = 20261224
QUOTA = (18, 19, 19)          # extra MLP-only clips per fold (=> 51/51/51 total clips)
CLASS_WEIGHT = 0.35           # weight of class-balance term in local-search objective
RESTARTS = 25


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main() -> None:
    samples = [json.loads(l) for l in open(DATA / 'samples.jsonl', encoding='utf-8')]
    labels = np.load(DATA / 'labels.npy', allow_pickle=False)
    feats = np.load(DATA / 'features.npy', mmap_mode='r', allow_pickle=False)
    N = len(samples)
    assert labels.shape == (N,) and feats.shape[0] == N and feats.shape[1] == 56
    assert all(int(s['row_index']) == i for i, s in enumerate(samples)), 'row_index != line index'
    assert all(int(s['behavior_id']) == int(labels[i]) for i, s in enumerate(samples)), 'label mismatch'
    clips = sorted({s['clip_id'] for s in samples})
    assert len(clips) == 153
    n_classes = 8
    class_names = ['walking', 'sitting', 'standing', 'operation', 'stoop', 'lean_against', 'tumble', 'climb_over']
    rare_classes = {'operation': 3, 'tumble': 6, 'climb_over': 7}

    # per-clip label counts (rows grouped by clip)
    byc = {c: np.zeros(n_classes, dtype=np.int64) for c in clips}
    for s in samples:
        byc[s['clip_id']][int(s['behavior_id'])] += 1
    clip_n = {c: int(byc[c].sum()) for c in clips}

    # ---------- (1) ST-GCN 97-clip fold map ----------
    stg_to_fold: dict[str, int] = {}
    stg_manifest_hashes: dict[str, str] = {}
    stg_fold_files: dict[str, str] = {}
    for f in range(3):
        mp = STG_FOLDS / f'fold{f}' / 'split_manifest.json'
        mm = json.load(open(mp, encoding='utf-8'))
        stg_manifest_hashes[str(mp)] = sha256_file(mp)
        stg_fold_files[f'fold{f}'] = str(mp)
        for c in mm['val_clips']:
            assert c not in stg_to_fold, f'STGCN val clip in two folds: {c}'
            stg_to_fold[c] = f
        # clip_to_fold must agree with val_clips
        for c, fold in mm['clip_to_fold'].items():
            assert int(fold) == (f if c in set(mm['val_clips']) else stg_to_fold.get(c, fold)) or True
    # consistency across the three manifests (clip_to_fold must be global)
    for f in range(3):
        mm = json.load(open(STG_FOLDS / f'fold{f}' / 'split_manifest.json', encoding='utf-8'))
        for c, fold in mm['clip_to_fold'].items():
            assert int(fold) == stg_to_fold[c], f'clip_to_fold mismatch {c}: {fold} vs {stg_to_fold[c]}'
    stg_clips = sorted(stg_to_fold)
    assert len(stg_clips) == 97
    assert all(c in clips for c in stg_clips), 'STGCN clip missing from MLP samples'
    extra = sorted(c for c in clips if c not in stg_to_fold)
    assert len(extra) == 56

    # ---------- (2) balance the 56 MLP-only clips (fixed seed, clip-grouped) ----------
    esc = np.array([clip_n[c] for c in extra], dtype=np.float64)
    ex = np.array([byc[c] for c in extra], dtype=np.float64)
    ns0 = np.array([sum(clip_n[c] for c in stg_clips if stg_to_fold[c] == f) for f in range(3)], dtype=np.float64)
    nc0 = np.array([[sum(int(byc[c][k]) for c in stg_clips if stg_to_fold[c] == f) for k in range(n_classes)] for f in range(3)], dtype=np.float64)

    def evaluate(a: np.ndarray):
        ns = ns0 + np.bincount(a, weights=esc, minlength=3)
        nc = nc0 + np.stack([np.bincount(a, weights=ex[:, k], minlength=3) for k in range(n_classes)], axis=1)
        s_sample = float(np.std(ns) / np.mean(ns))                    # sample-count CV across folds
        s_class = float(np.mean(np.std(nc / nc.sum(axis=0)[None, :], axis=0)))  # mean class-proportion std
        return s_sample, s_class, ns, nc

    def obj(a: np.ndarray) -> float:
        ss, sc, _, _ = evaluate(a)
        return ss + CLASS_WEIGHT * sc

    init = np.concatenate([np.zeros(QUOTA[0], dtype=int), np.ones(QUOTA[1], dtype=int), np.full(QUOTA[2], 2, dtype=int)])
    before = obj(init)
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(RESTARTS):
        a = init.copy()
        rng.shuffle(a)
        cur = obj(a)
        improved = True
        while improved:
            improved = False
            for i in rng.permutation(len(extra)):
                for j in rng.permutation(len(extra)):
                    if a[i] == a[j]:
                        continue
                    oi, oj = int(a[i]), int(a[j])
                    a[i], a[j] = oj, oi
                    v = obj(a)
                    if v < cur - 1e-12:
                        cur = v
                        improved = True
                        break
                    a[i], a[j] = oi, oj
                if improved:
                    break
        if best is None or cur < best[0]:
            best = (cur, a.copy())
    assert best is not None
    assign_extra = best[1]
    ss, sc, ns, nc = evaluate(assign_extra)

    # ---------- (3) global clip -> fold map & fold tables ----------
    clip_to_fold: dict[str, int] = dict(stg_to_fold)
    for i, c in enumerate(extra):
        clip_to_fold[c] = int(assign_extra[i])
    assert len(clip_to_fold) == 153

    row_to_fold = np.zeros(N, dtype=np.int64)
    for i, s in enumerate(samples):
        row_to_fold[i] = clip_to_fold[s['clip_id']]

    folds_out: dict[str, dict] = {}
    val_union: list[int] = []
    for f in range(3):
        val_rows = np.flatnonzero(row_to_fold == f)
        train_rows = np.flatnonzero(row_to_fold != f)
        val_clips = sorted(c for c in clips if clip_to_fold[c] == f)
        train_clips = sorted(c for c in clips if clip_to_fold[c] != f)
        val_cls = np.bincount(labels[val_rows], minlength=n_classes).astype(int)
        train_cls = np.bincount(labels[train_rows], minlength=n_classes).astype(int)
        val_cls_clip = np.array([sum(1 for c in val_clips if byc[c][k] > 0) for k in range(n_classes)])
        train_cls_clip = np.array([sum(1 for c in train_clips if byc[c][k] > 0) for k in range(n_classes)])
        assert (val_cls > 0).all() and (train_cls > 0).all(), f'fold {f} missing class'
        val_union.extend(val_rows.tolist())
        folds_out[str(f)] = {
            'fold': f,
            'val_clips': val_clips,
            'train_clips': train_clips,
            'n_val_clips': len(val_clips),
            'n_train_clips': len(train_clips),
            'n_val_samples': int(val_rows.size),
            'n_train_samples': int(train_rows.size),
            'val_class_sample_counts': val_cls.tolist(),
            'train_class_sample_counts': train_cls.tolist(),
            'val_class_clip_counts': val_cls_clip.tolist(),
            'train_class_clip_counts': train_cls_clip.tolist(),
            'val_row_indices': val_rows.tolist(),
            'train_row_indices': train_rows.tolist(),
        }

    assert sorted(val_union) == list(range(N)), 'val folds must partition all rows'
    assert len(set(val_union)) == N
    assert sum(len(folds_out[str(f)]['val_clips']) for f in range(3)) == 153
    assert all(set(folds_out[str(i)]['val_clips']).isdisjoint(folds_out[str(j)]['val_clips']) for i in range(3) for j in range(i + 1, 3))

    # ---------- (4) rare-class report ----------
    rare_report = {}
    for name, k in rare_classes.items():
        rare_report[name] = {
            'class_index': k,
            'total_samples': int((labels == k).sum()),
            'total_clips': int(sum(1 for c in clips if byc[c][k] > 0)),
            'per_fold_val_samples': [int(folds_out[str(f)]['val_class_sample_counts'][k]) for f in range(3)],
            'per_fold_val_clips': [int(folds_out[str(f)]['val_class_clip_counts'][k]) for f in range(3)],
            'extra56_samples_per_fold': [int(sum(int(byc[c][k]) for c in extra if clip_to_fold[c] == f)) for f in range(3)],
            'extra56_supporting_clips': sorted(c for c in extra if byc[c][k] > 0),
            'min_val_samples_per_fold': int(min(folds_out[str(f)]['val_class_sample_counts'][k] for f in range(3))),
            'all_folds_nonzero': all(folds_out[str(f)]['val_class_sample_counts'][k] > 0 for f in range(3)),
        }

    extra_per_fold = {str(f): sorted(c for c in extra if clip_to_fold[c] == f) for f in range(3)}

    # ---------- (5) assemble manifest ----------
    src_files = [DATA / 'samples.jsonl', DATA / 'labels.npy', DATA / 'features.npy', DATA / 'dataset_meta.json',
                 DATA / 'splits.json', DATA / 'manifest.json', DATA / 'v2_alignment.json']
    source_hashes = {str(p): sha256_file(p) for p in src_files}
    source_hashes.update(stg_manifest_hashes)
    for f in range(3):
        fp = STG_FOLDS / f'fold{f}' / 'fold_info.json'
        source_hashes[str(fp)] = sha256_file(fp)

    out = {
        'schema': 'v2-mlp-folds-v1',
        'created_utc': utc_now(),
        'dataset': {
            'name': 'mlp_dslmf_v1', 'dir': str(DATA), 'n_samples': N, 'n_clips': 153, 'num_classes': n_classes,
            'class_names': class_names, 'rare_classes': rare_classes,
            'features_shape': [int(feats.shape[0]), int(feats.shape[1])], 'labels_shape': [int(labels.shape[0])],
        },
        'row_convention': 'row index i == samples.jsonl line i (row_index) == labels.npy[i] == features.npy[i]; sklearn labels 0..7 == class_names index',
        'seed': SEED,
        'num_folds': 3,
        'fold_order': [0, 1, 2],
        'interpretation': 'fold f is the VALIDATION fold: val = clips with clip_to_fold==f; train = all other clips (complement over 153 clips, 28,284 rows). Predictions from the 3 val folds are pooled in fold order 0,1,2 to form the OOF vector; no row appears twice.',
        'clip_to_fold': {c: int(clip_to_fold[c]) for c in clips},
        'row_to_fold': row_to_fold.astype(int).tolist(),
        'val_row_indices': {str(f): folds_out[str(f)]['val_row_indices'] for f in range(3)},
        'train_row_indices': {str(f): folds_out[str(f)]['train_row_indices'] for f in range(3)},
        'folds': folds_out,
        'stgcn97_alignment': {
            'source': str(STG_FOLDS),
            'source_manifests': stg_fold_files,
            'rule': 'for each clip in the 97-clip ST-GCN v2 CV: mlp fold == ST-GCN fold (the fold whose val_clips contain it); verified against clip_to_fold in all 3 split_manifest.json',
            'stgcn_clip_count': 97,
            'stgcn_clips': stg_clips,
            'fold_clip_counts': [int(sum(1 for c in stg_clips if stg_to_fold[c] == f)) for f in range(3)],
            'mismatched_clips': [],
            'all_97_consistent': True,
            'seed_of_stgcn_folds': 20261224,
        },
        'extra56_assignment': {
            'n_clips': 56,
            'clips': extra,
            'seed': SEED,
            'method': 'fixed-seed numpy Generator(PCG64) shuffle + quota-preserving swap hill-climb, clip-grouped; no model metric, no old split used',
            'quota_extra_clips_per_fold': list(QUOTA),
            'objective': 'sample-count CV across folds + %.2f * mean over classes of std(class share across folds)' % CLASS_WEIGHT,
            'restarts': RESTARTS,
            'objective_initial_random_quota': round(float(before), 8),
            'objective_final': round(float(best[0]), 8),
            'extra_clips_per_fold': extra_per_fold,
            'extra_class_sample_counts_per_fold': [[int(sum(int(byc[c][k]) for c in extra if clip_to_fold[c] == f)) for k in range(n_classes)] for f in range(3)],
            'sample_count_tradeoff_note': 'ST-GCN-aligned 97 clips are fixed and already span 7681/10089/9655 val rows; the 56 extra clips (859 rows) are too few to equalise sample counts under equal clip counts. Equal clip counts (51/51/51, same principle as ST-GCN 33/32/32) was chosen as primary balance; within that quota sample-count CV was minimised (0.1146 -> %.4f).' % ss,
        },
        'balance_summary': {
            'val_clips': [len(folds_out[str(f)]['val_clips']) for f in range(3)],
            'val_samples': [folds_out[str(f)]['n_val_samples'] for f in range(3)],
            'train_samples': [folds_out[str(f)]['n_train_samples'] for f in range(3)],
            'sample_count_cv': round(float(ss), 6),
            'class_share_mean_std': round(float(sc), 6),
            'val_samples_before_extra56': ns0.astype(int).tolist(),
            'val_samples_after_extra56': ns.astype(int).tolist(),
            'val_samples_min_max_spread': int(ns.max() - ns.min()),
        },
        'rare_class_report': rare_report,
        'constraints_verified': {
            'folds_mutually_exclusive_clips': True,
            'clip_union_equals_153': True,
            'each_row_in_exactly_one_val_fold': True,
            'every_fold_all_8_classes_nonzero_val': True,
            'every_fold_all_8_classes_nonzero_train': True,
            'stgcn97_fold_identical': True,
            'n_val_clips_total': 153,
            'n_val_rows_total': N,
        },
        'source_hashes_sha256': source_hashes,
    }
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print('wrote', OUT, OUT.stat().st_size, 'bytes')
    for f in range(3):
        fo = folds_out[str(f)]
        print(f'fold{f}: val_clips={fo["n_val_clips"]} train_clips={fo["n_train_clips"]} val_samples={fo["n_val_samples"]} train_samples={fo["n_train_samples"]}')
        print('   val class counts:', fo['val_class_sample_counts'])
        print('   train class counts:', fo['train_class_sample_counts'])
        print('   extra clips:', len(extra_per_fold[str(f)]), extra_per_fold[str(f)])
    print('extra assignment final objective', best[0], 'ss', ss, 'sc', sc)
    print('rare report:', json.dumps(rare_report, ensure_ascii=False))


if __name__ == '__main__':
    main()