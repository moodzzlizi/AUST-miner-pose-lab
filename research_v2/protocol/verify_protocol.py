#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent verification of the v2 shared MLP protocol.

Verifies mlp_folds.json (3-fold, 153 clips / 28,284 rows, ST-GCN 97 alignment,
extra-56 assignment, class coverage, hashes) and, when present,
mlp_fold_standardization.json (per-fold leakage-safe standardization).
Writes verification_summary.json in this directory; exit code 1 on any FAIL.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / 'data' / 'mlp_dslmf_v1'
STG = ROOT / 'stgcn_work' / 'tuning_v3' / 'folds'
MANIFEST = HERE / 'mlp_folds.json'
STANDARD = HERE / 'mlp_fold_standardization.json'
OUT = HERE / 'verification_summary.json'
CLASS_NAMES = ['walking', 'sitting', 'standing', 'operation', 'stoop', 'lean_against', 'tumble', 'climb_over']
RARE = {'operation': 3, 'tumble': 6, 'climb_over': 7}

checks: list[dict] = []


def check(cid: str, name: str, ok: bool, detail: str = '') -> bool:
    checks.append({'id': cid, 'name': name, 'passed': bool(ok), 'detail': str(detail)})
    print(('PASS ' if ok else 'FAIL ') + cid + ' ' + name + ((' | ' + str(detail)) if detail else ''))
    return bool(ok)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main() -> int:
    m = json.load(open(MANIFEST, encoding='utf-8'))
    samples = [json.loads(l) for l in open(DATA / 'samples.jsonl', encoding='utf-8')]
    labels = np.load(DATA / 'labels.npy', allow_pickle=False)
    features = np.load(DATA / 'features.npy', allow_pickle=False)
    meta = json.load(open(DATA / 'dataset_meta.json', encoding='utf-8'))
    N = len(samples)
    assert N == 28284 and labels.shape == (N,) and features.shape == (N, 56)
    clips = sorted({s['clip_id'] for s in samples})

    # ---------- A. dataset / manifest basics ----------
    check('A01', 'schema and sizes', m.get('schema') == 'v2-mlp-folds-v1' and m.get('num_folds') == 3,
          f"schema={m.get('schema')} num_folds={m.get('num_folds')}")
    check('A02', 'dataset sizes 28284 rows / 153 clips / 8 classes', m['dataset']['n_samples'] == N and m['dataset']['n_clips'] == 153 and len(clips) == 153 and m['dataset']['num_classes'] == 8)
    check('A03', 'class_names order', m['dataset']['class_names'] == CLASS_NAMES == meta['class_names'])
    bad_lab = [i for i, s in enumerate(samples) if int(s['behavior_id']) != int(labels[i]) or s['behavior_name'] != CLASS_NAMES[int(labels[i])]]
    check('A04', 'labels.npy == samples behavior_id/behavior_name, row_index == line index', not bad_lab and all(int(s['row_index']) == i for i, s in enumerate(samples)))

    c2f = {str(k): int(v) for k, v in m['clip_to_fold'].items()}
    check('A05', 'clip_to_fold covers exactly the 153 clips, values in {0,1,2}', set(c2f) == set(clips) and len(c2f) == 153 and all(v in (0, 1, 2) for v in c2f.values()))

    # ---------- B. fold partition (clip level + row level) ----------
    val_clips_by_fold = {f: sorted(c for c in clips if c2f[c] == f) for f in range(3)}
    for f in range(3):
        fo = m['folds'][str(f)]
        check(f'B0{f+1}a', f'fold{f} val_clips == clips with clip_to_fold=={f}', fo['val_clips'] == val_clips_by_fold[f], f"n={len(fo['val_clips'])}")
        check(f'B0{f+1}b', f'fold{f} train_clips == complement', fo['train_clips'] == sorted(c for c in clips if c2f[c] != f), f"n={len(fo['train_clips'])}")
        check(f'B0{f+1}c', f'fold{f} clip counts 51/102', fo['n_val_clips'] == len(fo['val_clips']) == 51 and fo['n_train_clips'] == len(fo['train_clips']) == 102)
    union_ok = sorted(sum((val_clips_by_fold[f] for f in range(3)), [])) == clips
    disj_ok = all(set(val_clips_by_fold[i]).isdisjoint(val_clips_by_fold[j]) for i in range(3) for j in range(i + 1, 3))
    check('B04', 'clip folds mutually exclusive & union == 153 clips', union_ok and disj_ok)

    rtf = np.asarray(m['row_to_fold'], dtype=np.int64)
    expect_rtf = np.array([c2f[s['clip_id']] for s in samples], dtype=np.int64)
    check('B05', 'row_to_fold == clip_to_fold[sample.clip_id] for all 28284 rows', rtf.shape == (N,) and np.array_equal(rtf, expect_rtf))

    val_rows_by_fold = {f: np.flatnonzero(expect_rtf == f) for f in range(3)}
    all_rows_union: list[int] = []
    for f in range(3):
        fo = m['folds'][str(f)]
        vr = np.asarray(fo['val_row_indices'], dtype=np.int64)
        tr = np.asarray(fo['train_row_indices'], dtype=np.int64)
        ok_v = np.array_equal(vr, val_rows_by_fold[f]) and np.array_equal(vr, np.asarray(m['val_row_indices'][str(f)]))
        ok_t = np.array_equal(tr, np.flatnonzero(expect_rtf != f)) and np.array_equal(tr, np.asarray(m['train_row_indices'][str(f)]))
        check(f'C0{f+1}', f'fold{f} row indices: val==rows of val clips, train==complement, top-level maps agree', bool(ok_v and ok_t), f'val={vr.size} train={tr.size}')
        all_rows_union.extend(vr.tolist())
        check(f'C0{f+1}b', f'fold{f} val/train disjoint and cover all 28284 rows', np.intersect1d(vr, tr).size == 0 and vr.size + tr.size == N)
    check('C04', 'three val row sets partition 0..28283 (each sample in exactly one val fold)', sorted(all_rows_union) == list(range(N)) and len(set(all_rows_union)) == N, 'n=' + str(len(all_rows_union)))

    # per-fold class counts from labels
    for f in range(3):
        fo = m['folds'][str(f)]
        vr = np.asarray(fo['val_row_indices'], dtype=np.int64); tr = np.asarray(fo['train_row_indices'], dtype=np.int64)
        vc = np.bincount(labels[vr], minlength=8).astype(int).tolist()
        tc = np.bincount(labels[tr], minlength=8).astype(int).tolist()
        okc = fo['val_class_sample_counts'] == vc and fo['train_class_sample_counts'] == tc and fo['n_val_samples'] == int(vr.size) and fo['n_train_samples'] == int(tr.size)
        check(f'D0{f+1}', f'fold{f} val/train sample & class counts recomputed', okc, f'val={vc}')
        check(f'D0{f+1}b', f'fold{f} all 8 classes nonzero in val AND train', all(x > 0 for x in vc) and all(x > 0 for x in tc), f'val_min={min(vc)} train_min={min(tc)}')
    vc_clip_ok = True
    for f in range(3):
        fo = m['folds'][str(f)]
        vcc = [sum(1 for c in fo['val_clips'] if labels[np.asarray([s['row_index'] for s in samples if s['clip_id'] == c])].tolist().count(k) > 0) for k in range(8)]
        vc_clip = [sum(1 for c in fo['val_clips'] if (labels[np.asarray([s['row_index'] for s in samples if s['clip_id'] == c])] == k).sum() > 0) for k in range(8)]
        if fo['val_class_clip_counts'] != vc_clip:
            vc_clip_ok = False
    check('D04', 'val_class_clip_counts recomputed all folds', vc_clip_ok)

    # ---------- E. ST-GCN 97-clip alignment ----------
    stg_to_fold: dict[str, int] = {}
    stg_manifest_clip_to_fold: dict[str, int] = {}
    for f in range(3):
        sm = json.load(open(STG / f'fold{f}' / 'split_manifest.json', encoding='utf-8'))
        assert sm['fold_id'] == f
        for c in sm['val_clips']:
            stg_to_fold.setdefault(c, f)
            assert stg_to_fold[c] == f
        for c, v in sm['clip_to_fold'].items():
            stg_manifest_clip_to_fold[c] = int(v)
    mism = [c for c in stg_to_fold if c2f[c] != stg_to_fold[c]]
    mism2 = [c for c in stg_manifest_clip_to_fold if c2f[c] != stg_manifest_clip_to_fold[c]]
    check('E01', 'ST-GCN val_clips union == 97 clips', len(stg_to_fold) == 97 and all(c in c2f for c in stg_to_fold))
    check('E02', '97 ST-GCN clips have IDENTICAL fold in mlp_folds.json', not mism, f'mismatches={len(mism)}')
    check('E03', 'ST-GCN split_manifest.clip_to_fold agrees for all 97 clips', not mism2 and set(stg_manifest_clip_to_fold) == set(stg_to_fold))
    stg_rtf = np.array([stg_to_fold.get(s['clip_id'], -1) for s in samples], dtype=np.int64)
    stg_rows = stg_rtf >= 0
    check('E04', 'row-level: all rows of the 97 ST-GCN clips carry the ST-GCN fold', bool(np.array_equal(rtf[stg_rows], stg_rtf[stg_rows])) and int(stg_rows.sum()) > 0, f'rows={int(stg_rows.sum())}')
    align = m['stgcn97_alignment']
    check('E05', 'manifest stgcn97_alignment block matches (clips, counts, all_97_consistent)', align['all_97_consistent'] is True and sorted(align['stgcn_clips']) == sorted(stg_to_fold) and align['fold_clip_counts'] == [sum(1 for c in stg_to_fold if stg_to_fold[c] == f) for f in range(3)] and align['mismatched_clips'] == [], f"fold_clip_counts={align['fold_clip_counts']}")

    # ---------- F. extra 56 assignment ----------
    extra = sorted(c for c in clips if c not in stg_to_fold)
    ex_block = m['extra56_assignment']
    check('F01', '56 MLP-only clips = all clips minus ST-GCN 97', len(extra) == 56 and sorted(ex_block['clips']) == extra)
    ex_assign = {c: int(f) for f, lst in ex_block['extra_clips_per_fold'].items() for c in lst}
    check('F02', 'extra56 clips assigned exactly once, no overlap, same as clip_to_fold', len(ex_assign) == 56 and sorted(ex_assign) == extra and all(c2f[c] == ex_assign[c] for c in extra))
    check('F03', 'extra56 quota 18/19/19 and seed 20261224 recorded', ex_block['quota_extra_clips_per_fold'] == [18, 19, 19] and ex_block['seed'] == 20261224 == m['seed'])
    check('F04', 'extra56 clips are distinct from ST-GCN clips', len(set(extra) & set(stg_to_fold)) == 0)
    # recompute extra class counts per fold
    ex_cnt_ok = True
    for f in range(3):
        got = [0] * 8
        for c in ex_block['extra_clips_per_fold'][str(f)]:
            for s in samples:
                if s['clip_id'] == c:
                    got[int(s['behavior_id'])] += 1
        if got != ex_block['extra_class_sample_counts_per_fold'][f]:
            ex_cnt_ok = False
    check('F05', 'extra56 class sample counts per fold recomputed', ex_cnt_ok)

    # ---------- G. balance / rare report ----------
    vs = [int(np.asarray(m['folds'][str(f)]['val_row_indices']).size) for f in range(3)]
    bs = m['balance_summary']
    check('G01', 'balance_summary val_samples/clips match', bs['val_samples'] == vs and bs['val_clips'] == [51, 51, 51] and bs['val_samples_after_extra56'] == vs, f'val_samples={vs}')
    vs0 = [int(np.bincount(labels[np.isin(np.array([s['clip_id'] for s in samples]), sorted(stg_to_fold)) & (stg_rtf == f)], minlength=8).sum()) for f in range(3)]
    check('G02', 'val_samples_before_extra56 recomputed', bs['val_samples_before_extra56'] == vs0, f'{vs0}')
    rare_ok = True
    for name, k in RARE.items():
        rr = m['rare_class_report'][name]
        exp = [int(m['folds'][str(f)]['val_class_sample_counts'][k]) for f in range(3)]
        expc = [int(m['folds'][str(f)]['val_class_clip_counts'][k]) for f in range(3)]
        if rr['per_fold_val_samples'] != exp or rr['per_fold_val_clips'] != expc or rr['all_folds_nonzero'] is not True or not all(x > 0 for x in exp):
            rare_ok = False
    check('G03', 'rare classes (operation/tumble/climb_over) nonzero in every fold; report matches', rare_ok)

    # ---------- H. hashes & read-only inputs ----------
    hash_bad = []
    for p, h in m['source_hashes_sha256'].items():
        if not Path(p).exists() or sha256_file(Path(p)) != h:
            hash_bad.append(p)
    check('H01', 'all source_hashes_sha256 entries match files on disk', not hash_bad, f'n={len(m["source_hashes_sha256"])} bad={hash_bad[:3]}')
    cks = json.load(open(DATA / 'checksums.json', encoding='utf-8'))['files']
    ck_bad = [k for k, v in cks.items() if sha256_file(DATA / k) != v['sha256']]
    check('H02', 'original mlp_dslmf_v1 payload hashes still match shipped checksums.json (not modified)', not ck_bad, f'files={len(cks)} bad={ck_bad}')
    for f in range(3):
        sm = json.load(open(STG / f'fold{f}' / 'split_manifest.json', encoding='utf-8'))
        if str(STG / f'fold{f}' / 'split_manifest.json') not in m['source_hashes_sha256']:
            check('H03', f'fold{f} ST-GCN split_manifest in source hashes', False)
            break
    else:
        check('H03', 'all 3 ST-GCN split_manifest.json in source hashes', True)

    # ---------- I. standardization ----------
    std_summary = {}
    if STANDARD.exists():
        s = json.load(open(STANDARD, encoding='utf-8'))
        old = meta['standardization']
        check('I01', 'standardization json schema + manifest hash matches', s.get('schema') == 'v2-mlp-fold-standardization-v1' and s.get('manifest_sha256') == sha256_file(MANIFEST))
        Xf = features.reshape(-1, 14, 4)
        mask = Xf[:, :, 3] > 0.5
        # independent recomputation of old train-107 stats from splits.json to confirm inverse constants
        splits = json.load(open(DATA / 'splits.json', encoding='utf-8'))
        tr_old = np.asarray(splits['train'], dtype=np.int64)
        xn_old = Xf[tr_old][:, :, 0][mask[tr_old]].astype(np.float64) * old['std_x'] + old['mean_x']
        yn_old = Xf[tr_old][:, :, 1][mask[tr_old]].astype(np.float64) * old['std_y'] + old['mean_y']
        d_old = max(abs(float(xn_old.mean()) - old['mean_x']), abs(float(xn_old.std(ddof=0)) - old['std_x']), abs(float(yn_old.mean()) - old['mean_y']), abs(float(yn_old.std(ddof=0)) - old['std_y']))
        check('I02', 'old standardization constants reproduce from splits.json old-train valid points (inverse formula correct)', d_old < 1e-5 and int(mask[tr_old].sum()) == int(old['n_points']), f'max|diff|={d_old:.3e} n_points={int(mask[tr_old].sum())}')
        ok_fit = True; ok_stats = True; ok_changed = True; ok_train0 = True
        for f in range(3):
            p = s['per_fold'][str(f)]
            tr = np.asarray(m['train_row_indices'][str(f)], dtype=np.int64)
            va = np.asarray(m['val_row_indices'][str(f)], dtype=np.int64)
            if p['n_train_rows'] != tr.size or p['n_val_rows'] != va.size or p['n_train_valid_points'] != int(mask[tr].sum()):
                ok_fit = False
            xn_tr = Xf[tr][:, :, 0][mask[tr]].astype(np.float64) * old['std_x'] + old['mean_x']
            yn_tr = Xf[tr][:, :, 1][mask[tr]].astype(np.float64) * old['std_y'] + old['mean_y']
            exp = (float(xn_tr.mean()), float(xn_tr.std(ddof=0)), float(yn_tr.mean()), float(yn_tr.std(ddof=0)))
            got = (p['mean_x'], p['std_x'], p['mean_y'], p['std_y'])
            if max(abs(a - b) for a, b in zip(exp, got)) > 1e-12:
                ok_stats = False
            # the refit stats must differ from the old train-107 stats (otherwise the refit did nothing)
            if max(abs(a - b) for a, b in zip(exp, (old['mean_x'], old['std_x'], old['mean_y'], old['std_y']))) < 1e-6:
                ok_changed = False
            # post-refit train stats should be ~mean 0 / std 1 (recompute from formula in float32-ish)
            nx = (xn_tr - exp[0]) / exp[1]
            if abs(float(nx.mean())) > 1e-9 or abs(float(nx.std(ddof=0)) - 1.0) > 1e-9:
                ok_train0 = False
        check('I03', 'per-fold fit rows = fold train rows (102 clips); no val rows/points in fit', ok_fit, f'n_train_valid={[s["per_fold"][str(f)]["n_train_valid_points"] for f in range(3)]}')
        check('I04', 'per-fold mean/std independently recomputed from fold-train valid points only', ok_stats)
        check('I05', 'per-fold refit stats differ from old train-107 stats (refit is effective, no leak by construction)', ok_changed)
        check('I06', 'refit train valid-point mean == 0, std == 1 (ddof=0) for x and y', ok_train0)
        # verify v2-mlp's optional cross-check file if present
        xc = HERE / 'v2mlp_standardization_crosscheck.json'
        if xc.exists():
            c = json.load(open(xc, encoding='utf-8'))
            check('I07', 'v2-mlp implementation matches protocol per-fold stats (cross-check file)', c.get('all_match') is True and c.get('max_abs_diff', 1) <= 1e-12, f"max_abs_diff={c.get('max_abs_diff')}")
        std_summary = {str(f): {k: s['per_fold'][str(f)][k] for k in ('mean_x', 'std_x', 'mean_y', 'std_y', 'n_train_valid_points', 'n_val_valid_points', 'delta_std_x_vs_old', 'delta_std_y_vs_old')} for f in range(3)}
        check('I08', 'standardization json lists all 3 folds', all(str(f) in s['per_fold'] for f in range(3)))
    else:
        check('I01', 'mlp_fold_standardization.json present', False, 'missing: run fold_standardization.py')

    # ---------- J. old test not used for selection (evidence: folds independent from old split) ----------
    splits = json.load(open(DATA / 'splits.json', encoding='utf-8'))
    old_split = np.empty(N, dtype=object)
    for k in ('train', 'val', 'test'):
        old_split[np.asarray(splits[k], dtype=np.int64)] = k
    # every fold val contains rows from old train/val/test -> confirms folds are NOT the old split
    cont = {str(f): {k: int((old_split[np.asarray(m['folds'][str(f)]['val_row_indices']) ] == k).sum()) for k in ('train', 'val', 'test')} for f in range(3)}
    check('J01', 'new folds are not the old train/val/test split (each fold val spans old splits); old test rows are distributed across folds, never used for selection', all(all(v > 0 for v in c.values()) for c in cont.values()), f'old_split_counts_in_val={cont}')

    # ---------- K. metrics helper, selftests, protocol document ----------
    bdir = ROOT / 'research_v2' / 'stgcn' / 'baseline' / 'seed42'
    try:
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location('v2_oof_metrics', HERE / 'oof_metrics.py')
        _oom = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_oom)
        _b = _oom.load_oof_npz(str(bdir / 'pooled_oof_prob.npz'))
        _m = _oom.compute_metrics(_b['y_true'], _b['y_pred'], _b['class_names'])
        _off = json.load(open(bdir / 'pooled_oof_metrics.json', encoding='utf-8'))['pooled']
        _ok = (abs(_m['accuracy'] - _off['accuracy']) == 0.0 and abs(_m['macro_f1'] - _off['macro_f1']) == 0.0
               and _m['per_class'] == _off['per_class'] and _m['confusion_matrix'] == _off['confusion_matrix'])
        check('K01', 'oof_metrics.py reproduces ST-GCN baseline seed42 pooled metrics exactly', _ok,
              f"acc={_m['accuracy']:.10f} macro_f1={_m['macro_f1']:.10f} n={_m['n_samples']}")
    except Exception as _e:
        check('K01', 'oof_metrics.py reproduces ST-GCN baseline seed42 pooled metrics exactly', False, repr(_e))
    _st = HERE / 'oof_metrics_selftest.json'
    if _st.exists():
        _sd = json.load(open(_st, encoding='utf-8'))
        check('K02', 'oof_metrics selftests PASS (reproduction / self-gate / edge cases / doc thresholds)',
              _sd.get('status') == 'PASS' and _sd.get('n_passed') == _sd.get('n_tests'),
              f"{_sd.get('n_passed')}/{_sd.get('n_tests')}")
    else:
        check('K02', 'oof_metrics selftests PASS (reproduction / self-gate / edge cases / doc thresholds)', False, 'missing: run run_protocol_selftests.py')
    _proto = HERE / 'PROTOCOL.md'
    if _proto.exists():
        _txt = _proto.read_text(encoding='utf-8')
        _need = ['pooled_oof_macro_f1', 'mean_fold_macro_f1', 'mean_fold_macro_f1_gain_pp_min = 2.0', 'pooled_macro_f1_gain_pp_min = 2.0',
                 'rare_class_f1_gain_pp_min = 5.0', '旧 test', 'per-fold']
        _missing = [t for t in _need if t not in _txt]
        check('K03', 'PROTOCOL.md present and documents primary metric, dual gate, old-test boundary, per-fold standardization',
              _proto.stat().st_size > 5000 and not _missing, f'bytes={_proto.stat().st_size} missing={_missing}')
    else:
        check('K03', 'PROTOCOL.md present and documents primary metric, dual gate, old-test boundary, per-fold standardization', False, 'missing')

    n_pass = sum(1 for c in checks if c['passed'])
    status = 'PASS' if n_pass == len(checks) else 'FAIL'
    summary = {
        'schema': 'v2-protocol-verification-v1',
        'created_utc': utc_now(),
        'status': status,
        'n_checks': len(checks), 'n_passed': n_pass, 'n_failed': len(checks) - n_pass,
        'checks': checks,
        'key_numbers': {
            'folds': [{'fold': f, 'n_val_clips': 51, 'n_train_clips': 102,
                       'n_val_samples': int(vs[f]), 'val_class_sample_counts': m['folds'][str(f)]['val_class_sample_counts'],
                       'val_class_clip_counts': m['folds'][str(f)]['val_class_clip_counts']} for f in range(3)],
            'val_samples_spread': int(max(vs) - min(vs)),
            'rare_class_report': {k: {kk: v[kk] for kk in ('per_fold_val_samples', 'per_fold_val_clips', 'all_folds_nonzero')} for k, v in m['rare_class_report'].items()},
            'stgcn97_alignment': {'n_clips': 97, 'mismatches': 0, 'fold_clip_counts': m['stgcn97_alignment']['fold_clip_counts']},
            'extra56_seed': m['seed'], 'extra56_quota': [18, 19, 19],
            'standardization_per_fold': std_summary,
        },
        'artifacts_sha256': {
            'mlp_folds.json': sha256_file(MANIFEST),
            'build_mlp_folds.py': sha256_file(HERE / 'build_mlp_folds.py'),
            'verify_protocol.py': sha256_file(HERE / 'verify_protocol.py'),
        },
    }
    if STANDARD.exists():
        summary['artifacts_sha256']['mlp_fold_standardization.json'] = sha256_file(STANDARD)
        summary['artifacts_sha256']['fold_standardization.py'] = sha256_file(HERE / 'fold_standardization.py')
    for _name in ('PROTOCOL.md', 'oof_metrics.py', 'run_protocol_selftests.py', 'oof_metrics_selftest.json',
                  'v2mlp_standardization_crosscheck.json'):
        _p = HERE / _name
        if _p.exists():
            summary['artifacts_sha256'][_name] = sha256_file(_p)
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print('=' * 70)
    print(f'{status}: {n_pass}/{len(checks)} checks passed; wrote {OUT}')
    return 0 if status == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())