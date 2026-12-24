#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent verification for v2-protocol task-18 postprocessing analysis.

Recomputes the fusion grids, leave-one-fold-out meta-selection, threshold scan and
fold0 TTA probe from source OOF NPZ files using protocol oof_metrics (not by
importing analyze_fusion / threshold_postprocess), compares every reported number
with the JSON artifacts, and verifies manifest hashes.

Run:  python verify_task18.py [--write-manifest]
Writes: verification_summary.json (and, with --write-manifest, manifest_sha256.json)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent
ROOT = RES.parent
PROTO = RES / 'protocol'
sys.path.insert(0, str(PROTO))
import oof_metrics as om

CLASS_NAMES = list(om.CLASS_NAMES)
RARE = list(om.RARE_CLASSES)
MLP_CONFIGS = ['baseline', 'alpha0.50', 'alpha0.75', 'alpha1.00']
STGCN_CONFIGS = ['baseline', 'alpha0.50', 'alpha0.75', 'alpha1.00']
PAIRS = ['alpha0.50', 'alpha0.75', 'alpha1.00']
METHODS = ['prob', 'logprob', 'rawlogit']
METHOD_ORDER = {m: i for i, m in enumerate(METHODS)}
W_GRID = [round(0.05 * i, 2) for i in range(21)]
GAMMAS = [round(-1.0 + 0.05 * i, 2) for i in range(41)]
GAMMAS_FUSED = [round(-0.5 + 0.05 * i, 2) for i in range(15)]
SEED = 42
EXCLUDE_NAMES = {'manifest_sha256.json', 'verification_summary.json'}
EXPECTED_GATE = {
    'mean_fold_macro_f1_gain_pp_min': 2.0,
    'pooled_macro_f1_gain_pp_min': 2.0,
    'folds_improved_min': 2,
    'accuracy_drop_pp_max': 1.0,
    'rare_class_f1_gain_pp_min': 5.0,
}

CHECKS = []
KEY = {}
T0 = time.perf_counter()


def utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError('not JSON serializable: ' + type(o).__name__)


def dump_json(obj, path):
    text = json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + chr(10)
    Path(path).write_text(text, encoding='utf-8')


def check(cid, category, name, passed, detail=''):
    passed = bool(passed)
    d = str(detail)
    if len(d) > 1800:
        d = d[:1800] + '... [truncated]'
    rec = {'id': cid, 'category': category, 'name': name, 'passed': passed, 'detail': d}
    CHECKS.append(rec)
    print(('PASS' if passed else 'FAIL'), cid, '|', name, ('| ' + d if d else ''), flush=True)
    return passed


def _is_num(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def compare_obj(expected, actual, atol=1e-7, max_mismatch=10):
    """Recursively compare JSON-like values. Returns (mismatch list, max abs numeric diff)."""
    mism = []
    stats = {'max': 0.0, 'n_num': 0}

    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                extra = sorted(set(x) - set(y))
                missing = sorted(set(y) - set(x))
                if len(mism) < max_mismatch:
                    mism.append(f'{p}: keys differ extra={extra[:8]} missing={missing[:8]}')
                return
            for k in x:
                walk(x[k], y[k], p + '.' + str(k))
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y):
                if len(mism) < max_mismatch:
                    mism.append(f'{p}: lengths {len(x)} != {len(y)}')
                return
            for i, (a, b) in enumerate(zip(x, y)):
                walk(a, b, p + '[' + str(i) + ']')
        elif _is_num(x) and _is_num(y):
            stats['n_num'] += 1
            xf = float(x); yf = float(y)
            if math.isnan(xf) or math.isnan(yf):
                if not (math.isnan(xf) and math.isnan(yf)):
                    if len(mism) < max_mismatch:
                        mism.append(f'{p}: NaN mismatch {x!r}!={y!r}')
                return
            d = abs(xf - yf)
            if d > stats['max']:
                stats['max'] = d
            if d > atol + 1e-12 * abs(yf):
                if len(mism) < max_mismatch:
                    mism.append(f'{p}: expected {x!r} actual {y!r} absdiff {d:.6g}')
        else:
            if isinstance(x, (bool, np.bool_)) or isinstance(y, (bool, np.bool_)):
                same = bool(x) == bool(y)
            else:
                same = x == y
            if not same and len(mism) < max_mismatch:
                mism.append(f'{p}: expected {x!r} actual {y!r}')

    walk(expected, actual, '$')
    return mism, stats['max']


def chk_obj(cid, category, name, expected, actual, atol=1e-7):
    mism, md = compare_obj(expected, actual, atol=atol)
    ok = len(mism) == 0
    detail = f'max_abs_diff={md:.3g}' + ('' if ok else ' | ' + ' ; '.join(mism[:6]))
    check(cid, category, name, ok, detail)
    return ok


def pct(x):
    return float(x) * 100.0


def compact_summary(s):
    return {
        'n_samples': int(s['n_samples']),
        'accuracy_pct': pct(s['pooled']['accuracy']),
        'macro_f1_pct': pct(s['pooled']['macro_f1']),
        'macro_precision_pct': pct(s['pooled']['macro_precision']),
        'macro_recall_pct': pct(s['pooled']['macro_recall']),
        'per_class': [
            {'class_name': c['class_name'], 'f1_pct': pct(c['f1']), 'recall_pct': pct(c['recall']),
             'precision_pct': pct(c['precision']), 'support': int(c['support'])} for c in s['pooled']['per_class']
        ],
        'per_fold': {str(k): {'n_samples': int(v['n_samples']), 'accuracy_pct': pct(v['accuracy']), 'macro_f1_pct': pct(v['macro_f1'])}
                     for k, v in s['per_fold'].items()},
        'mean_fold_macro_f1_pct': pct(s['mean_fold_macro_f1']),
        'sd_fold_macro_f1_pp': pct(s['sd_fold_macro_f1']),
        'mean_fold_accuracy_pct': pct(s['mean_fold_accuracy']),
    }


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def input_relpaths():
    r = ['research_v2/protocol/PROTOCOL.md', 'research_v2/protocol/oof_metrics.py', 'research_v2/protocol/mlp_folds.json']
    r += [f'research_v2/mlp/oof/{c}_seed42.npz' for c in MLP_CONFIGS]
    r += [f'research_v2/stgcn/baseline/seed42/fold{f}/oof_prob.npz' for f in (0, 1, 2)]
    r += ['research_v2/stgcn/baseline/seed42/pooled_oof_prob.npz']
    for c in PAIRS:
        r += [f'research_v2/stgcn/runs/seed42/{c}/fold{f}/oof_prob.npz' for f in (0, 1, 2)]
        r += [f'research_v2/stgcn/runs/seed42/{c}/pooled_oof_prob.npz']
    return r


def artifact_relpaths():
    files = sorted([p for p in HERE.iterdir() if p.is_file() and p.name not in EXCLUDE_NAMES], key=lambda p: p.name)
    return files


def build_manifest():
    files = artifact_relpaths()
    bad = [p.name for p in files if p.name.startswith('_') or p.suffix in ('.pyc', '.pyo')]
    if bad:
        raise RuntimeError('temporary/bytecode files present: ' + repr(bad))
    subdirs = [p.name for p in HERE.iterdir() if p.is_dir()]
    if subdirs:
        raise RuntimeError('unexpected subdirectories in postprocess: ' + repr(subdirs))
    arts = {'research_v2/postprocess/' + p.name: sha256(p) for p in files}
    ins = {rel: sha256(ROOT / rel) for rel in input_relpaths()}
    man = {
        'schema': 'v2-postprocess-manifest-sha256-v1',
        'generated_utc': utc_now(),
        'root': ROOT.as_posix(),
        'note': 'Artifacts are all final files in research_v2/postprocess (excluding this manifest and verification_summary.json, which is written after the manifest). Inputs are frozen protocol files, seed42 MLP OOFs and seed42 STGCN OOFs used by the analysis. TTA checkpoint identities are recorded in tta_probe.json.',
        'inputs_sha256': ins,
        'artifacts_sha256': arts,
    }
    dump_json(man, HERE / 'manifest_sha256.json')
    print('wrote manifest_sha256.json: %d inputs, %d artifacts' % (len(ins), len(arts)), flush=True)
    return man


def verify_manifest():
    mpath = HERE / 'manifest_sha256.json'
    check('MAN-01', 'manifest', 'manifest_sha256.json exists', mpath.is_file(), str(mpath))
    if not mpath.is_file():
        return None
    man = json.loads(mpath.read_text(encoding='utf-8'))
    meta_ok = (man.get('schema') == 'v2-postprocess-manifest-sha256-v1' and man.get('root') == ROOT.as_posix())
    check('MAN-02', 'manifest', 'manifest schema/root metadata', meta_ok, f"schema={man.get('schema')} root={man.get('root')}")
    files = artifact_relpaths()
    actual_art = {'research_v2/postprocess/' + p.name for p in files}
    listed_art = set(man.get('artifacts_sha256', {}))
    check('MAN-03', 'manifest', 'artifact set equals final postprocess files (excluding manifest+verification summary)', actual_art == listed_art and len(files) == len(listed_art), f'actual={len(actual_art)} listed={len(listed_art)} missing_from_manifest={sorted(actual_art-listed_art)[:5]} extra={sorted(listed_art-actual_art)[:5]}')
    bad_sha = []
    for rel, exp in man.get('artifacts_sha256', {}).items():
        p = ROOT / rel
        if not p.is_file():
            bad_sha.append(rel + ':missing')
        elif sha256(p) != exp:
            bad_sha.append(rel + ':hash')
    check('MAN-04', 'manifest', 'every artifact sha256 matches manifest', len(bad_sha) == 0, f'n_artifacts={len(man.get("artifacts_sha256", {}))} bad={bad_sha[:5]}')
    expected_ins = set(input_relpaths())
    listed_ins = set(man.get('inputs_sha256', {}))
    check('MAN-05', 'manifest', 'input set equals frozen protocol/OOF inputs', expected_ins == listed_ins and len(expected_ins) == len(listed_ins), f'expected={len(expected_ins)} listed={len(listed_ins)} missing={sorted(expected_ins-listed_ins)[:5]} extra={sorted(listed_ins-expected_ins)[:5]}')
    bad_ins = []
    for rel, exp in man.get('inputs_sha256', {}).items():
        p = ROOT / rel
        if not p.is_file():
            bad_ins.append(rel + ':missing')
        elif sha256(p) != exp:
            bad_ins.append(rel + ':hash')
    check('MAN-06', 'manifest', 'every input sha256 matches manifest', len(bad_ins) == 0, f'n_inputs={len(man.get("inputs_sha256", {}))} bad={bad_ins[:5]}')
    anchor_path = PROTO / 'verification_summary.json'
    anchor = json.loads(anchor_path.read_text(encoding='utf-8')) if anchor_path.is_file() else {}
    ah = anchor.get('artifacts_sha256', {})
    anchor_bad = []
    for nm in ('PROTOCOL.md', 'oof_metrics.py', 'mlp_folds.json'):
        p = PROTO / nm
        if p.is_file() and ah.get(nm) == sha256(p) and man.get('inputs_sha256', {}).get('research_v2/protocol/' + nm) == sha256(p):
            pass
        else:
            anchor_bad.append(nm)
    check('MAN-07', 'manifest', 'protocol anchor hashes match frozen task-8 verification_summary', len(anchor_bad) == 0 and len(ah) > 0, f'anchor_entries={len(ah)} bad={anchor_bad}')
    split_like = [r for r in listed_ins if r.endswith('splits.json') or '/splits' in r]
    check('MAN-08', 'manifest', 'old split files are not analysis inputs', len(split_like) == 0, f'split_like={split_like[:5]}')
    KEY['manifest_file_sha256'] = sha256(mpath)
    return man



def load_mlp():
    zl = np.load(HERE / 'mlp_oof_logits_seed42.npz', allow_pickle=True)
    n = int(zl['y_true'].shape[0])
    zrows = zl['row_indices']
    o = np.argsort(zrows)
    raw_rows_ok = {'logits_npz': bool(np.array_equal(zrows, np.arange(n, dtype=zrows.dtype)))}
    y = zl['y_true'][o].astype(np.int64)
    fold = zl['fold'][o].astype(np.int64)
    clip = zl['clip_ids'][o]
    probs, logits, ypred = {}, {}, {}
    same_y, same_fold, same_clip, argmax_prob, argmax_sm = {}, {}, {}, {}, {}
    prob_err, sm_diff = {}, {}
    for cfg in MLP_CONFIGS:
        z = np.load(RES / 'mlp' / 'oof' / f'{cfg}_seed42.npz', allow_pickle=True)
        raw_rows_ok[cfg] = bool(np.array_equal(z['row_indices'], np.arange(n, dtype=z['row_indices'].dtype)))
        oo = np.argsort(z['row_indices'])
        yy = z['y_true'][oo].astype(np.int64)
        ff = z['fold'][oo].astype(np.int64)
        cc = z['clip_ids'][oo]
        same_y[cfg] = bool(np.array_equal(yy, y))
        same_fold[cfg] = bool(np.array_equal(ff, fold))
        same_clip[cfg] = bool(np.array_equal(cc, clip))
        p = z['probs'][oo].astype(np.float64)
        lg = zl['logits_' + cfg][o].astype(np.float64)
        yp = z['y_pred'][oo].astype(np.int64)
        argmax_prob[cfg] = bool(np.array_equal(p.argmax(1), yp))
        sm = softmax(lg)
        argmax_sm[cfg] = bool(np.array_equal(sm.argmax(1), yp))
        prob_err[cfg] = float(np.abs(p.sum(1) - 1.0).max())
        sm_diff[cfg] = float(np.abs(sm - p).max())
        probs[cfg] = p
        logits[cfg] = lg
        ypred[cfg] = yp
    return {'n': n, 'y': y, 'fold': fold, 'clip_ids': clip, 'probs': probs, 'logits': logits,
            'y_pred': ypred, 'raw_rows_ok': raw_rows_ok, 'same_y': same_y, 'same_fold': same_fold,
            'same_clip': same_clip, 'argmax_prob': argmax_prob, 'argmax_sm': argmax_sm,
            'prob_err': prob_err, 'sm_diff': sm_diff}


def load_stgcn():
    probs, logits, ypred = {}, {}, {}
    ys, folds, names_cfg = {}, {}, {}
    class_names_ok = []
    fold_tag_ok = []
    argmax_prob, argmax_sm = {}, {}
    prob_err, sm_diff = {}, {}
    for cfg in STGCN_CONFIGS:
        pl, ll, yl, fl, nl, ypl = [], [], [], [], [], []
        for f in (0, 1, 2):
            d = (RES / 'stgcn' / 'baseline' / 'seed42' if cfg == 'baseline' else RES / 'stgcn' / 'runs' / 'seed42' / cfg) / f'fold{f}'
            z = np.load(d / 'oof_prob.npz', allow_pickle=True)
            class_names_ok.append(list(z['class_names'].tolist()) == CLASS_NAMES)
            fold_tag_ok.append(bool(np.array_equal(z['fold'], np.full(len(z['y_true']), f, dtype=z['fold'].dtype))))
            pl.append(z['prob'].astype(np.float64))
            ll.append(z['logits'].astype(np.float64))
            yl.append(z['y_true'].astype(np.int64))
            fl.append(z['fold'].astype(np.int64))
            nl.append(z['clip_name'])
            ypl.append(z['y_pred'].astype(np.int64))
        p = np.concatenate(pl); lg = np.concatenate(ll); yy = np.concatenate(yl)
        ff = np.concatenate(fl); nms = np.concatenate(nl); yp = np.concatenate(ypl)
        sm = softmax(lg)
        argmax_prob[cfg] = bool(np.array_equal(p.argmax(1), yp))
        argmax_sm[cfg] = bool(np.array_equal(sm.argmax(1), yp))
        prob_err[cfg] = float(np.abs(p.sum(1) - 1.0).max())
        sm_diff[cfg] = float(np.abs(sm - p).max())
        probs[cfg] = p; logits[cfg] = lg; ys[cfg] = yy; folds[cfg] = ff; names_cfg[cfg] = nms; ypred[cfg] = yp
    y = ys['baseline']; fold = folds['baseline']; names = names_cfg['baseline']
    zp = np.load(RES / 'stgcn' / 'baseline' / 'seed42' / 'pooled_oof_prob.npz', allow_pickle=True)
    return {'n': int(len(y)), 'y': y, 'fold': fold, 'probs': probs, 'logits': logits,
            'y_pred': ypred, 'names': names,
            'class_names_ok': all(class_names_ok), 'fold_tags_ok': all(fold_tag_ok),
            'same_y': {c: bool(np.array_equal(ys[c], y)) for c in STGCN_CONFIGS},
            'same_fold': {c: bool(np.array_equal(folds[c], fold)) for c in STGCN_CONFIGS},
            'same_names': {c: bool(np.array_equal(names_cfg[c], names)) for c in STGCN_CONFIGS},
            'argmax_prob': argmax_prob, 'argmax_sm': argmax_sm,
            'prob_err': prob_err, 'sm_diff': sm_diff,
            'pooled': {k: zp[k] for k in zp.files}}


def verify_mlp_source(m):
    n = m['n']; y = m['y']; fold = m['fold']
    fs = [int(x) for x in np.bincount(fold)]
    sup = [int(x) for x in np.bincount(y, minlength=8)]
    check('MLP-01', 'source_mlp', 'MLP seed42 OOF dimensions/fold sizes/class support', n == 28284 and fs == [8334, 10145, 9805] and sup == [6631, 3390, 10952, 523, 1487, 4634, 359, 308], f'n={n} fold_sizes={fs} support={sup}')
    check('MLP-02', 'source_mlp', 'row_indices equal 0..28283 in logits NPZ and all four MLP OOF NPZs', all(m['raw_rows_ok'].values()), str(m['raw_rows_ok']))
    check('MLP-03', 'source_mlp', 'y_true/fold/clip_ids identical across all four MLP configs', all(m['same_y'].values()) and all(m['same_fold'].values()) and all(m['same_clip'].values()), f"same_y={all(m['same_y'].values())} same_fold={all(m['same_fold'].values())} same_clip={all(m['same_clip'].values())}")
    check('MLP-04', 'source_mlp', 'argmax(probs) and argmax(softmax(logits)) equal stored y_pred for every config', all(m['argmax_prob'].values()) and all(m['argmax_sm'].values()), f"argmax_prob={m['argmax_prob']} argmax_sm={m['argmax_sm']}")
    pmax = max(m['prob_err'].values()); smax = max(m['sm_diff'].values())
    check('MLP-05', 'source_mlp', 'prob rows sum to 1 and reconstructed logits reproduce probabilities within 1e-5', pmax < 1e-6 and smax < 1e-5, f'max_prob_sum_err={pmax:.3g} max_softmax_diff={smax:.3g}')
    mf = json.loads((PROTO / 'mlp_folds.json').read_text(encoding='utf-8'))
    rtf = np.asarray(mf['row_to_fold'], dtype=np.int64)
    eq = rtf.shape == fold.shape and bool(np.array_equal(rtf, fold))
    fold_support = [[int(x) for x in np.bincount(y[fold == k], minlength=8)] for k in (0, 1, 2)]
    check('MLP-06', 'source_mlp', 'MLP OOF fold labels equal protocol mlp_folds row_to_fold; every fold has all 8 classes nonzero', eq and all(all(v > 0 for v in row) for row in fold_support), f'fold_labels_match={eq} fold_class_support={fold_support}')
    KEY['mlp_support'] = sup
    KEY['mlp_fold_sizes'] = fs


def verify_stgcn_source(g):
    n = g['n']; y = g['y']; fold = g['fold']
    fs = [int(x) for x in np.bincount(fold)]
    sup = [int(x) for x in np.bincount(y, minlength=8)]
    check('STG-01', 'source_stgcn', 'STGCN seed42 OOF dimensions/fold sizes/class support', n == 1936 and fs == [650, 639, 647] and sup == [212, 374, 896, 34, 61, 296, 52, 11], f'n={n} fold_sizes={fs} support={sup}')
    align = g['class_names_ok'] and g['fold_tags_ok'] and all(g['same_y'].values()) and all(g['same_fold'].values()) and all(g['same_names'].values())
    check('STG-02', 'source_stgcn', 'every cfg/fold has class order, fold tags, clip order and y_true aligned to baseline', align, f"class_names={g['class_names_ok']} fold_tags={g['fold_tags_ok']} same_y={all(g['same_y'].values())} same_fold={all(g['same_fold'].values())} same_names={all(g['same_names'].values())}")
    pmax = max(g['prob_err'].values()); smax = max(g['sm_diff'].values())
    check('STG-03', 'source_stgcn', 'argmax probs/logits equals y_pred; prob sums and softmax differences small', all(g['argmax_prob'].values()) and all(g['argmax_sm'].values()) and pmax < 1e-6 and smax < 1e-5, f'max_prob_sum_err={pmax:.3g} max_softmax_diff={smax:.3g}')
    zp = g['pooled']
    same_arrays = bool(np.array_equal(zp['y_true'].astype(np.int64), y)) and bool(np.array_equal(zp['y_pred'].astype(np.int64), g['y_pred']['baseline'])) and bool(np.array_equal(zp['prob'].astype(np.float64), g['probs']['baseline']))
    cm_pool = om.compute_metrics(zp['y_true'], zp['y_pred'], class_names=CLASS_NAMES)
    cm_concat = om.compute_metrics(y, g['probs']['baseline'].argmax(1), class_names=CLASS_NAMES)
    same_metric = abs(pct(cm_pool['macro_f1']) - pct(cm_concat['macro_f1'])) < 1e-9
    check('STG-04', 'source_stgcn', 'baseline pooled_oof arrays/metric match concatenated per-fold OOF', same_arrays and same_metric, f'arrays_equal={same_arrays} pooled_macro_f1={pct(cm_pool["macro_f1"]):.9f} concat_macro_f1={pct(cm_concat["macro_f1"]):.9f}')
    fold_support = [[int(x) for x in np.bincount(y[fold == k], minlength=8)] for k in (0, 1, 2)]
    check('STG-05', 'source_stgcn', 'every STGCN fold has all 8 classes nonzero', all(all(v > 0 for v in row) for row in fold_support), str(fold_support))
    KEY['stgcn_support'] = sup
    KEY['stgcn_fold_sizes'] = fs



def build_preds(d):
    out = {}
    pb = d['probs']['baseline']; lb = d['logits']['baseline']
    for cand in PAIRS:
        pc = d['probs'][cand]; lc = d['logits'][cand]
        for method in METHODS:
            for w in W_GRID:
                if method == 'prob':
                    pr = (1.0 - w) * pb + w * pc
                elif method == 'logprob':
                    pr = softmax((1.0 - w) * np.log(pb) + w * np.log(pc))
                elif method == 'rawlogit':
                    pr = softmax((1.0 - w) * lb + w * lc)
                else:
                    raise ValueError(method)
                out[(cand, method, w)] = pr.argmax(1).astype(np.int64)
    return out


EXPECTED_PASS = {
    'mlp': {
        ('alpha0.50', 'prob'): [0.50, 0.55, 0.60, 0.65],
        ('alpha0.50', 'logprob'): [0.60, 0.65, 0.70],
        ('alpha0.50', 'rawlogit'): [0.60, 0.65, 0.70],
        ('alpha0.75', 'prob'): [0.45],
        ('alpha0.75', 'logprob'): [0.50],
        ('alpha0.75', 'rawlogit'): [0.50],
        ('alpha1.00', 'prob'): [0.30, 0.35, 0.40],
        ('alpha1.00', 'logprob'): [0.35, 0.40],
        ('alpha1.00', 'rawlogit'): [0.35, 0.40],
    },
    'stgcn': {
        ('alpha0.50', 'prob'): [],
        ('alpha0.50', 'logprob'): [0.40, 0.45, 0.50],
        ('alpha0.50', 'rawlogit'): [0.40, 0.45, 0.50],
        ('alpha0.75', 'prob'): [0.55, 0.60, 0.65],
        ('alpha0.75', 'logprob'): [0.75],
        ('alpha0.75', 'rawlogit'): [0.75],
        ('alpha1.00', 'prob'): [],
        ('alpha1.00', 'logprob'): [],
        ('alpha1.00', 'rawlogit'): [],
    },
}


def verify_grid(name, j, d, preds):
    cat = 'grid_' + name
    y = d['y']; fold = d['fold']
    base_pred = d['probs']['baseline'].argmax(1).astype(np.int64)
    base_s = om.summarize_oof(y, base_pred, fold)
    base_c = compact_summary(base_s)

    method_names = list(j.get('methods', {}).keys()) if isinstance(j.get('methods'), dict) else j.get('methods')
    meta_ok = (j.get('seed') == SEED and method_names == METHODS and len(j.get('grid', [])) == 189)
    check('GRID-' + name + '-00', cat, 'grid metadata seed=42, methods list, 189 rows', meta_ok, f"seed={j.get('seed')} n_rows={len(j.get('grid', []))}")
    chk_obj('GRID-' + name + '-01', cat, 'baseline_reference equals recomputed baseline compact summary', base_c, j.get('baseline_reference'), atol=1e-7)

    stored = {}
    for r in j.get('grid', []):
        key = (r.get('dataset'), r.get('method'), round(float(r.get('weight')), 2))
        if key in stored:
            check('GRID-' + name + '-02b', cat, 'no duplicate grid keys', False, 'duplicate ' + repr(key))
        stored[key] = r
    expected_keys = {(cand, method, w) for cand in PAIRS for method in METHODS for w in W_GRID}
    check('GRID-' + name + '-02', cat, 'grid key set is exactly 3 pairs x 3 methods x 21 weights', set(stored) == expected_keys and len(stored) == 189, f'n_stored={len(stored)} missing={sorted(expected_keys-set(stored))[:4]} extra={sorted(set(stored)-expected_keys)[:4]}')

    recomp = {}
    row_bad = []
    maxd = 0.0
    for cand in PAIRS:
        for method in METHODS:
            for w in W_GRID:
                s = om.summarize_oof(y, preds[(cand, method, w)], fold)
                g = om.gate_assessment(s, base_s)
                c = compact_summary(s)
                recomp[(cand, method, w)] = (c, g, s)
                r = stored.get((cand, method, w))
                if r is None:
                    row_bad.append(((cand, method, w), ['missing row']))
                    continue
                m1, d1 = compare_obj(c, r.get('summary'), atol=1e-7)
                m2, d2 = compare_obj(g, r.get('gate'), atol=1e-7)
                maxd = max(maxd, d1, d2)
                meta_bad = []
                if r.get('pair') != 'baseline+' + cand or r.get('pair_label') != 'baseline+' + cand:
                    meta_bad.append('pair label')
                if meta_bad or m1 or m2:
                    row_bad.append(((cand, method, w), meta_bad + m1[:2] + m2[:2]))
    check('GRID-' + name + '-03', cat, 'all 189 rows: recomputed summary and protocol gate exactly match stored grid', len(row_bad) == 0, f'rows_compared=189 max_abs_diff={maxd:.3g} n_bad={len(row_bad)} first={row_bad[:3]}')

    bad0 = []
    for cand in PAIRS:
        for method in METHODS:
            c0, g0, _ = recomp[(cand, method, 0.0)]
            m, _ = compare_obj(base_c, c0, atol=1e-7)
            if m:
                bad0.append((cand, method, m[:1]))
    check('GRID-' + name + '-04', cat, 'w=0 endpoints equal baseline summary for all pairs and methods', len(bad0) == 0, f'n_checked=9 bad={bad0[:3]}')

    off = {}
    bad1 = []
    for cand in PAIRS:
        sc = om.summarize_oof(y, d['probs'][cand].argmax(1), fold)
        off[cand] = compact_summary(sc)
        for method in METHODS:
            c1, _, _ = recomp[(cand, method, 1.0)]
            m, _ = compare_obj(off[cand], c1, atol=1e-7)
            if m:
                bad1.append((cand, method, m[:1]))
    check('GRID-' + name + '-05', cat, 'w=1 endpoints equal each alpha config official OOF summary', len(bad1) == 0, f'n_checked=9 bad={bad1[:3]}')

    bad_eq = []
    for cand in PAIRS:
        for w in W_GRID:
            p1 = preds[(cand, 'logprob', w)]
            p2 = preds[(cand, 'rawlogit', w)]
            c1, _, _ = recomp[(cand, 'logprob', w)]
            c2, _, _ = recomp[(cand, 'rawlogit', w)]
            m, _ = compare_obj(c1, c2, atol=1e-7)
            if not np.array_equal(p1, p2) or m:
                bad_eq.append((cand, w, m[:1]))
    check('GRID-' + name + '-06', cat, 'logprob and rawlogit give identical predictions/summaries for all pair x weight', len(bad_eq) == 0, f'n_checked=63 bad={bad_eq[:3]}')

    pass_map = {}
    for cand in PAIRS:
        for method in METHODS:
            pass_map[(cand, method)] = [w for w in W_GRID if recomp[(cand, method, w)][1]['gate_pass']]
    exp = EXPECTED_PASS[name]
    pass_ok = all(pass_map[k] == exp[k] for k in exp) and set(pass_map) == set(exp)
    check('GRID-' + name + '-07', cat, 'in-sample gate-pass weight sets match expected (per pair/method)', pass_ok, 'computed=' + repr(pass_map) + ' expected=' + repr(exp))
    KEY[name + '_grid_pass_count'] = sum(len(v) for v in pass_map.values())

    main_key = ('alpha0.50', 'prob', 0.60) if name == 'mlp' else ('alpha0.50', 'logprob', 0.45)
    ext_key = ('alpha1.00', 'prob', 0.40)
    gm = recomp[main_key][1]; cm = recomp[main_key][0]
    ge = recomp[ext_key][1]; ce = recomp[ext_key][0]
    check('GRID-' + name + '-08', cat, 'in-sample main candidate passes protocol gate (exploratory only)', bool(gm['gate_pass']), f"key={main_key} acc={cm['accuracy_pct']:.6f} pooled_f1={cm['macro_f1_pct']:.6f} meanfold={cm['mean_fold_macro_f1_pct']:.6f} dmean={gm['mean_fold_macro_f1_gain_pp']:.6f} dpool={gm['pooled_macro_f1_gain_pp']:.6f} dacc={gm['pooled_accuracy_delta_pp']:.6f} folds={gm['folds_improved']} rare={gm['rare_classes_improved']}")
    if name == 'mlp':
        check('GRID-' + name + '-09', cat, 'extended MLP alpha1.00 w=.40 anchor passes protocol gate (not primary LOFO)', bool(ge['gate_pass']), f"acc={ce['accuracy_pct']:.6f} pooled_f1={ce['macro_f1_pct']:.6f} meanfold={ce['mean_fold_macro_f1_pct']:.6f} folds={ge['folds_improved']} rare={ge['rare_classes_improved']}")
    else:
        check('GRID-' + name + '-09', cat, 'STGCN alpha1.00 has no gate-passing weight (extended MLP anchor does not transfer)', not bool(ge['gate_pass']), f"acc={ce['accuracy_pct']:.6f} pooled_f1={ce['macro_f1_pct']:.6f} meanfold={ce['mean_fold_macro_f1_pct']:.6f} gate_pass={ge['gate_pass']}")
    KEY[name + '_main_candidate'] = {'key': list(main_key), 'accuracy_pct': cm['accuracy_pct'], 'macro_f1_pct': cm['macro_f1_pct'], 'mean_fold_macro_f1_pct': cm['mean_fold_macro_f1_pct'], 'gate_pass': bool(gm['gate_pass']), 'mean_fold_gain_pp': gm['mean_fold_macro_f1_gain_pp'], 'pooled_f1_gain_pp': gm['pooled_macro_f1_gain_pp'], 'accuracy_delta_pp': gm['pooled_accuracy_delta_pp'], 'folds_improved': gm['folds_improved'], 'rare_classes_improved': gm['rare_classes_improved'], 'fold_macro_f1': {str(k): cm['per_fold'][str(k)]['macro_f1_pct'] for k in (0, 1, 2)}, 'fold_accuracy': {str(k): cm['per_fold'][str(k)]['accuracy_pct'] for k in (0, 1, 2)}}
    return {'base_s': base_s, 'base_c': base_c, 'recomp': recomp, 'pass_map': pass_map, 'off': off}



def assess_subset(cand_s, base_s):
    cpf, bpf = cand_s['per_fold'], base_s['per_fold']
    folds = sorted(set(cpf) & set(bpf), key=int)
    cp, bp = cand_s['pooled'], base_s['pooled']
    fold_delta = {f: pct(cpf[f]['macro_f1'] - bpf[f]['macro_f1']) for f in folds}
    improved = [int(f) for f in folds if fold_delta[f] > 0]
    mfg = pct(cand_s['mean_fold_macro_f1'] - base_s['mean_fold_macro_f1'])
    pg = pct(cp['macro_f1'] - bp['macro_f1'])
    ad = pct(cp['accuracy'] - bp['accuracy'])
    cpc = {c['class_name']: c for c in cp['per_class']}
    bpc = {c['class_name']: c for c in bp['per_class']}
    pc_delta = {n: {'f1_delta_pp': pct(cpc[n]['f1'] - bpc[n]['f1']), 'recall_delta_pp': pct(cpc[n]['recall'] - bpc[n]['recall'])} for n in CLASS_NAMES}
    rare = [n for n in RARE if pc_delta[n]['f1_delta_pp'] >= om.GATE['rare_class_f1_gain_pp_min'] and pc_delta[n]['recall_delta_pp'] > 0]
    crit = {
        'mean_fold_macro_f1_gain_pp_ge_2': bool(mfg >= om.GATE['mean_fold_macro_f1_gain_pp_min']),
        'pooled_macro_f1_gain_pp_ge_2': bool(pg >= om.GATE['pooled_macro_f1_gain_pp_min']),
        'majority_of_selection_folds_improved': bool(len(improved) > len(folds) / 2.0),
        'accuracy_drop_pp_le_1': bool(ad >= -om.GATE['accuracy_drop_pp_max']),
        'at_least_one_rare_class_clearly_improved': bool(len(rare) > 0),
    }
    return {'note': 'gate-style criteria computed on selection folds only (N=2); not the protocol gate',
            'mean_fold_macro_f1_gain_pp': mfg, 'pooled_macro_f1_gain_pp': pg,
            'pooled_accuracy_delta_pp': ad, 'fold_macro_f1_delta_pp': fold_delta,
            'folds_improved': improved, 'n_folds_improved': len(improved),
            'rare_classes_improved': rare, 'criteria': crit, 'gate_pass_on_selection': bool(all(crit.values()))}


def cand_key(c, ss):
    return (round(float(ss['mean_fold_macro_f1']), 12), round(float(ss['pooled']['macro_f1']), 12),
            round(float(ss['pooled']['accuracy']), 12), -METHOD_ORDER[c[0]], -float(c[1]))


def heldout_metrics(y, fold, held, pred, base_pred):
    h = fold == held
    cm = om.compute_metrics(y[h], pred[h], class_names=CLASS_NAMES)
    bm = om.compute_metrics(y[h], base_pred[h], class_names=CLASS_NAMES)
    return {'accuracy_pct': pct(cm['accuracy']), 'macro_f1_pct': pct(cm['macro_f1']),
            'baseline_accuracy_pct': pct(bm['accuracy']), 'baseline_macro_f1_pct': pct(bm['macro_f1']),
            'delta_accuracy_pp': pct(cm['accuracy'] - bm['accuracy']),
            'delta_macro_f1_pp': pct(cm['macro_f1'] - bm['macro_f1'])}


def verify_nested(name, j, d, preds, grid_info):
    cat = 'nested_' + name
    y = d['y']; fold = d['fold']; base_s = grid_info['base_s']
    base_pred = d['probs']['baseline'].argmax(1).astype(np.int64)
    cands = [(m, w) for m in METHODS for w in W_GRID]

    def get_pred(c):
        return preds[('alpha0.50', c[0], c[1])]

    meta_ok = (j.get('schema') == 'v2-postprocess-fold-nested-selection-v1' and j.get('seed') == SEED and len(cands) == 63)
    check('NST-' + name + '-00', cat, 'nested metadata: schema, seed, 63 candidate family entries', meta_ok, f"schema={j.get('schema')} seed={j.get('seed')} n_candidates={len(cands)}")

    held_expected = {}
    choices_A, choices_B, choices_C, fallback_B = {}, {}, {}, {}
    for held in (0, 1, 2):
        sel_folds = [f for f in (0, 1, 2) if f != held]
        mask = fold != held
        bs = om.summarize_oof(y[mask], base_pred[mask], fold[mask])
        rows = []
        for c in cands:
            p = get_pred(c)
            ss = om.summarize_oof(y[mask], p[mask], fold[mask])
            gs = assess_subset(ss, bs)
            rows.append((c, ss, gs))
        eligible = [r for r in rows if r[2]['gate_pass_on_selection']]
        acc_eligible = [r for r in rows if r[2]['pooled_accuracy_delta_pp'] >= -om.GATE['accuracy_drop_pp_max']]
        best = max(rows, key=lambda r: cand_key(r[0], r[1]))
        best_elig = max(eligible, key=lambda r: cand_key(r[0], r[1])) if eligible else None
        best_acc = max(acc_eligible, key=lambda r: cand_key(r[0], r[1]))
        cA, ssA, gsA = best
        cC, ssC, gsC = best_acc
        choices_A[held] = cA
        choices_C[held] = cC
        if best_elig is None:
            choices_B[held] = ('prob', 0.0)
            fallback_B[held] = True
            selB = {'selected': {'method': 'prob', 'weight': 0.0}, 'fallback_baseline': True, 'selection_metrics': None}
        else:
            cB, ssB, gsB = best_elig
            choices_B[held] = cB
            fallback_B[held] = False
            selB = {'selected': {'method': cB[0], 'weight': float(cB[1])}, 'fallback_baseline': False,
                    'selection_metrics': compact_summary(ssB), 'selection_gate_like': gsB}
        top5 = sorted(rows, key=lambda r: cand_key(r[0], r[1]), reverse=True)[:5]
        held_expected[str(held)] = {
            'heldout_fold': held,
            'selection_folds': sel_folds,
            'n_candidates': len(cands),
            'n_eligible_gate_pass_on_selection': len(eligible),
            'n_accuracy_constrained': len(acc_eligible),
            'rule_A_primary': {
                'selected': {'method': cA[0], 'weight': float(cA[1])},
                'selection_metrics': compact_summary(ssA),
                'selection_gate_like': gsA,
                'heldout_metrics': heldout_metrics(y, fold, held, get_pred(cA), base_pred)},
            'rule_B_gate_constrained': selB,
            'rule_B_heldout_metrics': heldout_metrics(y, fold, held, get_pred(choices_B[held]), base_pred),
            'rule_C_accuracy_constrained_posthoc': {
                'selected': {'method': cC[0], 'weight': float(cC[1])},
                'selection_metrics': compact_summary(ssC),
                'selection_gate_like': gsC,
                'heldout_metrics': heldout_metrics(y, fold, held, get_pred(cC), base_pred)},
            'top5_by_selection_meanfold': [
                {'method': r[0][0], 'weight': float(r[0][1]),
                 'selection_mean_fold_macro_f1_pct': pct(r[1]['mean_fold_macro_f1']),
                 'selection_pooled_macro_f1_pct': pct(r[1]['pooled']['macro_f1']),
                 'selection_accuracy_pct': pct(r[1]['pooled']['accuracy']),
                 'selection_gate_like_pass': bool(r[2]['gate_pass_on_selection'])} for r in top5]
        }
    m_all, md_all = [], 0.0
    for held in (0, 1, 2):
        m, md = compare_obj(held_expected[str(held)], j['held_out_folds'][str(held)], atol=1e-7)
        m_all += [f'held{held}: ' + x for x in m[:4]]
        md_all = max(md_all, md)
    check('NST-' + name + '-01', cat, 'LOFO held-out fold selections, selection metrics/gate-like, heldout metrics and top5 recompute exactly', len(m_all) == 0, f'max_abs_diff={md_all:.3g} mismatches={m_all[:4]}')

    our_aggs = {}
    for rule, choices, fallback in (
        ('rule_A_primary', choices_A, None),
        ('rule_B_gate_constrained_fallback_baseline', choices_B, fallback_B),
        ('rule_C_accuracy_constrained_posthoc', choices_C, None),
    ):
        yp = np.empty(len(y), dtype=np.int64)
        for f, c in choices.items():
            yp[fold == f] = get_pred(c)[fold == f]
        s = om.summarize_oof(y, yp, fold)
        g = om.gate_assessment(s, base_s)
        cbd = {str(f): {'method': c[0], 'weight': float(c[1]), 'fallback_baseline': bool(fallback.get(f, False) if fallback else False)} for f, c in choices.items()}
        our_aggs[rule] = {'choice_by_fold': cbd, 'summary': compact_summary(s), 'gate': g, 'full_summary': s}
        mism = []
        for part_name, expv, actv in (('choice_by_fold', cbd, j['aggregates'][rule]['choice_by_fold']), ('summary', compact_summary(s), j['aggregates'][rule]['summary']), ('gate', g, j['aggregates'][rule]['gate'])):
            m, _ = compare_obj(expv, actv, atol=1e-7)
            if m:
                mism += [part_name + ': ' + x for x in m[:3]]
        check('NST-' + name + '-02-' + rule, cat, f'{rule}: aggregate choices/summary/gate recompute exactly', len(mism) == 0, ' | '.join(mism[:4]) or 'all equal')

    exp_pass = {'mlp': [False, False, True], 'stgcn': [False, False, False]}[name]
    got_pass = [our_aggs[r]['gate']['gate_pass'] for r in ('rule_A_primary', 'rule_B_gate_constrained_fallback_baseline', 'rule_C_accuracy_constrained_posthoc')]
    check('NST-' + name + '-03', cat, 'expected gate verdicts: A false, B false, C ' + ('true (post hoc)' if exp_pass[2] else 'false'), got_pass == exp_pass, f'got={got_pass}')
    cA = our_aggs['rule_A_primary']['gate']['criteria']
    exp_crit = ({'mean_fold_macro_f1_gain_pp_ge_2': True, 'pooled_macro_f1_gain_pp_ge_2': True, 'at_least_2_of_3_folds_improved': True, 'accuracy_drop_pp_le_1': False, 'at_least_one_rare_class_clearly_improved': True} if name == 'mlp' else
                {'mean_fold_macro_f1_gain_pp_ge_2': True, 'pooled_macro_f1_gain_pp_ge_2': False, 'at_least_2_of_3_folds_improved': True, 'accuracy_drop_pp_le_1': True, 'at_least_one_rare_class_clearly_improved': True})
    check('NST-' + name + '-04', cat, 'Rule A primary fail reason matches expectation', cA == exp_crit, f'criteria={cA}')

    meth = json.dumps(j.get('methodology', {})).lower().replace('-', ' ')
    check('NST-' + name + '-05', cat, 'Rule C is explicitly labelled post hoc sensitivity (not confirmatory)', ('posthoc' in meth or 'post hoc' in meth), 'methodology mentions posthoc/post hoc')
    KEY[name + '_rule_A_primary'] = {'gate_pass': our_aggs['rule_A_primary']['gate']['gate_pass'], 'accuracy_pct': our_aggs['rule_A_primary']['summary']['accuracy_pct'], 'macro_f1_pct': our_aggs['rule_A_primary']['summary']['macro_f1_pct'], 'mean_fold_macro_f1_pct': our_aggs['rule_A_primary']['summary']['mean_fold_macro_f1_pct'], 'mean_fold_gain_pp': our_aggs['rule_A_primary']['gate']['mean_fold_macro_f1_gain_pp'], 'pooled_f1_gain_pp': our_aggs['rule_A_primary']['gate']['pooled_macro_f1_gain_pp'], 'accuracy_delta_pp': our_aggs['rule_A_primary']['gate']['pooled_accuracy_delta_pp'], 'folds_improved': our_aggs['rule_A_primary']['gate']['folds_improved'], 'rare_classes_improved': our_aggs['rule_A_primary']['gate']['rare_classes_improved'], 'choices': our_aggs['rule_A_primary']['choice_by_fold']}
    KEY[name + '_rule_B'] = {'gate_pass': our_aggs['rule_B_gate_constrained_fallback_baseline']['gate']['gate_pass'], 'accuracy_pct': our_aggs['rule_B_gate_constrained_fallback_baseline']['summary']['accuracy_pct'], 'macro_f1_pct': our_aggs['rule_B_gate_constrained_fallback_baseline']['summary']['macro_f1_pct'], 'mean_fold_macro_f1_pct': our_aggs['rule_B_gate_constrained_fallback_baseline']['summary']['mean_fold_macro_f1_pct']}
    KEY[name + '_rule_C_posthoc'] = {'gate_pass': our_aggs['rule_C_accuracy_constrained_posthoc']['gate']['gate_pass'], 'accuracy_pct': our_aggs['rule_C_accuracy_constrained_posthoc']['summary']['accuracy_pct'], 'macro_f1_pct': our_aggs['rule_C_accuracy_constrained_posthoc']['summary']['macro_f1_pct'], 'mean_fold_macro_f1_pct': our_aggs['rule_C_accuracy_constrained_posthoc']['summary']['mean_fold_macro_f1_pct'], 'mean_fold_gain_pp': our_aggs['rule_C_accuracy_constrained_posthoc']['gate']['mean_fold_macro_f1_gain_pp'], 'pooled_f1_gain_pp': our_aggs['rule_C_accuracy_constrained_posthoc']['gate']['pooled_macro_f1_gain_pp'], 'accuracy_delta_pp': our_aggs['rule_C_accuracy_constrained_posthoc']['gate']['pooled_accuracy_delta_pp'], 'folds_improved': our_aggs['rule_C_accuracy_constrained_posthoc']['gate']['folds_improved'], 'rare_classes_improved': our_aggs['rule_C_accuracy_constrained_posthoc']['gate']['rare_classes_improved']}
    return {'aggregates': our_aggs, 'held': held_expected}



def verify_threshold(mlp, grid_info):
    cat = 'threshold'
    j = json.loads((HERE / 'threshold_postprocess.json').read_text(encoding='utf-8'))
    scan = j['scan']; nested = j['nested_weight_gamma_selection']
    y = mlp['y']; fold = mlp['fold']; n = len(y)
    base_s = grid_info['base_s']
    pb = mlp['probs']['baseline']; pa = mlp['probs']['alpha0.50']
    prior = np.bincount(y, minlength=8).astype(np.float64) / float(n)

    meta_ok = (scan.get('seed') == SEED and scan.get('prior_class_names') == CLASS_NAMES and
               scan.get('gamma_grid_main') == GAMMAS and scan.get('gamma_grid_fused') == GAMMAS_FUSED)
    check('THR-00', cat, 'threshold metadata seed=42, class names, gamma grids exact', meta_ok, f"seed={scan.get('seed')} main={len(scan.get('gamma_grid_main', []))} fused={len(scan.get('gamma_grid_fused', []))}")
    chk_obj('THR-01', cat, 'empirical OOF prior equals bincount(y)/N', [float(x) for x in prior], scan.get('prior'), atol=1e-12)

    configs = [('baseline', pb, GAMMAS, None), ('alpha0.50', pa, GAMMAS, None),
               ('fused_prob_w0.60', 0.40 * pb + 0.60 * pa, GAMMAS_FUSED, 0.60)]
    exp_pass = {'baseline': [], 'alpha0.50': [], 'fused_prob_w0.60': [-0.05, 0.0]}
    exp_best_gamma = {'baseline': 0.25, 'alpha0.50': 0.0, 'fused_prob_w0.60': 0.0}
    threshold_key = {}
    for cname, p, gammas, w in configs:
        cobj = scan['configs'][cname]
        grid_ok = cobj.get('gamma_grid') == gammas and len(cobj.get('rows', [])) == len(gammas)
        check('THR-' + cname + '-00', cat, cname + ': gamma grid has expected length and values', grid_ok, f'len={len(cobj.get("rows", []))}')
        erows = []
        row_bad = []
        md = 0.0
        for i, gamma in enumerate(gammas):
            pred = (np.log(p) - gamma * np.log(prior)).argmax(1)
            s = om.summarize_oof(y, pred, fold)
            g = om.gate_assessment(s, base_s)
            er = {'config': cname, 'fused_weight_w': w, 'gamma': gamma,
                  'accuracy_pct': round(float(s['pooled']['accuracy']) * 100.0, 6),
                  'macro_f1_pct': round(float(s['pooled']['macro_f1']) * 100.0, 6),
                  'mean_fold_macro_f1_pct': round(float(s['mean_fold_macro_f1']) * 100.0, 6),
                  'gate_pass': bool(g['gate_pass']), 'gate': g, 'summary': s}
            erows.append(er)
            if i < len(cobj.get('rows', [])):
                m, d = compare_obj(er, cobj['rows'][i], atol=1e-6)
                md = max(md, d)
                if m:
                    row_bad.append((gamma, m[:3]))
            else:
                row_bad.append((gamma, ['missing row']))
        check('THR-' + cname + '-01', cat, cname + ': every threshold row summary/gate/top-level metrics recompute exactly', len(row_bad) == 0, f'rows={len(erows)} max_abs_diff={md:.3g} n_bad={len(row_bad)} first={row_bad[:2]}')
        pass_list = [r['gamma'] for r in erows if r['gate_pass']]
        best = max(erows, key=lambda r: (r['mean_fold_macro_f1_pct'], r['macro_f1_pct'], r['accuracy_pct'], -abs(r['gamma'])))
        best_obj = {k: best[k] for k in ('gamma', 'accuracy_pct', 'macro_f1_pct', 'mean_fold_macro_f1_pct', 'gate_pass')}
        ps_ok = pass_list == exp_pass[cname] and cobj.get('pass_gammas') == pass_list
        check('THR-' + cname + '-02', cat, cname + ': pass_gammas and best-by-mean-fold record match recomputation and expectation', ps_ok and best_obj == cobj.get('best_by_mean_fold') and best['gamma'] == exp_best_gamma[cname], f'pass_gammas={pass_list} best={best_obj}')
        threshold_key[cname] = {'pass_gammas': pass_list, 'best_by_mean_fold': best_obj}
    KEY['threshold_scan'] = threshold_key

    wgrid = W_GRID; ggrid = GAMMAS_FUSED
    preds = {}
    for w in wgrid:
        p = (1.0 - w) * pb + w * pa
        for gamma in ggrid:
            preds[(w, gamma)] = (np.log(p) - gamma * np.log(prior)).argmax(1)
    held_expected = {}
    for held in range(3):
        sel = [k for k in range(3) if k != held]
        mask = fold != held
        best = None
        for w in wgrid:
            for gamma in ggrid:
                s = om.summarize_oof(y[mask], preds[(w, gamma)][mask], fold[mask])
                key = (s['mean_fold_macro_f1'], s['pooled']['macro_f1'], s['pooled']['accuracy'], -w, -gamma)
                if best is None or key > best[0]:
                    best = (key, w, gamma, s)
        _, wsel, gsel, ssel = best
        held_expected[str(held)] = {'heldout_fold': held, 'selection_folds': sel,
                                    'selected': {'method': 'prob', 'weight': wsel, 'gamma': gsel},
                                    'selection_metrics': ssel}
    hbad = []
    hmd = 0.0
    for held in range(3):
        m, d = compare_obj(held_expected[str(held)], nested['held_out_folds'][str(held)], atol=1e-7)
        hmd = max(hmd, d)
        if m:
            hbad.append((held, m[:3]))
    check('THR-NEST-00', cat, 'nested (w,gamma) selections and selection_metrics recompute exactly for all three held-out folds', len(hbad) == 0, f'n_candidates={len(wgrid) * len(ggrid)} max_abs_diff={hmd:.3g} mismatches={hbad}')

    yp = np.empty(n, dtype=np.int64)
    for held in range(3):
        c = held_expected[str(held)]['selected']
        yp[fold == held] = preds[(c['weight'], c['gamma'])][fold == held]
    ag_s = om.summarize_oof(y, yp, fold)
    ag_g = om.gate_assessment(ag_s, base_s)
    choice = {str(k): held_expected[str(k)]['selected'] for k in range(3)}
    m1, _ = compare_obj(choice, nested.get('choice_by_fold'), atol=1e-12)
    m2, _ = compare_obj(ag_s, nested.get('aggregate_summary'), atol=1e-7)
    m3, _ = compare_obj(ag_g, nested.get('gate'), atol=1e-7)
    check('THR-NEST-01', cat, 'nested threshold aggregate choices/summary/gate recompute exactly; n_candidates=315', len(m1) + len(m2) + len(m3) == 0 and nested.get('n_candidates') == 315, f'mismatch={len(m1) + len(m2) + len(m3)} n_candidates={nested.get("n_candidates")}')
    exp_crit = {'mean_fold_macro_f1_gain_pp_ge_2': False, 'pooled_macro_f1_gain_pp_ge_2': True, 'at_least_2_of_3_folds_improved': True, 'accuracy_drop_pp_le_1': False, 'at_least_one_rare_class_clearly_improved': True}
    check('THR-NEST-02', cat, 'nested (w,gamma) selection remains a negative result (gate false; mean-fold gain and accuracy criteria fail)', (ag_g['gate_pass'] is False) and ag_g['criteria'] == exp_crit, f"gate_pass={ag_g['gate_pass']} criteria={ag_g['criteria']} dmean={ag_g['mean_fold_macro_f1_gain_pp']:.6f} dpool={ag_g['pooled_macro_f1_gain_pp']:.6f} dacc={ag_g['pooled_accuracy_delta_pp']:.6f}")
    KEY['threshold_nested'] = {'gate_pass': bool(ag_g['gate_pass']), 'accuracy_pct': pct(ag_s['pooled']['accuracy']), 'macro_f1_pct': pct(ag_s['pooled']['macro_f1']), 'mean_fold_macro_f1_pct': pct(ag_s['mean_fold_macro_f1']), 'mean_fold_gain_pp': ag_g['mean_fold_macro_f1_gain_pp'], 'pooled_f1_gain_pp': ag_g['pooled_macro_f1_gain_pp'], 'accuracy_delta_pp': ag_g['pooled_accuracy_delta_pp'], 'folds_improved': ag_g['folds_improved'], 'rare_classes_improved': ag_g['rare_classes_improved'], 'choice_by_fold': choice}
    return {'scan_rows': None}



def verify_tta(mlp):
    cat = 'tta'
    t = json.loads((HERE / 'tta_probe.json').read_text(encoding='utf-8'))
    z = np.load(HERE / 'tta_fold0_probe.npz', allow_pickle=True)
    y = mlp['y']; fold = mlp['fold']; clip = mlp['clip_ids']
    idx0 = np.flatnonzero(fold == 0)
    n0 = len(idx0)
    expected_keys = ['row_indices', 'y_true', 'fold', 'clip_ids'] + [f'probs_{v}_{s}' for s in ('baseline', 'alpha050') for v in ('orig', 'flip', 'tta_prob', 'tta_logit')]
    miss = [k for k in expected_keys if k not in z.files]
    check('TTA-00', cat, 'TTA probe NPZ contains expected 12 keys; fold0 subset has 8334 rows', len(miss) == 0 and n0 == 8334 and int(t.get('n_val', -1)) == 8334, f'n0={n0} missing={miss}')
    basic = (np.array_equal(z['row_indices'].astype(np.int64), idx0) and np.array_equal(z['y_true'].astype(np.int64), y[idx0]) and np.array_equal(z['fold'].astype(np.int64), fold[idx0]) and np.array_equal(z['clip_ids'], clip[idx0]))
    npz_sha = sha256(HERE / 'tta_fold0_probe.npz')
    check('TTA-01', cat, 'TTA row_indices/y_true/fold/clip_ids equal MLP fold0 subset; NPZ sha256 equals recorded outputs hash', basic and npz_sha == t.get('outputs', {}).get('npz_sha256'), f'basic={basic} sha={npz_sha[:16]}...')

    cfg_map = [('baseline', 'baseline'), ('alpha0.50', 'alpha050')]
    maxd_orig = 0.0
    orig_diff = {}
    for cfg, suf in cfg_map:
        d = float(np.abs(z[f'probs_orig_{suf}'].astype(np.float64) - mlp['probs'][cfg][idx0]).max())
        orig_diff[cfg] = d
        maxd_orig = max(maxd_orig, d)
    stored_rep = {c: t['configs_result'][c].get('orig_reproduction', {}) for c, _ in cfg_map}
    rep_ok = all(stored_rep[c].get('argmax_equal_to_stored') is True and stored_rep[c].get('official_fold_metrics_match') is True for c, _ in cfg_map)
    # TTA probe saved p_o as float32 in the npz, while the stored maxdiff was computed on float64 before saving.
    # Recomputing from the stored float32 probs therefore differs from the stored pre-save maxdiff by O(1e-8).
    rep_diff_ok = all(abs(float(stored_rep[c].get('max_abs_prob_diff_vs_oof', 9)) - orig_diff[c]) < 1e-7 for c, _ in cfg_map)
    check('TTA-02', cat, 'TTA orig probabilities reproduce MLP fold0 OOF within 1e-5 and orig_reproduction flags match', maxd_orig < 1e-5 and rep_ok and rep_diff_ok, f'max_orig_diff_vs_oof={maxd_orig:.3g} per_cfg={orig_diff} rep_ok={rep_ok} rep_diff_ok={rep_diff_ok}')

    def variant_obj(cm, nn):
        return {'n_samples': int(nn), 'accuracy_pct': pct(cm['accuracy']), 'macro_f1_pct': pct(cm['macro_f1']),
                'macro_precision_pct': pct(cm['macro_precision']), 'macro_recall_pct': pct(cm['macro_recall']),
                'per_class': [{'class_id': int(c['class_id']), 'class_name': c['class_name'], 'precision_pct': pct(c['precision']),
                               'recall_pct': pct(c['recall']), 'f1_pct': pct(c['f1']), 'support': int(c['support'])} for c in cm['per_class']]}

    variants = {}
    bad_v = []
    maxd_v = 0.0
    for cfg, suf in cfg_map:
        for var in ('orig', 'flip', 'tta_prob', 'tta_logit'):
            p = z[f'probs_{var}_{suf}'].astype(np.float64)
            cm = om.compute_metrics(y[idx0], p.argmax(1), class_names=CLASS_NAMES)
            vo = variant_obj(cm, n0)
            variants[(cfg, var)] = vo
            m, d = compare_obj(vo, t['configs_result'][cfg]['variants'][var], atol=1e-7)
            maxd_v = max(maxd_v, d)
            if m:
                bad_v.append((cfg, var, m[:2]))
    check('TTA-03', cat, 'all 8 TTA variants (2 configs x orig/flip/tta_prob/tta_logit) recompute to stored metrics', len(bad_v) == 0, f'n_variants=8 max_abs_diff={maxd_v:.3g} n_bad={len(bad_v)} first={bad_v[:2]}')

    bad_d = []
    for cfg, _ in cfg_map:
        o = variants[(cfg, 'orig')]
        for var in ('flip', 'tta_prob', 'tta_logit'):
            v = variants[(cfg, var)]
            e = {'accuracy_pp': v['accuracy_pct'] - o['accuracy_pct'], 'macro_f1_pp': v['macro_f1_pct'] - o['macro_f1_pct'],
                 'per_class_f1_pp': {c['class_name']: c['f1_pct'] - oo['f1_pct'] for c, oo in zip(v['per_class'], o['per_class'])},
                 'per_class_recall_pp': {c['class_name']: c['recall_pct'] - oo['recall_pct'] for c, oo in zip(v['per_class'], o['per_class'])}}
            m, _ = compare_obj(e, t['deltas_vs_orig'][cfg][var], atol=1e-7)
            if m:
                bad_d.append((cfg, var, m[:2]))
    check('TTA-04', cat, 'all six delta-vs-orig records recompute from variants', len(bad_d) == 0, f'n_deltas=6 mismatches={bad_d[:2]}')

    harmful = {}
    hbad = []
    for cfg, _ in cfg_map:
        o = variants[(cfg, 'orig')]
        f1_orig = o['macro_f1_pct']
        ds = {}
        for var in ('flip', 'tta_prob', 'tta_logit'):
            v = variants[(cfg, var)]
            ds[var] = {'accuracy_pp': v['accuracy_pct'] - o['accuracy_pct'], 'macro_f1_pp': v['macro_f1_pct'] - o['macro_f1_pct']}
        # all averaged/flip variants reduce macro-F1; tta_prob also reduces operation F1
        better_macro = any(ds[v]['macro_f1_pp'] >= 0 for v in ('flip', 'tta_prob', 'tta_logit'))
        oper = [x for x in variants[(cfg, 'tta_prob')]['per_class'] if x['class_name'] == 'operation'][0]
        oper0 = [x for x in o['per_class'] if x['class_name'] == 'operation'][0]
        if better_macro or not (oper['f1_pct'] < oper0['f1_pct']):
            hbad.append(cfg)
        harmful[cfg] = {'deltas': ds, 'operation_f1_delta_pp': oper['f1_pct'] - oper0['f1_pct']}
    check('TTA-05', cat, 'horizontal-flip TTA is negative: every flip/TTA variant lowers macro-F1 in both configs; operation F1 drops for TTA_prob', len(hbad) == 0, json.dumps(harmful, ensure_ascii=False))
    fc = t.get('flip_checks', {})
    fc_ok = (fc.get('max_abs_diff_direct_raw_flip_vs_formula', 9) < 1e-6 and fc.get('max_abs_diff_double_flip_vs_original', 9) < 1e-6 and fc.get('invalid_points_all_zero_after_flip') is True)
    check('TTA-06', cat, 'stored flip invariants hold: double flip recovers input, invalid points stay zero', fc_ok, f'flip_checks={fc}')
    for cfg, suf in cfg_map:
        ag = 100.0 * float(np.mean(z[f'probs_orig_{suf}'].argmax(1) == z[f'probs_flip_{suf}'].argmax(1)))
        want = t['configs_result'][cfg].get('agreement_orig_vs_flip_argmax_pct')
        if abs(ag - float(want)) > 1e-9:
            check('TTA-07-' + cfg, cat, 'orig-vs-flip argmax agreement recomputes', False, f'{ag} vs {want}')
    check('TTA-07', cat, 'orig-vs-flip argmax agreement percentages recompute', all(abs(100.0 * float(np.mean(z[f'probs_orig_{suf}'].argmax(1) == z[f'probs_flip_{suf}'].argmax(1))) - float(t['configs_result'][cfg].get('agreement_orig_vs_flip_argmax_pct'))) <= 1e-9 for cfg, suf in cfg_map), 'both configs')
    KEY['tta_fold0'] = {'n': n0, 'baseline_orig_macro_f1_pct': variants[('baseline', 'orig')]['macro_f1_pct'], 'baseline_tta_prob_macro_f1_pct': variants[('baseline', 'tta_prob')]['macro_f1_pct'], 'baseline_orig_accuracy_pct': variants[('baseline', 'orig')]['accuracy_pct'], 'baseline_tta_prob_accuracy_pct': variants[('baseline', 'tta_prob')]['accuracy_pct'], 'alpha050_orig_macro_f1_pct': variants[('alpha0.50', 'orig')]['macro_f1_pct'], 'alpha050_tta_prob_macro_f1_pct': variants[('alpha0.50', 'tta_prob')]['macro_f1_pct'], 'alpha050_orig_accuracy_pct': variants[('alpha0.50', 'orig')]['accuracy_pct'], 'alpha050_tta_prob_accuracy_pct': variants[('alpha0.50', 'tta_prob')]['accuracy_pct'], 'harmful': harmful}
    return harmful


def verify_protocol_constants():
    cat = 'protocol'
    exp_classes = ['walking', 'sitting', 'standing', 'operation', 'stoop', 'lean_against', 'tumble', 'climb_over']
    check('PROTO-01', cat, 'oof_metrics.GATE equals the frozen protocol thresholds used by all recomputations',
          om.GATE == EXPECTED_GATE, 'GATE=' + json.dumps(om.GATE, ensure_ascii=False))
    check('PROTO-02', cat, 'oof_metrics class order and rare-class list equal the protocol definitions',
          CLASS_NAMES == exp_classes and RARE == ['operation', 'tumble', 'climb_over'],
          f'classes={CLASS_NAMES} rare={RARE}')


def verify_shortlist_and_report(nested, grid_info):
    cat = 'shortlist'
    sh = json.loads((HERE / 'candidate_shortlist.json').read_text(encoding='utf-8'))
    cs = sh.get('candidates', [])
    check('SHORT-01', cat, 'shortlist top-level status is no_confirmed_reliable_postprocess_candidate and promotion_ready is false',
          sh.get('overall_status') == 'no_confirmed_reliable_postprocess_candidate' and sh.get('promotion_ready') is False and len(cs) == 3,
          f"overall_status={sh.get('overall_status')} promotion_ready={sh.get('promotion_ready')} n_candidates={len(cs)}")
    exp_ids = ['mlp_base_plus_alpha050_prob_w060', 'stgcn_base_plus_alpha050_logprob_w045', 'mlp_base_plus_alpha100_prob_w040']
    check('SHORT-02', cat, 'candidate ids/order equal the three reported shortlist candidates',
          [c.get('id') for c in cs] == exp_ids, f'ids={[c.get("id") for c in cs]}')

    verdict_ok = (len(cs) == 3 and bool(cs[0].get('in_sample_gate', {}).get('gate_pass')) and
                  bool(cs[1].get('in_sample_gate', {}).get('gate_pass')) and
                  cs[0].get('fold_nested_rule_A_primary', {}).get('gate', {}).get('gate_pass') is False and
                  cs[1].get('fold_nested_rule_A_primary', {}).get('gate', {}).get('gate_pass') is False and
                  'fold_nested_rule_A_primary' not in cs[2] and
                  cs[2].get('status', '').startswith('extended_exploratory_only') and
                  cs[0].get('status', '').startswith('exploratory_in_sample_gate_pass'))
    check('SHORT-03', cat, 'candidate statuses: c0/c1 in-sample pass but primary LOFO gate false; c2 extended with no LOFO claim', verdict_ok,
          f"status0={cs[0].get('status')} status1={cs[1].get('status')} status2={cs[2].get('status')}")

    post = cs[0].get('fold_nested_rule_C_posthoc_sensitivity') if len(cs) == 3 else None
    warning = (post or {}).get('warning', '')
    post_ok = (isinstance(post, dict) and post.get('gate', {}).get('gate_pass') is True and
               'post hoc' in warning.lower() and 'confirm' in warning.lower() and
               'fold_nested_rule_C_posthoc_sensitivity' not in cs[1] and
               'fold_nested_rule_C_posthoc_sensitivity' not in cs[2])
    check('SHORT-04', cat, 'c0 Rule C post-hoc sensitivity is present, gate-passing, explicitly not confirmation; absent for c1/c2', post_ok,
          f"warning={warning!r} gate={((post or {}).get('gate') or {}).get('gate_pass')}")

    fam = sh.get('other_families_tested', {})
    fam_ok = ('negative' in fam.get('threshold_prior_bias', {}).get('status', '').lower() and
              'harmful' in fam.get('tta_horizontal_flip', {}).get('status', '').lower())
    check('SHORT-05', cat, 'other tested families carry negative verdicts (threshold prior bias negative, TTA harmful)', fam_ok,
          f"threshold={fam.get('threshold_prior_bias', {}).get('status')} tta={fam.get('tta_horizontal_flip', {}).get('status')}")

    # Candidate in-sample metrics and gate must equal our recomputation from protocol summaries.
    cand_grid_keys = [('mlp', 'mlp', ('alpha0.50', 'prob', 0.60)),
                      ('stgcn', 'stgcn', ('alpha0.50', 'logprob', 0.45)),
                      ('mlp', 'mlp', ('alpha1.00', 'prob', 0.40))]
    bad_in = []
    for i, (name, gi_key, key) in enumerate(cand_grid_keys):
        cm, gm = grid_info[name]['recomp'][key][0], grid_info[name]['recomp'][key][1]
        c = cs[i]
        expi = {k: cm[k] for k in c.get('in_sample_metrics', {})}
        expg = {k: gm[k] for k in c.get('in_sample_gate', {})}
        m1, _ = compare_obj(expi, c.get('in_sample_metrics'), atol=1e-7)
        m2, _ = compare_obj(expg, c.get('in_sample_gate'), atol=1e-7)
        if m1 or m2:
            bad_in.append((i, (m1 + m2)[:2]))
    check('SHORT-06', cat, 'candidate in_sample_metrics and in_sample_gate recompute exactly from grid for the three fixed configs',
          len(bad_in) == 0, f'n_checked=3 bad={bad_in[:2]}')

    # Rule A / Rule C aggregate blocks must equal the recomputed fold-nested aggregates.
    bad_nested = []
    for i, nm in ((0, 'mlp'), (1, 'stgcn')):
        ra = cs[i].get('fold_nested_rule_A_primary', {})
        agg = nested[nm]['aggregates']['rule_A_primary']
        exp = {k: agg['summary'][k] for k in ra if k not in ('choice_by_fold', 'gate')}
        exp['choice_by_fold'] = agg['choice_by_fold']
        exp['gate'] = {k: agg['gate'][k] for k in ra.get('gate', {})}
        m, _ = compare_obj(exp, ra, atol=1e-7)
        if m:
            bad_nested.append((i, 'ruleA', m[:2]))
    if isinstance(post, dict):
        agg = nested['mlp']['aggregates']['rule_C_accuracy_constrained_posthoc']
        exp = {k: agg['summary'][k] for k in post if k not in ('choice_by_fold', 'gate', 'warning')}
        exp['choice_by_fold'] = agg['choice_by_fold']
        exp['gate'] = {k: agg['gate'][k] for k in post.get('gate', {})}
        m, _ = compare_obj(exp, {k: v for k, v in post.items() if k != 'warning'}, atol=1e-7)
        if m:
            bad_nested.append((0, 'posthoc', m[:2]))
    check('SHORT-07', cat, 'shortlist Rule A (c0/c1) and c0 post-hoc aggregate blocks equal recomputed fold-nested aggregates',
          len(bad_nested) == 0, f'bad={bad_nested[:2]}')

    # Report checks: content presence, not exact prose.
    rpath = HERE / 'REPORT.md'
    txt = rpath.read_text(encoding='utf-8') if rpath.is_file() else ''
    terms = ['独立验证', 'Rule C', 'LOFO', 'TTA', 'verify_task18.py', 'manifest_sha256.json',
             'verification_summary.json', '0.0041', '0.157', 'no_confirmed']
    miss = [t for t in terms if t not in txt]
    check('REPORT-01', cat, 'REPORT.md exists (>10k chars) and contains the key anchors/negative-result language',
          rpath.is_file() and len(txt) > 10000 and not miss,
          f'chars={len(txt)} missing={miss}')
    check('REPORT-02', cat, 'REPORT.md contains no unfinished TODO/FIXME marker', ('TODO' not in txt and 'FIXME' not in txt),
          'checked TODO/FIXME')
    check('REPORT-03', cat, 'REPORT.md is not byte-empty and is a regular file', rpath.is_file() and rpath.stat().st_size > 10000,
          f'bytes={rpath.stat().st_size if rpath.is_file() else 0}')


def main():
    ap = argparse.ArgumentParser(description='Verify task-18 postprocessing analysis and artifact hashes.')
    ap.add_argument('--write-manifest', action='store_true', help='(Re)build manifest_sha256.json before verification')
    args = ap.parse_args()

    if args.write_manifest:
        build_manifest()
    verify_manifest()
    verify_protocol_constants()

    mlp = load_mlp()
    stgcn = load_stgcn()
    verify_mlp_source(mlp)
    verify_stgcn_source(stgcn)

    j_mlp = json.loads((HERE / 'mlp_fusion_grid.json').read_text(encoding='utf-8'))
    j_stgcn = json.loads((HERE / 'stgcn_fusion_grid.json').read_text(encoding='utf-8'))
    jn_mlp = json.loads((HERE / 'mlp_fold_nested_selection.json').read_text(encoding='utf-8'))
    jn_stgcn = json.loads((HERE / 'stgcn_fold_nested_selection.json').read_text(encoding='utf-8'))
    pred_mlp = build_preds(mlp)
    pred_stgcn = build_preds(stgcn)

    gi_mlp = verify_grid('mlp', j_mlp, mlp, pred_mlp)
    gi_stgcn = verify_grid('stgcn', j_stgcn, stgcn, pred_stgcn)
    grid_info = {'mlp': gi_mlp, 'stgcn': gi_stgcn}

    nested = {
        'mlp': verify_nested('mlp', jn_mlp, mlp, pred_mlp, gi_mlp),
        'stgcn': verify_nested('stgcn', jn_stgcn, stgcn, pred_stgcn, gi_stgcn),
    }
    verify_threshold(mlp, gi_mlp)
    verify_tta(mlp)
    verify_shortlist_and_report(nested, grid_info)

    n_total = len(CHECKS)
    n_pass = sum(1 for c in CHECKS if c['passed'])
    n_fail = n_total - n_pass
    status = 'PASS' if n_fail == 0 else 'FAIL'
    mpath = HERE / 'manifest_sha256.json'
    summary = {
        'schema': 'v2-postprocess-verification-v1',
        'generated_utc': utc_now(),
        'status': status,
        'n_checks': n_total,
        'n_passed': n_pass,
        'n_failed': n_fail,
        'duration_sec': round(time.perf_counter() - T0, 3),
        'manifest_sha256': sha256(mpath) if mpath.is_file() else None,
        'checks': CHECKS,
        'key_numbers': KEY,
        'notes': [
            'Independent recomputation from source OOF NPZ files using the frozen protocol oof_metrics; does not import analyze_fusion or threshold_postprocess.',
            'All fusion/threshold/nested numbers are exploratory seed42 in-sample or fold-nested analyses; see REPORT.md and candidate_shortlist.json for the no-confirmed-candidate conclusion.',
            'manifest excludes manifest_sha256.json and this verification_summary.json; all other postprocess files are hashed.',
        ],
    }
    dump_json(summary, HERE / 'verification_summary.json')
    print('VERIFICATION', status, f'{n_pass}/{n_total} checks passed; failed={n_fail}; duration={summary["duration_sec"]}s', flush=True)
    if n_fail:
        print('FAILED IDS:', [c['id'] for c in CHECKS if not c['passed']], flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
