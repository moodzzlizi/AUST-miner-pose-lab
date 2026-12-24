#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Task-18: OOF probability / logit fusion grids and fold-nested meta-selection.

Everything here is exploratory (same-OOF selection / meta-learning).  No result
in this file is an independent generalization estimate.  Reads only existing
artifacts and writes only under research_v2/postprocess/.
"""
from __future__ import annotations

import os
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
import sys
sys.dont_write_bytecode = True

import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
MLP_DIR = RESEARCH / 'mlp'
STGCN_DIR = RESEARCH / 'stgcn'
PROTOCOL_DIR = RESEARCH / 'protocol'
sys.path.insert(0, str(PROTOCOL_DIR))
import oof_metrics as om  # noqa: E402

W_GRID = [round(0.05 * i, 2) for i in range(21)]
METHODS = ['prob', 'logprob', 'rawlogit']
METHOD_ORDER = {m: i for i, m in enumerate(METHODS)}
MLP_CONFIGS = ['baseline', 'alpha0.50', 'alpha0.75', 'alpha1.00']
MLP_PAIRS = ['alpha0.50', 'alpha0.75', 'alpha1.00']
STGCN_CONFIGS = ['baseline', 'alpha0.50', 'alpha0.75', 'alpha1.00']
STGCN_PAIRS = ['alpha0.50', 'alpha0.75', 'alpha1.00']
SEED = 42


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


def pct(x):
    return float(x) * 100.0


def compact_summary(s):
    """JSON-friendly subset of oof_metrics.summarize_oof (percent units)."""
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


def assess_subset(cand_s, base_s):
    """Gate-style assessment on a 2-fold selection subset (same thresholds).

    This is NOT the protocol gate (which needs the 3 held-out folds); it is used
    only to ask whether a candidate is eligible when selected on two folds.
    """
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
    pc_delta = {n: {'f1_delta_pp': pct(cpc[n]['f1'] - bpc[n]['f1']), 'recall_delta_pp': pct(cpc[n]['recall'] - bpc[n]['recall'])}
                for n in om.CLASS_NAMES}
    rare = [n for n in om.RARE_CLASSES if pc_delta[n]['f1_delta_pp'] >= om.GATE['rare_class_f1_gain_pp_min'] and pc_delta[n]['recall_delta_pp'] > 0]
    crit = {
        'mean_fold_macro_f1_gain_pp_ge_2': bool(mfg >= om.GATE['mean_fold_macro_f1_gain_pp_min']),
        'pooled_macro_f1_gain_pp_ge_2': bool(pg >= om.GATE['pooled_macro_f1_gain_pp_min']),
        'majority_of_selection_folds_improved': bool(len(improved) > len(folds) / 2.0),
        'accuracy_drop_pp_le_1': bool(ad >= -om.GATE['accuracy_drop_pp_max']),
        'at_least_one_rare_class_clearly_improved': bool(len(rare) > 0),
    }
    return {
        'note': 'gate-style criteria computed on selection folds only (N=2); not the protocol gate',
        'mean_fold_macro_f1_gain_pp': mfg,
        'pooled_macro_f1_gain_pp': pg,
        'pooled_accuracy_delta_pp': ad,
        'fold_macro_f1_delta_pp': fold_delta,
        'folds_improved': improved,
        'n_folds_improved': len(improved),
        'rare_classes_improved': rare,
        'criteria': crit,
        'gate_pass_on_selection': bool(all(crit.values())),
    }


def _ordered_candidates():
    return [(m, w) for m in METHODS for w in W_GRID]


def _cand_dict(c):
    return {'method': c[0], 'weight': float(c[1])}


def _cand_key(c, ss):
    # Primary rule: max selection mean-fold macro-F1; then pooled macro-F1, accuracy,
    # then prefer probability averaging, then smaller w (all deterministic).
    return (round(float(ss['mean_fold_macro_f1']), 12),
            round(float(ss['pooled']['macro_f1']), 12),
            round(float(ss['pooled']['accuracy']), 12),
            -METHOD_ORDER[c[0]], -float(c[1]))


def _heldout_metrics(y, fold, held, p, base_pred):
    h = fold == held
    cm = om.compute_metrics(y[h], p[h], class_names=om.CLASS_NAMES)
    bm = om.compute_metrics(y[h], base_pred[h], class_names=om.CLASS_NAMES)
    return {
        'accuracy_pct': pct(cm['accuracy']), 'macro_f1_pct': pct(cm['macro_f1']),
        'baseline_accuracy_pct': pct(bm['accuracy']), 'baseline_macro_f1_pct': pct(bm['macro_f1']),
        'delta_accuracy_pp': pct(cm['accuracy'] - bm['accuracy']),
        'delta_macro_f1_pp': pct(cm['macro_f1'] - bm['macro_f1']),
    }


def run_nested_selection(y, fold, cands, get_pred, base_pred, base_full_s, dataset_name):
    """Leave-one-fold-out meta-selection using existing OOF predictions.

    Rule A (primary): argmax selection-fold mean-fold macro-F1 (ties as _cand_key).
    Rule B: among candidates passing all gate-style criteria on the two selection
            folds, argmax selection mean-fold macro-F1; if none eligible, fall back
            to the untouched baseline (prob weight 0.0) for the held-out fold.
    Rule C (post-hoc sensitivity): allow only candidates whose selection-fold
            pooled accuracy drop is <=1pp, then argmax selection mean-fold macro-F1.
    """
    fold_ids = sorted(int(x) for x in np.unique(fold))
    held_out = {}
    choices_A, choices_B, choices_C = {}, {}, {}
    fallback_B = {}
    for held in fold_ids:
        sel_folds = [f for f in fold_ids if f != held]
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
        best = max(rows, key=lambda r: _cand_key(r[0], r[1]))
        best_elig = max(eligible, key=lambda r: _cand_key(r[0], r[1])) if eligible else None
        best_acc = max(acc_eligible, key=lambda r: _cand_key(r[0], r[1]))
        cA, ssA, gsA = best
        cC, ssC, gsC = best_acc
        choices_A[held] = cA; choices_C[held] = cC
        if best_elig is None:
            choices_B[held] = ('prob', 0.0); fallback_B[held] = True
            selB = {'selected': _cand_dict(('prob', 0.0)), 'fallback_baseline': True, 'selection_metrics': None}
        else:
            cB, ssB, gsB = best_elig
            choices_B[held] = cB; fallback_B[held] = False
            selB = {'selected': _cand_dict(cB), 'fallback_baseline': False,
                    'selection_metrics': compact_summary(ssB), 'selection_gate_like': gsB}
        top5 = sorted(rows, key=lambda r: _cand_key(r[0], r[1]), reverse=True)[:5]
        held_out[str(held)] = {
            'heldout_fold': held, 'selection_folds': sel_folds,
            'n_candidates': len(cands),
            'n_eligible_gate_pass_on_selection': len(eligible),
            'n_accuracy_constrained': len(acc_eligible),
            'rule_A_primary': {
                'selected': _cand_dict(cA),
                'selection_metrics': compact_summary(ssA),
                'selection_gate_like': gsA,
                'heldout_metrics': _heldout_metrics(y, fold, held, get_pred(cA), base_pred),
            },
            'rule_B_gate_constrained': selB,
            'rule_B_heldout_metrics': _heldout_metrics(y, fold, held, get_pred(choices_B[held]), base_pred),
            'rule_C_accuracy_constrained_posthoc': {
                'selected': _cand_dict(cC),
                'selection_metrics': compact_summary(ssC),
                'selection_gate_like': gsC,
                'heldout_metrics': _heldout_metrics(y, fold, held, get_pred(cC), base_pred),
            },
            'top5_by_selection_meanfold': [
                {'method': r[0][0], 'weight': float(r[0][1]),
                 'selection_mean_fold_macro_f1_pct': pct(r[1]['mean_fold_macro_f1']),
                 'selection_pooled_macro_f1_pct': pct(r[1]['pooled']['macro_f1']),
                 'selection_accuracy_pct': pct(r[1]['pooled']['accuracy']),
                 'selection_gate_like_pass': bool(r[2]['gate_pass_on_selection'])} for r in top5
            ],
        }
        print(f'  {dataset_name} held={held}: A={cA} (selection meanfold {pct(ssA["mean_fold_macro_f1"]):.3f}), eligible={len(eligible)}, B={choices_B[held]}, C={cC}', flush=True)

    def aggregate(choices, fallback=None):
        yp = np.empty(len(y), dtype=np.int64)
        for f, c in choices.items():
            yp[fold == f] = get_pred(c)[fold == f]
        s = om.summarize_oof(y, yp, fold)
        g = om.gate_assessment(s, base_full_s)
        out = {
            'choice_by_fold': {str(f): {**_cand_dict(c), 'fallback_baseline': bool(fallback and fallback.get(f, False))} for f, c in choices.items()},
            'summary': compact_summary(s),
            'gate': g,
        }
        return out

    return {
        'schema': 'v2-postprocess-fold-nested-selection-v1',
        'dataset': dataset_name,
        'seed': SEED,
        'candidate_family': {'n_candidate_entries': len(cands), 'methods': METHODS, 'weight_grid': W_GRID,
                             'note': 'logprob and rawlogit are mathematically the same decision rule when prob=softmax(logits); they are not independent hypotheses'},
        'methodology': {
            'type': 'leave-one-fold-out meta-selection using existing OOF predictions (NOT strict nested CV; OOF base models for the two selection folds were trained on data that includes the held-out fold); exploratory only',
            'rule_A_primary': 'for each held-out fold choose candidate maximizing mean-fold macro-F1 on the other two folds; tie: pooled macro-F1, pooled accuracy, prob<logprob<rawlogit, smaller w',
            'rule_B': 'on the two selection folds require all gate-style criteria (mean-fold F1 +2pp, pooled F1 +2pp, both folds improved, Acc drop <=1pp, >=1 rare class F1 +5pp & recall>0); if none eligible use baseline (prob w=0) for heldout fold',
            'rule_C_posthoc_sensitivity': 'require selection-fold pooled accuracy drop <=1pp, then argmax selection mean-fold macro-F1; introduced post hoc, report as sensitivity only',
            'heldout_evaluation': 'candidate selected only from the other two folds is applied to the held-out fold; per-fold OOF metrics are then aggregated (pooled and mean-fold) and run through om.gate_assessment against the same-fold seed42 baseline',
        },
        'held_out_folds': held_out,
        'aggregates': {
            'rule_A_primary': aggregate(choices_A),
            'rule_B_gate_constrained_fallback_baseline': aggregate(choices_B, fallback_B),
            'rule_C_accuracy_constrained_posthoc': aggregate(choices_C),
        },
    }


def grid_row(pair_id, pair_label, config, method, w, s, g):
    cm = compact_summary(s)
    return {
        'pair': pair_id, 'pair_label': pair_label, 'dataset': config,'method': method, 'weight': float(w),
        'summary': cm, 'gate': g,
    }


def csv_flat_row(r):
    s = r['summary']; g = r['gate']
    row = {
        'dataset': r['dataset'], 'pair': r['pair'], 'method': r['method'], 'weight': r['weight'],
        'n_samples': s['n_samples'], 'accuracy_pct': s['accuracy_pct'], 'macro_f1_pct': s['macro_f1_pct'],
        'macro_precision_pct': s['macro_precision_pct'], 'macro_recall_pct': s['macro_recall_pct'],
        'mean_fold_macro_f1_pct': s['mean_fold_macro_f1_pct'], 'sd_fold_macro_f1_pp': s['sd_fold_macro_f1_pp'],
        'mean_fold_accuracy_pct': s['mean_fold_accuracy_pct'],
        'delta_mean_fold_macro_f1_pp': g['mean_fold_macro_f1_gain_pp'], 'delta_pooled_macro_f1_pp': g['pooled_macro_f1_gain_pp'],
        'delta_accuracy_pp': g['pooled_accuracy_delta_pp'], 'folds_improved': ';'.join(str(x) for x in g['folds_improved']),
        'n_folds_improved': g['n_folds_improved'], 'rare_classes_improved': ';'.join(g['rare_classes_improved']),
        'gate_pass': g['gate_pass'],
        'criterion_mean': g['criteria']['mean_fold_macro_f1_gain_pp_ge_2'],
        'criterion_pooled': g['criteria']['pooled_macro_f1_gain_pp_ge_2'],
        'criterion_folds': g['criteria']['at_least_2_of_3_folds_improved'],
        'criterion_accuracy': g['criteria']['accuracy_drop_pp_le_1'],
        'criterion_rare': g['criteria']['at_least_one_rare_class_clearly_improved'],
    }
    for f in ('0', '1', '2'):
        row[f'fold{f}_macro_f1_pct'] = s['per_fold'][f]['macro_f1_pct']
        row[f'fold{f}_accuracy_pct'] = s['per_fold'][f]['accuracy_pct']
        row[f'fold{f}_macro_f1_delta_pp'] = g['fold_macro_f1_delta_pp'][f]
    pc = {c['class_name']: c for c in s['per_class']}
    for n in om.CLASS_NAMES:
        row[f'f1_{n}_pct'] = pc[n]['f1_pct']
        row[f'recall_{n}_pct'] = pc[n]['recall_pct']
        row[f'f1_delta_{n}_pp'] = g['per_class_delta'][n]['f1_delta_pp']
        row[f'recall_delta_{n}_pp'] = g['per_class_delta'][n]['recall_delta_pp']
    return row


def write_grid_csv(rows, path):
    flat = [csv_flat_row(r) for r in rows]
    cols = list(flat[0].keys())
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader(); w.writerows(flat)


def load_mlp():
    zl = np.load(HERE / 'mlp_oof_logits_seed42.npz', allow_pickle=True)
    n = int(zl['y_true'].shape[0])
    assert n == 28284
    assert np.array_equal(zl['row_indices'], np.arange(n))
    y = zl['y_true'].astype(np.int64); fold = zl['fold'].astype(np.int64)
    probs, logits = {}, {}
    base_z = np.load(MLP_DIR / 'oof' / 'baseline_seed42.npz', allow_pickle=True)
    order0 = np.argsort(base_z['row_indices'])
    assert np.array_equal(base_z['row_indices'][order0], np.arange(n))
    clip_ids = base_z['clip_ids'][order0]
    checks = {'n_samples': n, 'fold_sizes': [int(x) for x in np.bincount(fold)], 'row_order': 'row_indices == 0..28283 in every MLP OOF file',
              'y_true_equal_all_configs': True, 'fold_equal_all_configs': True, 'clip_ids_equal_all_configs': True,
              'argmax_probs_equals_y_pred_all_configs': True, 'softmax_logits_argmax_matches_stored_y_pred': True,
              'prob_sum_max_abs_error': {}, 'softmax_logits_vs_stored_probs_max_abs_diff': {}}
    for cfg in MLP_CONFIGS:
        z = np.load(MLP_DIR / 'oof' / f'{cfg}_seed{SEED}.npz', allow_pickle=True)
        o = np.argsort(z['row_indices']); assert np.array_equal(z['row_indices'][o], np.arange(n))
        assert np.array_equal(z['y_true'][o], y); assert np.array_equal(z['fold'][o], fold)
        assert np.array_equal(z['clip_ids'][o], clip_ids)
        p = z['probs'][o].astype(np.float64); lg = zl[f'logits_{cfg}'].astype(np.float64)
        assert np.array_equal(p.argmax(1), z['y_pred'][o])
        sm = softmax(lg)
        assert np.array_equal(sm.argmax(1), z['y_pred'][o])
        checks['prob_sum_max_abs_error'][cfg] = float(np.abs(p.sum(1) - 1.0).max())
        checks['softmax_logits_vs_stored_probs_max_abs_diff'][cfg] = float(np.abs(sm - p).max())
        probs[cfg] = p; logits[cfg] = lg
    return {'y': y, 'fold': fold, 'clip_ids': clip_ids, 'probs': probs, 'logits': logits, 'checks': checks}


def blend_mlp(d, base_cfg, cand_cfg, method, w):
    pb, pc = d['probs'][base_cfg], d['probs'][cand_cfg]
    lb, lc = d['logits'][base_cfg], d['logits'][cand_cfg]
    if method == 'prob':
        return (1.0 - w) * pb + w * pc
    if method == 'logprob':
        return softmax((1.0 - w) * np.log(pb) + w * np.log(pc))
    if method == 'rawlogit':
        return softmax((1.0 - w) * lb + w * lc)
    raise ValueError(method)


def load_stgcn():
    probs, logits, ys, folds = {}, {}, {}, {}
    checks = {'n_samples': 0, 'fold_sizes': None, 'class_names': om.CLASS_NAMES,
              'clip_name_order_equal_all_configs': True, 'y_true_equal_all_configs': True, 'fold_equal_all_configs': True,
              'argmax_probs_equals_y_pred_all_configs': True, 'prob_sum_max_abs_error': {},
              'softmax_logits_vs_stored_probs_max_abs_diff': {}}
    for cfg in STGCN_CONFIGS:
        ps, ls, yss, fss, nlist, prdlist = [], [], [], [], [], []
        for f in (0, 1, 2):
            d = (STGCN_DIR / 'baseline' / f'seed{SEED}' if cfg == 'baseline' else STGCN_DIR / 'runs' / f'seed{SEED}' / cfg) / f'fold{f}'
            z = np.load(d / 'oof_prob.npz', allow_pickle=True)
            assert z['prob'].shape[1] == 8
            assert np.array_equal(z['prob'].argmax(1), z['y_pred'])
            assert z['class_names'].tolist() == om.CLASS_NAMES
            assert np.array_equal(z['fold'], np.full(len(z['y_true']), f, dtype=z['fold'].dtype))
            nlist.append(z['clip_name']); prdlist.append(z['y_pred'].astype(np.int64))
            ps.append(z['prob'].astype(np.float64)); ls.append(z['logits'].astype(np.float64))
            yss.append(z['y_true'].astype(np.int64)); fss.append(z['fold'].astype(np.int64))
        p = np.concatenate(ps); lg = np.concatenate(ls); yy = np.concatenate(yss); ff = np.concatenate(fss)
        names = np.concatenate(nlist); prd = np.concatenate(prdlist)
        if not probs:
            checks['n_samples'] = int(len(yy)); checks['fold_sizes'] = [int(x) for x in np.bincount(ff)]
            checks['class_support'] = [int(x) for x in np.bincount(yy, minlength=8)]
            base_names, base_yy, base_ff = names, yy, ff
        else:
            assert np.array_equal(names, base_names) and np.array_equal(yy, base_yy) and np.array_equal(ff, base_ff)
        sm = softmax(lg)
        assert np.array_equal(sm.argmax(1), prd)
        checks['prob_sum_max_abs_error'][cfg] = float(np.abs(p.sum(1) - 1.0).max())
        checks['softmax_logits_vs_stored_probs_max_abs_diff'][cfg] = float(np.abs(sm - p).max())
        probs[cfg] = p; logits[cfg] = lg; ys[cfg] = yy; folds[cfg] = ff
    y = ys['baseline']; fold = folds['baseline']
    zp = np.load(STGCN_DIR / 'baseline' / f'seed{SEED}' / 'pooled_oof_prob.npz', allow_pickle=True)
    checks['pooled_oof_num_rows'] = int(len(zp['y_true']))
    checks['pooled_oof_macro_f1_pct'] = pct(om.compute_metrics(zp['y_true'], zp['y_pred'], class_names=om.CLASS_NAMES)['macro_f1'])
    checks['fold_concat_baseline_pooled_macro_f1_pct'] = pct(om.compute_metrics(y, probs['baseline'].argmax(1), class_names=om.CLASS_NAMES)['macro_f1'])
    assert abs(checks['pooled_oof_macro_f1_pct'] - checks['fold_concat_baseline_pooled_macro_f1_pct']) < 1e-9
    return {'y': y, 'fold': fold, 'probs': probs, 'logits': logits, 'checks': checks}


def blend_stgcn(d, cand_cfg, method, w):
    pb, pc = d['probs']['baseline'], d['probs'][cand_cfg]
    lb, lc = d['logits']['baseline'], d['logits'][cand_cfg]
    if method == 'prob':
        return (1.0 - w) * pb + w * pc
    if method == 'logprob':
        return softmax((1.0 - w) * np.log(pb) + w * np.log(pc))
    if method == 'rawlogit':
        return softmax((1.0 - w) * lb + w * lc)
    raise ValueError(method)


def main():
    t0 = time.perf_counter()
    mlp = load_mlp(); stg = load_stgcn()
    print('loaded MLP', mlp['y'].shape, 'STGCN', stg['y'].shape, flush=True)

    # ---------------- MLP full grid ----------------
    mlp_base = om.summarize_oof(mlp['y'], mlp['probs']['baseline'].argmax(1), mlp['fold'])
    mlp_rows = []
    for base_cfg, cand_cfg in zip(['baseline'] * 3, MLP_PAIRS):
        pair = f'{base_cfg}+{cand_cfg}'
        for method in METHODS:
            for w in W_GRID:
                p = blend_mlp(mlp, base_cfg, cand_cfg, method, w)
                pred = p.argmax(1)
                s = om.summarize_oof(mlp['y'], pred, mlp['fold'])
                g = om.gate_assessment(s, mlp_base)
                mlp_rows.append(grid_row(pair, pair, cand_cfg, method, w, s, g))
    mlp_grid = {
        'schema': 'v2-postprocess-mlp-fusion-grid-v1', 'generated_utc': utc_now(), 'seed': SEED,
        'unit': 'one MLP frame instance (N=28284); fold assignment = protocol/mlp_folds.json',
        'weight_definition': 'weight w is on the candidate (alpha) probabilities/logits; baseline weight = 1-w; w=0 is baseline, w=1 is candidate alone',
        'methods': {'prob': '(1-w)*p_base + w*p_cand', 'logprob': 'softmax((1-w)*log(p_base) + w*log(p_cand))',
                    'rawlogit': 'softmax((1-w)*logits_base + w*logits_cand); logits reconstructed from best fold checkpoints and verified in mlp_oof_logits_reconstruction.json'},
        'alignment_checks': mlp['checks'],
        'baseline_reference': compact_summary(mlp_base),
        'grid': mlp_rows,
        'caveat': 'Every row evaluates the same seed42 OOF rows that were used to choose w/method: these are in-sample exploratory numbers, not independent validation. Gate passes here are screening signals only.',
    }
    with open(HERE / 'mlp_fusion_grid.json', 'w', encoding='utf-8') as fh: json.dump(mlp_grid, fh, ensure_ascii=False, indent=1)
    write_grid_csv(mlp_rows, HERE / 'mlp_fusion_grid.csv')
    print('MLP grid rows', len(mlp_rows), flush=True)

    # MLP nested selection: primary family baseline + alpha0.50, 3 methods x 21 weights
    mlp_get = lambda c: blend_mlp(mlp, 'baseline', 'alpha0.50', c[0], c[1]).argmax(1)
    mlp_cands = _ordered_candidates()
    mlp_nested = run_nested_selection(mlp['y'], mlp['fold'], mlp_cands, mlp_get,
                                      mlp['probs']['baseline'].argmax(1), mlp_base, 'mlp_seed42_oof_28284_rows')
    mlp_nested['generated_utc'] = utc_now()
    mlp_nested['same_pair_grid_json'] = 'mlp_fusion_grid.json'
    with open(HERE / 'mlp_fold_nested_selection.json', 'w', encoding='utf-8') as fh: json.dump(mlp_nested, fh, ensure_ascii=False, indent=1)

    # ---------------- STGCN full grid ----------------
    stg_base = om.summarize_oof(stg['y'], stg['probs']['baseline'].argmax(1), stg['fold'])
    stg_rows = []
    for cand_cfg in STGCN_PAIRS:
        pair = f'baseline+{cand_cfg}'
        for method in METHODS:
            for w in W_GRID:
                p = blend_stgcn(stg, cand_cfg, method, w)
                s = om.summarize_oof(stg['y'], p.argmax(1), stg['fold'])
                g = om.gate_assessment(s, stg_base)
                stg_rows.append(grid_row(pair, pair, cand_cfg, method, w, s, g))
    stg_grid = {
        'schema': 'v2-postprocess-stgcn-fusion-grid-v1', 'generated_utc': utc_now(), 'seed': SEED,
        'unit': 'STGCN window prototype (N=1936 windows); fold assignment = same STGCN tuning_v3 folds; different M than MLP -> NOT comparable to MLP numbers',
        'weight_definition': 'w on candidate (alpha) probability/logits; baseline weight = 1-w; w=0 baseline, w=1 candidate alone',
        'methods': {'prob': '(1-w)*p_base + w*p_cand', 'logprob': 'softmax((1-w)*log(p_base) + w*log(p_cand))',
                    'rawlogit': 'softmax((1-w)*logits_base + w*logits_cand)'},
        'alignment_checks': stg['checks'],
        'baseline_reference': compact_summary(stg_base),
        'grid': stg_rows,
        'caveat': 'Exploratory: same seed42 OOF used to scan w/method; STGCN unit/window protocol differs from MLP; no seed43/44 fusion run; not an independent validation.',
    }
    with open(HERE / 'stgcn_fusion_grid.json', 'w', encoding='utf-8') as fh: json.dump(stg_grid, fh, ensure_ascii=False, indent=1)
    write_grid_csv(stg_rows, HERE / 'stgcn_fusion_grid.csv')
    print('STGCN grid rows', len(stg_rows), flush=True)

    stg_get = lambda c: blend_stgcn(stg, 'alpha0.50', c[0], c[1]).argmax(1)
    stg_nested = run_nested_selection(stg['y'], stg['fold'], _ordered_candidates(), stg_get,
                                      stg['probs']['baseline'].argmax(1), stg_base, 'stgcn_seed42_oof_1936_windows')
    stg_nested['generated_utc'] = utc_now()
    stg_nested['same_pair_grid_json'] = 'stgcn_fusion_grid.json'
    with open(HERE / 'stgcn_fold_nested_selection.json', 'w', encoding='utf-8') as fh: json.dump(stg_nested, fh, ensure_ascii=False, indent=1)

    # ---------------- equivalence of logprob and rawlogit argmax ----------------
    def equiv_summary(dataset, grid_rows):
        out = {}
        for pair in sorted(set(r['pair'] for r in grid_rows)):
            lookup = {(r['pair'], r['method'], r['weight']): r for r in grid_rows}
            n_diff_weights = []
            for w in W_GRID:
                if lookup[(pair, 'logprob', w)]['summary']['macro_f1_pct'] != lookup[(pair, 'rawlogit', w)]['summary']['macro_f1_pct']:
                    n_diff_weights.append(w)
            out[pair] = {'weights_where_logprob_and_rawlogit_metrics_differ': n_diff_weights,
                         'note': 'If prob=softmax(logits) exactly, weighted log-prob and weighted raw-logit share the same per-row additive constant -> identical argmax. Compare w=0 endpoint checks too.'}
        return out
    equiv = {'mlp': equiv_summary('mlp', mlp_rows), 'stgcn': equiv_summary('stgcn', stg_rows)}
    with open(HERE / 'logit_vs_logprob_equivalence.json', 'w', encoding='utf-8') as fh: json.dump(equiv, fh, ensure_ascii=False, indent=1)

    # ---------------- concise console digest ----------------
    for ds, rows in (('MLP', mlp_rows), ('STGCN', stg_rows)):
        print(f'=== {ds} passes by pair/method ===', flush=True)
        for pair in sorted(set(r['pair'] for r in rows)):
            for method in METHODS:
                ws = [r['weight'] for r in rows if r['pair'] == pair and r['method'] == method and r['gate']['gate_pass']]
                print(f'  {pair} {method}: {ws}', flush=True)
    for ds, nested in (('MLP', mlp_nested), ('STGCN', stg_nested)):
        print(f'=== {ds} nested aggregate ===', flush=True)
        for rk, a in nested['aggregates'].items():
            g = a['gate']; s = a['summary']
            print(f'  {rk}: choice {a["choice_by_fold"]} | acc {s["accuracy_pct"]:.4f} mf1 {s["macro_f1_pct"]:.4f} meanfold {s["mean_fold_macro_f1_pct"]:.4f} | dmean {g["mean_fold_macro_f1_gain_pp"]:+.3f} dpool {g["pooled_macro_f1_gain_pp"]:+.3f} dacc {g["pooled_accuracy_delta_pp"]:+.3f} folds {g["folds_improved"]} rare {g["rare_classes_improved"]} pass {g["gate_pass"]}', flush=True)
    print('elapsed', round(time.perf_counter() - t0, 2), 's', flush=True)


if __name__ == '__main__':
    main()

