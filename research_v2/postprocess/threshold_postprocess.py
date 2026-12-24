#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""task-18 supplementary: class-prior logit-bias ('threshold') postprocessing exploration.

All numbers are seed42 OOF, in-sample exploratory. A class-prior bias
    score_c = log(p_c) - gamma * log(prior_c),   prior_c = OOF empirical freq.
is a one-parameter class-specific threshold shift. gamma=0 is the identity.
gamma>0 penalises frequent classes (raises their effective threshold, favouring rare);
gamma<0 boosts frequent classes (favours accuracy). A single gamma is shared by all
classes: not a per-class free threshold fit.
"""
import json, csv, hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROTO = HERE.parent / 'protocol'
import sys
sys.path.insert(0, str(PROTO))
import oof_metrics as om

MLP_OOF = HERE.parent / 'mlp' / 'oof'
SEED = 42
GAMMAS = [round(-1.0 + 0.05 * i, 2) for i in range(41)]  # -1.00 .. 1.00
GAMMAS_FUSED = [round(-0.5 + 0.05 * i, 2) for i in range(15)]  # -0.50 .. 0.20
W_GRID = [round(0.05 * i, 2) for i in range(21)]


def utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def load():
    zb = np.load(MLP_OOF / 'baseline_seed42.npz')
    za = np.load(MLP_OOF / 'alpha0.50_seed42.npz')
    y = zb['y_true'].astype(np.int64)
    fold = zb['fold'].astype(np.int64)
    assert np.array_equal(y, za['y_true']) and np.array_equal(fold, za['fold'])
    assert np.array_equal(zb['row_indices'], za['row_indices'])
    pb = zb['probs'].astype(np.float64)
    pa = za['probs'].astype(np.float64)
    prior = np.bincount(y, minlength=8) / float(len(y))
    return y, fold, pb, pa, prior


def bias_predict(p, gamma, prior):
    # identity at gamma=0; gamma is one shared scalar
    return (np.log(p) - gamma * np.log(prior)).argmax(1)


def build_threshold_scan(y, fold, pb, pa, prior, base_summary):
    # configs: baseline alone, alpha0.50 alone, and exploratory fused prob w=0.60
    p_fused = 0.40 * pb + 0.60 * pa
    configs = [('baseline', pb, GAMMAS, None),
               ('alpha0.50', pa, GAMMAS, None),
               ('fused_prob_w0.60', p_fused, GAMMAS_FUSED, 0.60)]
    out = {'schema': 'v2-postprocess-threshold-prior-bias-v1', 'generated_utc': utc_now(), 'seed': SEED,
           'unit': 'MLP frame instance (N=28284), seed42 OOF; same candidate family weight grid as fusion analysis',
           'family_definition': 'score_c = log(p_c) - gamma * log(prior_c); argmax_c score_c; prior_c = empirical OOF class frequency; gamma=0 identity; one shared scalar gamma (not per-class free thresholds)',
           'prior': [float(x) for x in prior], 'prior_class_names': om.CLASS_NAMES,
           'gamma_grid_main': GAMMAS, 'gamma_grid_fused': GAMMAS_FUSED,
           'caveat': 'Exploratory in-sample scan over the same seed42 OOF used to choose the values; gate passes here are screening only, not independent validation; multiple comparisons; threshold selection via fold-nested selection is itself OOF meta-selection with base-model leakage.',
           'configs': {}}
    for cfg, p, gammas, w in configs:
        rows = []
        for gamma in gammas:
            s = om.summarize_oof(y, bias_predict(p, gamma, prior), fold)
            g = om.gate_assessment(s, base_summary)
            rows.append({'config': cfg, 'fused_weight_w': w, 'gamma': gamma,
                         'accuracy_pct': round(s['pooled']['accuracy'] * 100, 6),
                         'macro_f1_pct': round(s['pooled']['macro_f1'] * 100, 6),
                         'mean_fold_macro_f1_pct': round(s['mean_fold_macro_f1'] * 100, 6),
                         'gate_pass': bool(g['gate_pass']), 'gate': g, 'summary': s})
        by_mf = max(rows, key=lambda r: (r['mean_fold_macro_f1_pct'], r['macro_f1_pct'], r['accuracy_pct'], -abs(r['gamma'])))
        passes = [r['gamma'] for r in rows if r['gate_pass']]
        out['configs'][cfg] = {'gamma_grid': gammas, 'rows': rows, 'pass_gammas': passes,
                               'best_by_mean_fold': {'gamma': by_mf['gamma'], 'accuracy_pct': by_mf['accuracy_pct'], 'macro_f1_pct': by_mf['macro_f1_pct'], 'mean_fold_macro_f1_pct': by_mf['mean_fold_macro_f1_pct'], 'gate_pass': by_mf['gate_pass']}}
        print(cfg, 'pass gammas', passes, 'best meanfold', by_mf['gamma'], by_mf['mean_fold_macro_f1_pct'])
    return out


def nested_weight_gamma(y, fold, pb, pa, prior, base_summary):
    """LOFO meta-selection over (prob-fusion w, prior-bias gamma), 21*15=315 candidates."""
    preds = {}
    for w in W_GRID:
        p = (1.0 - w) * pb + w * pa
        for gamma in GAMMAS_FUSED:
            preds[(w, gamma)] = bias_predict(p, gamma, prior)
    held = {}
    for k in range(3):
        mask = fold != k
        best = None
        for w in W_GRID:
            for gamma in GAMMAS_FUSED:
                s = om.summarize_oof(y[mask], preds[(w, gamma)][mask], fold[mask])
                key = (s['mean_fold_macro_f1'], s['pooled']['macro_f1'], s['pooled']['accuracy'], -w, -gamma)
                if best is None or key > best[0]:
                    best = (key, w, gamma, s)
        _, w, gamma, s = best
        held[str(k)] = {'heldout_fold': k, 'selection_folds': [j for j in range(3) if j != k],
                        'selected': {'method': 'prob', 'weight': w, 'gamma': gamma},
                        'selection_metrics': s}
    yp = np.empty(len(y), dtype=np.int64)
    choice = {}
    for k in range(3):
        c = held[str(k)]['selected']; choice[str(k)] = c
        yp[fold == k] = preds[(c['weight'], c['gamma'])][fold == k]
    ag = om.summarize_oof(y, yp, fold)
    gate = om.gate_assessment(ag, base_summary)
    print('nested (w,gamma) choice', choice)
    print('nested agg', ag['pooled']['accuracy'] * 100, ag['pooled']['macro_f1'] * 100, ag['mean_fold_macro_f1'] * 100, gate['gate_pass'])
    return {'rule': 'held-out fold k: argmax selection-fold mean-fold macro-F1 over prob-fusion weight w in 0..1 step .05 and prior-bias gamma in [-.50,.20] step .05; ties pooled F1, accuracy, smaller w, smaller gamma',
            'n_candidates': len(W_GRID) * len(GAMMAS_FUSED), 'held_out_folds': held,
            'choice_by_fold': choice, 'aggregate_summary': ag, 'gate': gate}


def main():
    y, fold, pb, pa, prior = load()
    base_summary = om.summarize_oof(y, pb.argmax(1), fold)
    scan = build_threshold_scan(y, fold, pb, pa, prior, base_summary)
    nested = nested_weight_gamma(y, fold, pb, pa, prior, base_summary)
    out = {'scan': scan, 'nested_weight_gamma_selection': nested,
           'conclusion': 'One shared prior-bias gamma applied to baseline or alpha0.50 does not produce a gate pass in the main scans. Small negative gamma applied to the post-hoc fused prob w=.60 candidate can repair accuracy, but that adds another post-hoc knob and the fold-nested (w,gamma) selection fails gate (dmean<2, accuracy drop>1pp). Report as negative/exploratory; no reliable threshold candidate.'}
    with open(HERE / 'threshold_postprocess.json', 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    # flat CSV of the scan rows (not nested details)
    with open(HERE / 'threshold_scan.csv', 'w', encoding='utf-8', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['config', 'fused_weight_w', 'gamma', 'accuracy_pct', 'macro_f1_pct', 'mean_fold_macro_f1_pct', 'gate_pass'])
        for cfg, v in scan['configs'].items():
            for r in v['rows']:
                wr.writerow([cfg, r['fused_weight_w'], r['gamma'], r['accuracy_pct'], r['macro_f1_pct'], r['mean_fold_macro_f1_pct'], r['gate_pass']])
    print('wrote threshold_postprocess.json / threshold_scan.csv')


if __name__ == '__main__':
    main()