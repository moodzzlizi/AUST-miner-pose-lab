#!/usr/bin/env python
"""Recompute baseline AUG OOF predictions from existing checkpoints (read-only).

Sources (never modified):
  seed42: tuning_v3/cv_grid1/AUG/fold{0,1,2}
  seed43/44: tuning_v3/cv_grid2/AUG/seed{43,44}/fold{0,1,2}
Writes only under research_v2/stgcn/baseline/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from oof_utils import (TUNING, FOLDS_DIR, predict_val, assert_matches_recorded,  # noqa: E402
                        save_run_oof, pool_predictions, save_pooled)

OUT = HERE / 'baseline'
SEEDS = [42, 43, 44]


def baseline_run_dir(seed: int, fold: int) -> Path:
    if seed == 42:
        return TUNING / 'cv_grid1' / 'AUG' / f'fold{fold}'
    return TUNING / 'cv_grid2' / 'AUG' / f'seed{seed}' / f'fold{fold}'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    grid2 = json.loads((TUNING / 'grid2_summary.json').read_text(encoding='utf-8'))['AUG']
    seeds_out = {}
    for seed in SEEDS:
        t0 = time.time()
        preds = []
        for fold in range(3):
            rd = baseline_run_dir(seed, fold)
            ckpt = rd / 'best_model.pth'
            pred = predict_val(ckpt, FOLDS_DIR / f'fold{fold}', device='cuda', batch_size=32)
            assert_matches_recorded(pred, rd / 'metrics.json')
            pred['fold'] = fold
            out_fold = OUT / f'seed{seed}' / f'fold{fold}'
            save_run_oof(out_fold, pred, fold)
            preds.append(pred)
            print(f'[baseline seed{seed} fold{fold}] best_epoch={pred["best_epoch"]} '
                  f'acc={pred["metrics"]["accuracy"]:.6f} macro_f1={pred["metrics"]["macro_f1"]:.6f} '
                  f'(matches recorded best_val)', flush=True)
        class_names = preds[0]['class_names']
        pooled = pool_predictions(preds, class_names)
        doc = save_pooled(pooled, OUT / f'seed{seed}', class_names)
        # cross-check against cv_grid2 summary confusion matrix and accuracy
        gs = grid2['seeds'][str(seed)]
        cm = np.asarray(pooled['pooled']['confusion_matrix'])
        cm_ok = cm.tolist() == gs['conf']
        acc_ok = abs(pooled['pooled']['accuracy'] - float(gs['acc'])) < 1e-9
        print(f'[baseline seed{seed}] pooled acc={pooled["pooled"]["accuracy"]:.6f} '
              f'macro_f1={pooled["pooled"]["macro_f1"]:.6f} | grid2 conf_match={cm_ok} acc_match={acc_ok}', flush=True)
        if not (cm_ok and acc_ok):
            raise AssertionError(f'baseline seed{seed} does not match cv_grid2 summary')
        seeds_out[str(seed)] = {
            'pooled_accuracy': float(pooled['pooled']['accuracy']),
            'pooled_macro_f1': float(pooled['pooled']['macro_f1']),
            'per_fold_macro_f1': [f['macro_f1'] for f in pooled['per_fold']],
            'per_fold_accuracy': [f['accuracy'] for f in pooled['per_fold']],
            'per_class_f1': [c['f1'] for c in pooled['pooled']['per_class']],
            'per_class_recall': [c['recall'] for c in pooled['pooled']['per_class']],
            'per_class_precision': [c['precision'] for c in pooled['pooled']['per_class']],
            'pooled_confusion_matrix': pooled['pooled']['confusion_matrix'],
            'grid2_summary_match': True,
            'elapsed_s': round(time.time() - t0, 2),
        }
        print(f'  per-fold macro_f1={seeds_out[str(seed)]["per_fold_macro_f1"]} elapsed={time.time()-t0:.1f}s', flush=True)
    f1s = np.array([seeds_out[str(s)]['pooled_macro_f1'] for s in SEEDS])
    accs = np.array([seeds_out[str(s)]['pooled_accuracy'] for s in SEEDS])
    summary = {
        'format': 'v2-stgcn-baseline-aug-oof-v1',
        'description': 'AUG baseline (seed42/43/44) OOF recomputed from existing best checkpoints; no retraining.',
        'source_runs': {str(s): [str(baseline_run_dir(s, f)) for f in range(3)] for s in SEEDS},
        'seeds': seeds_out,
        'three_seed': {
            'pooled_macro_f1_mean': float(f1s.mean()), 'pooled_macro_f1_sd_sample': float(f1s.std(ddof=1)),
            'pooled_accuracy_mean': float(accs.mean()), 'pooled_accuracy_sd_sample': float(accs.std(ddof=1)),
        },
        'frozen_reference': {'pooled_macro_f1_mean': 0.3798, 'sd': 0.0129, 'accuracy_mean': 0.6136, 'accuracy_sd': 0.0146},
    }
    (OUT / 'baseline_oof_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary['three_seed'], ensure_ascii=False, indent=2))
    print('[baseline] wrote', OUT / 'baseline_oof_summary.json')


if __name__ == '__main__':
    main()
