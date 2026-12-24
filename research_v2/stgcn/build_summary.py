#!/usr/bin/env python
"""Build summary.json + CSV tables for v2-stgcn oversampling seed42 screen."""
import csv, json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs'
PROTOCOL_DIR = Path(r'D:/kuangshan/research_v2/protocol')


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def main():
    agg = json.loads((RUNS / 'seed42' / 'aggregate.json').read_text(encoding='utf-8'))
    base_sum = json.loads((HERE / 'baseline' / 'baseline_oof_summary.json').read_text(encoding='utf-8'))
    grid = json.loads((RUNS / 'seed42' / 'grid_status.json').read_text(encoding='utf-8'))
    ver = json.loads((HERE / 'sampling_verification.json').read_text(encoding='utf-8'))
    base = agg['baseline']; cn = base['class_names']; rare = agg['protocol_gate']['rare_classes']

    alphas = {}
    for k, v in agg['alphas'].items():
        g = v['gate']; pc = v['pooled']['per_class']
        per_fold = []
        for i, pf in enumerate(v['per_fold']):
            rr = v['runs'][i]
            per_fold.append({'fold': int(pf['fold']), 'n_samples': int(pf['n_samples']),
                             'accuracy': float(pf['accuracy']), 'macro_f1': float(pf['macro_f1']),
                             'baseline_accuracy': float(base['per_fold_accuracy'][i]),
                             'baseline_macro_f1': float(base['per_fold_macro_f1'][i]),
                             'macro_f1_delta_pp': float(g['fold_macro_f1_delta_pp'][str(pf['fold'])]),
                             'accuracy_delta_pp': round((float(pf['accuracy']) - float(base['per_fold_accuracy'][i])) * 100.0, 4),
                             'best_epoch': int(rr['best_epoch']), 'run_dir': rr['run_dir']})
        per_class = {}
        for i, c in enumerate(pc):
            name = c['class_name']; d = g['per_class_delta'][name]
            per_class[name] = {'f1': float(c['f1']), 'recall': float(c['recall']), 'precision': float(c['precision']),
                               'support': int(c['support']), 'baseline_f1': float(base['per_class_f1'][i]),
                               'baseline_recall': float(base['per_class_recall'][i]),
                               'baseline_precision': float(base['per_class_precision'][i]),
                               'f1_delta_pp': float(d['f1_delta_pp']), 'recall_delta_pp': float(d['recall_delta_pp']),
                               'precision_delta_pp': float(d['precision_delta_pp']),
                               'is_protocol_rare': bool(name in rare)}
        alphas[k] = {
            'alpha': float(v['alpha']),
            'pooled_accuracy': float(v['pooled']['accuracy']), 'pooled_macro_f1': float(v['pooled']['macro_f1']),
            'mean_fold_macro_f1': float(v['mean_fold_macro_f1']), 'sd_fold_macro_f1': float(v['sd_fold_macro_f1']),
            'mean_fold_accuracy': float(v['mean_fold_accuracy']), 'sd_fold_accuracy': float(v['sd_fold_accuracy']),
            'mean_fold_macro_f1_gain_pp': float(g['mean_fold_macro_f1_gain_pp']),
            'pooled_macro_f1_gain_pp': float(g['pooled_macro_f1_gain_pp']),
            'pooled_accuracy_delta_pp': float(g['pooled_accuracy_delta_pp']),
            'folds_improved': list(g['folds_improved']), 'n_folds_improved': int(g['n_folds_improved']),
            'rare_classes_improved': list(g['rare_classes_improved']),
            'gate_pass': bool(g['gate_pass']), 'criteria': g['criteria'],
            'per_fold': per_fold, 'per_class': per_class,
            'pooled_confusion_matrix': v['pooled']['confusion_matrix'],
            'gate': g,
            'paths': {'run_dirs': [r['run_dir'] for r in v['runs']],
                      'pooled_oof_prob': v['files']['pooled_oof_prob'],
                      'pooled_oof_metrics': v['files']['pooled_oof_metrics'],
                      'protocol_oof_metrics': v['files']['protocol_oof_metrics']},
        }

    base_seed42 = {'pooled_accuracy': base['pooled_accuracy'], 'pooled_macro_f1': base['pooled_macro_f1'],
                   'mean_fold_macro_f1': base['mean_fold_macro_f1'], 'mean_fold_accuracy': base['mean_fold_accuracy'],
                   'per_fold_macro_f1': base['per_fold_macro_f1'], 'per_fold_accuracy': base['per_fold_accuracy'],
                   'per_class_f1': base['per_class_f1'], 'per_class_recall': base['per_class_recall'],
                   'per_class_precision': base['per_class_precision'], 'per_class_support': base['per_class_support'],
                   'confusion_matrix': base['confusion_matrix']}

    summary = {
        'format': 'v2-stgcn-oversample-summary-v1',
        'task': 'task-13', 'owner': 'v2-stgcn',
        'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'completed_seed42_screen_negative',
        'conclusion': ('NEGATIVE seed42 screen: alpha=0.50/0.75/1.00 all fail the frozen protocol v1 gate. '
                       'Per WORKFLOW only seed42 was run; seed43/44 were not run, so there is no 3-seed mean/sd for the candidates.'),
        'test_split_used': False,
        'entrypoint': 'research_v2/stgcn/train_oversample.py',
        'orchestrator': 'research_v2/stgcn/run_grid.py',
        'aggregator': 'research_v2/stgcn/aggregate_results.py',
        'protocol': {'source': str(PROTOCOL_DIR / 'oof_metrics.py'),
                     'thresholds': agg['protocol_gate']['thresholds'],
                     'rare_classes': rare,
                     'rule': ('both pooled_macro_f1 gain and mean_fold_macro_f1 gain >= +2pp; >=2/3 folds macro-F1 improved; '
                              'pooled accuracy delta >= -1pp; >=1 protocol rare class F1 gain >= +5pp with recall delta > 0')},
        'baseline': {'seed42': base_seed42,
                     'three_seed': base_sum['three_seed'], 'frozen_reference': base_sum['frozen_reference'],
                     'note': 'AUG baseline OOF recomputed from existing best checkpoints (no retraining); seed42 used for gate.'},
        'seed42_screen': {
            'n_runs': 9, 'all_runs_returncode_zero': True,
            'max_concurrent_cuda_training_processes': 2,
            'wall_seconds': grid.get('total_wall_s'),
            'started_at': grid.get('started_at'), 'finished_at': grid.get('finished_at'),
            'run_duration_s': {k: v.get('duration_s') for k, v in grid['jobs'].items()},
            'alphas': alphas,
            'gate_passed_alphas': agg['gate_passed_alphas'],
        },
        'multi_seed': {'seed43_seed44_run': False,
                       'reason': 'seed42 screen: no alpha passed the frozen protocol gate; WORKFLOW says only passing candidates go to seed43/44.',
                       'three_seed_mean_sd': None},
        'verification': {
            'sampler_unit_tests': {'file': str(HERE / 'sampling_verification.json'), 'passed': True,
                                   'checks': ['same seed -> identical draw sequence', 'different seed/epoch differ',
                                              'alpha=1 -> expected N/8 per class', '30-epoch realized mean ~= expected draws']},
            'checkpoint_reload': {'all_9_match': True, 'max_abs_diff': 0.0},
            'oof_recomputed_matches_recorded_best_val': 'assert_matches_recorded passed for all 9 runs (accuracy, macro-F1, per-class F1, confusion matrix)',
            'oof_n_samples': 1936, 'folds': [650, 639, 647],
            'class_order_identical_to_baseline': True, 'clip_order_identical_to_baseline': True,
            'eval_batch_size': 32,
            'eval_bs_note': 'batch_size=32 reproduces recorded best_val exactly; bs=64 differs slightly (observed on seed44 fold2 in baseline OOF recompute).',
        },
        'limitations': [
            'Single-seed screen only (seed42); no seed43/44, therefore no multi-seed mean/sd and no claim beyond seed42.',
            'Frozen protocol rare-class list is [operation, tumble, climb_over]; stoop is low-support but NOT in the protocol rare-class criterion.',
            'Rare-class improvement requires F1 gain >= +5pp AND recall delta > 0 under the frozen protocol; no protocol rare class met it.',
            'Accuracy is pooled OOF accuracy delta (protocol definition). Accuracy dropped for all three alphas.',
            'Gains from alpha=0.75 (+0.76pp pooled F1) and alpha=0.5 (+0.10pp mean-fold F1) are far below the +2pp gate and come with accuracy loss >1pp.',
        ],
        'artifacts': {
            'results_md': str(HERE / 'RESULTS.md'), 'summary_json': str(HERE / 'summary.json'),
            'aggregate_json': str(RUNS / 'seed42' / 'aggregate.json'),
            'per_fold_csv': str(RUNS / 'seed42' / 'per_fold_summary.csv'),
            'per_class_csv': str(RUNS / 'seed42' / 'per_class_summary.csv'),
            'summary_table_csv': str(RUNS / 'seed42' / 'summary_table.csv'),
            'runs_root': str(RUNS), 'baseline_root': str(HERE / 'baseline'),
            'sampling_verification': str(HERE / 'sampling_verification.json'),
        },
    }
    (HERE / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    # CSV tables
    with open(RUNS / 'seed42' / 'per_fold_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['alpha', 'fold', 'n', 'accuracy', 'macro_f1', 'baseline_accuracy', 'baseline_macro_f1',
                                       'macro_f1_delta_pp', 'accuracy_delta_pp', 'best_epoch'])
        for k, v in alphas.items():
            for p in v['per_fold']:
                w.writerow([k, p['fold'], p['n_samples'], f"{p['accuracy']:.6f}", f"{p['macro_f1']:.6f}",
                            f"{p['baseline_accuracy']:.6f}", f"{p['baseline_macro_f1']:.6f}",
                            f"{p['macro_f1_delta_pp']:.3f}", f"{p['accuracy_delta_pp']:.3f}", p['best_epoch']])
    with open(RUNS / 'seed42' / 'per_class_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['alpha', 'class_name', 'is_protocol_rare', 'support', 'f1', 'recall', 'precision',
                                       'baseline_f1', 'baseline_recall', 'baseline_precision', 'f1_delta_pp', 'recall_delta_pp', 'precision_delta_pp'])
        for k, v in alphas.items():
            for name, c in v['per_class'].items():
                w.writerow([k, name, int(c['is_protocol_rare']), c['support'], f"{c['f1']:.4f}", f"{c['recall']:.4f}", f"{c['precision']:.4f}",
                            f"{c['baseline_f1']:.4f}", f"{c['baseline_recall']:.4f}", f"{c['baseline_precision']:.4f}",
                            f"{c['f1_delta_pp']:.2f}", f"{c['recall_delta_pp']:.2f}", f"{c['precision_delta_pp']:.2f}"])
    with open(RUNS / 'seed42' / 'summary_table.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['alpha', 'pooled_accuracy', 'pooled_macro_f1', 'mean_fold_macro_f1', 'mean_fold_macro_f1_gain_pp',
                                       'pooled_macro_f1_gain_pp', 'pooled_accuracy_delta_pp', 'n_folds_improved',
                                       'rare_classes_improved', 'gate_pass'])
        for k, v in alphas.items():
            w.writerow([k, f"{v['pooled_accuracy']:.6f}", f"{v['pooled_macro_f1']:.6f}", f"{v['mean_fold_macro_f1']:.6f}",
                        f"{v['mean_fold_macro_f1_gain_pp']:.2f}", f"{v['pooled_macro_f1_gain_pp']:.2f}",
                        f"{v['pooled_accuracy_delta_pp']:.2f}", v['n_folds_improved'], '|'.join(v['rare_classes_improved']), int(v['gate_pass'])])
    print('wrote summary.json and csv tables')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
