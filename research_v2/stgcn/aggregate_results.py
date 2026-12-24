#!/usr/bin/env python
"""Aggregate v2-stgcn oversampling OOF results vs same-fold AUG baseline; evaluate frozen protocol gate."""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL_DIR = Path(r'D:/kuangshan/research_v2/protocol')
PROTOCOL = PROTOCOL_DIR / 'oof_metrics.py'
STGCN_WORK = Path(r'D:/kuangshan/stgcn_work')
TUNING = STGCN_WORK / 'tuning_v3'
for p in (str(STGCN_WORK), str(TUNING), str(HERE), str(PROTOCOL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
import train_eval as te  # noqa: E402
import oof_utils as ou  # noqa: E402
import oof_metrics as pom  # noqa: E402  (frozen protocol v1)

ALPHAS = [0.5, 0.75, 1.0]
FOLDS = [0, 1, 2]
BASELINE_DIR = HERE / 'baseline'
RUNS = HERE / 'runs'


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    return {'y_true': z['y_true'].astype(np.int64), 'y_pred': z['y_pred'].astype(np.int64),
            'prob': z['prob'].astype(np.float32), 'class_names': [str(x) for x in z['class_names']],
            'clip_name': [str(x) for x in z['clip_name']] if 'clip_name' in z.files else None}


def baseline_brief(seed, doc):
    pooled = doc['pooled']; pf = doc['per_fold']
    return {
        'seed': seed,
        'pooled_accuracy': float(pooled['accuracy']),
        'pooled_macro_f1': float(pooled['macro_f1']),
        'per_fold_macro_f1': [float(x['macro_f1']) for x in pf],
        'per_fold_accuracy': [float(x['accuracy']) for x in pf],
        'mean_fold_macro_f1': float(np.mean([float(x['macro_f1']) for x in pf])),
        'mean_fold_accuracy': float(np.mean([float(x['accuracy']) for x in pf])),
        'per_class_f1': [float(c['f1']) for c in pooled['per_class']],
        'per_class_recall': [float(c['recall']) for c in pooled['per_class']],
        'per_class_precision': [float(c['precision']) for c in pooled['per_class']],
        'per_class_support': [int(c['support']) for c in pooled['per_class']],
        'confusion_matrix': pooled['confusion_matrix'],
        'class_names': doc['class_names'],
    }


def run_protocol_gate(cand_paths, base_paths, out_path):
    cmd = [sys.executable, str(PROTOCOL), '--npz', *cand_paths, '--baseline', *base_paths, '--out', str(out_path)]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'protocol gate failed rc={proc.returncode}: {proc.stderr[-2000:]}')
    return json.loads(Path(out_path).read_text(encoding='utf-8')), proc.stdout.strip()


def aggregate_alpha(seed, alpha, baseline):
    adir = RUNS / f'seed{seed}' / f'alpha{alpha:.2f}'
    preds = []
    runs_info = []
    for fold in FOLDS:
        rdir = adir / f'fold{fold}'
        npz = load_npz(rdir / 'oof_prob.npz')
        bl = load_npz(BASELINE_DIR / f'seed{seed}' / f'fold{fold}' / 'oof_prob.npz')
        assert npz['class_names'] == bl['class_names'] == baseline['class_names'], 'class names mismatch'
        assert np.array_equal(npz['clip_name'], bl['clip_name']), f'clip order mismatch fold{fold}'
        assert np.array_equal(npz['y_true'], bl['y_true']), f'y_true mismatch fold{fold}'
        mj = json.loads((rdir / 'metrics.json').read_text(encoding='utf-8'))
        om = json.loads((rdir / 'oof_metrics.json').read_text(encoding='utf-8'))
        m = te.classification_metrics(npz['y_true'], npz['y_pred'], npz['class_names'])
        assert abs(m['accuracy'] - om['metrics']['accuracy']) < 1e-12
        assert abs(m['macro_f1'] - om['metrics']['macro_f1']) < 1e-12
        assert om['metrics']['confusion_matrix'] == m['confusion_matrix']
        assert abs(m['accuracy'] - mj['best_val']['accuracy']) < 1e-12
        assert abs(m['macro_f1'] - mj['best_val']['macro_f1']) < 1e-12
        assert mj['reload_check']['metrics_match'] is True
        assert mj['fold'] == fold and mj['seed'] == seed and abs(mj['alpha'] - alpha) < 1e-12
        assert mj['sampling']['alpha'] == alpha
        assert mj['test_split_used_in_training_or_selection'] is False
        preds.append({'y_true': npz['y_true'], 'y_pred': npz['y_pred'], 'prob': npz['prob'],
                      'metrics': m, 'fold': fold, 'class_names': npz['class_names']})
        runs_info.append({'fold': fold, 'run_dir': str(rdir), 'best_epoch': int(mj['best_epoch']),
                          'val_macro_f1': float(mj['best_val']['macro_f1']),
                          'val_accuracy': float(mj['best_val']['accuracy']),
                          'oof_macro_f1': float(m['macro_f1']), 'oof_accuracy': float(m['accuracy']),
                          'n_samples': int(len(npz['y_true'])),
                          'checkpoint': str(rdir / 'best_model.pth'),
                          'log': str(RUNS / f'seed{seed}' / 'logs' / f'alpha{alpha:.2f}_fold{fold}.log')})
    pooled = ou.pool_predictions(preds, baseline['class_names'])
    ou.save_pooled(pooled, adir, baseline['class_names'])
    import csv
    with open(adir / 'pooled_oof_predictions.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['fold', 'index_within_fold', 'y_true', 'y_pred'] + [f'prob_{i}' for i in range(len(baseline['class_names']))])
        for pr in preds:
            for i in range(len(pr['y_true'])):
                w.writerow([pr['fold'], i, int(pr['y_true'][i]), int(pr['y_pred'][i])] + [f'{float(p):.8f}' for p in pr['prob'][i]])

    # ---- frozen protocol v1 gate: pooled + mean-fold dual aggregate ----
    cand_paths = [str(adir / f'fold{f}' / 'oof_prob.npz') for f in FOLDS]
    base_paths = [str(BASELINE_DIR / f'seed{seed}' / f'fold{f}' / 'oof_prob.npz') for f in FOLDS]
    pdoc, pstdout = run_protocol_gate(cand_paths, base_paths, adir / 'protocol_oof_metrics.json')
    gate = pdoc['gate']
    assert abs(pdoc['pooled']['accuracy'] - pooled['pooled']['accuracy']) < 1e-12
    assert abs(pdoc['pooled']['macro_f1'] - pooled['pooled']['macro_f1']) < 1e-12
    assert abs(pdoc['mean_fold_macro_f1'] - float(np.mean([float(x['macro_f1']) for x in pooled['per_fold']]))) < 1e-12

    rec = {
        'alpha': alpha, 'seed': seed,
        'runs': runs_info,
        'pooled': {'accuracy': float(pooled['pooled']['accuracy']), 'macro_f1': float(pooled['pooled']['macro_f1']),
                   'n_samples': int(pooled['pooled']['n_samples']),
                   'per_class': pooled['pooled']['per_class'],
                   'confusion_matrix': pooled['pooled']['confusion_matrix'],
                   'macro_precision': float(pooled['pooled']['macro_precision']),
                   'macro_recall': float(pooled['pooled']['macro_recall']) },
        'per_fold': pooled['per_fold'],
        'mean_fold_macro_f1': float(pdoc['mean_fold_macro_f1']),
        'mean_fold_accuracy': float(pdoc['mean_fold_accuracy']),
        'sd_fold_macro_f1': float(pdoc['sd_fold_macro_f1']),
        'sd_fold_accuracy': float(pdoc['sd_fold_accuracy']),
        'gate': gate,
        'gate_pass': bool(gate['gate_pass']),
        'protocol_output_stdout': pstdout,
        'files': {'pooled_oof_prob': str(adir / 'pooled_oof_prob.npz'),
                  'pooled_oof_metrics': str(adir / 'pooled_oof_metrics.json'),
                  'pooled_oof_predictions_csv': str(adir / 'pooled_oof_predictions.csv'),
                  'protocol_oof_metrics': str(adir / 'protocol_oof_metrics.json')},
    }
    (adir / 'comparison.json').write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding='utf-8')
    return rec


def aggregate_seed(seed):
    bdoc = json.loads((BASELINE_DIR / f'seed{seed}' / 'pooled_oof_metrics.json').read_text(encoding='utf-8'))
    baseline = baseline_brief(seed, bdoc)
    out = {'format': 'v2-stgcn-oversample-seed-aggregate-v1', 'seed': seed,
           'baseline': baseline,
           'protocol_gate': {'source': str(PROTOCOL), 'thresholds': dict(pom.GATE),
                             'rare_classes': list(pom.RARE_CLASSES),
                             'note': 'protocol v1: mean-fold AND pooled macro-F1 both >= +2pp; >=2/3 folds improved; pooled accuracy delta >= -1pp; >=1 protocol rare class F1 >= +5pp with recall delta > 0'},
           'alphas': {}}
    for alpha in ALPHAS:
        rec = aggregate_alpha(seed, alpha, baseline)
        out['alphas'][f'{alpha:.2f}'] = rec
        g = rec['gate']
        print(f'seed{seed} alpha{alpha:.2f}: pooledF1={rec["pooled"]["macro_f1"]:.4f} meanFoldF1={rec["mean_fold_macro_f1"]:.4f} '
              f'pooledAcc={rec["pooled"]["accuracy"]:.4f} meanFoldGain={g["mean_fold_macro_f1_gain_pp"]:+.2f}pp '
              f'pooledGain={g["pooled_macro_f1_gain_pp"]:+.2f}pp accDelta={g["pooled_accuracy_delta_pp"]:+.2f}pp '
              f'foldsImproved={g["folds_improved"]} rareImproved={g["rare_classes_improved"]} gate_pass={g["gate_pass"]}', flush=True)
    out['gate_passed_alphas'] = [k for k, v in out['alphas'].items() if v['gate_pass']]
    (RUNS / f'seed{seed}' / 'aggregate.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    return out


def main():
    seeds = [int(x) for x in sys.argv[1:]] or [42]
    for seed in seeds:
        aggregate_seed(seed)
    print('done', seeds)
    return 0


if __name__ == '__main__':
    sys.exit(main())
