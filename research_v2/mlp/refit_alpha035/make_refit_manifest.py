#!/usr/bin/env python3
"""Write refit_manifest.json for task-19 refit_alpha035.

Run AFTER the report is final. Excludes refit_manifest.json itself and Python cache.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent

EXCLUDES = ['refit_manifest.json', '__pycache__/**', '*.pyc']


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(name: str):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def main() -> None:
    val = load('validation_refit.json')
    rc = load('seed42/run_config.json')
    der = load('epoch_derivation.json')
    state = load('orchestrator_state.json')
    files = {}
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel == 'refit_manifest.json':
            continue
        if '__pycache__' in p.parts or p.suffix == '.pyc':
            continue
        files[rel] = {'sha256': sha256_file(p), 'bytes': p.stat().st_size}

    report_p = ROOT / 'REFIT_ALPHA035.md'
    val_p = ROOT / 'validation_refit.json'
    out = {
        'format': 'v2-mlp-refit-manifest-v1',
        'schema': 'v2-mlp-refit-manifest-v1',
        'task': 'task-19',
        'owner': 'v2-mlp',
        'created_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'root': str(ROOT),
        'purpose': 'final full-data alpha0.35 refit (3 seeds), in-sample fit only, no holdout; artifact integrity manifest',
        'excludes': EXCLUDES,
        'n_files': len(files),
        'total_bytes': sum(v['bytes'] for v in files.values()),
        'files': files,
        'critical_settings': {
            'task': 'task-19',
            'candidate_from_promoted_stage2_only': 'alpha0.35',
            'alpha': rc.get('alpha'),
            'variant': rc.get('variant'),
            'full_data_refit': rc.get('full_data_refit'),
            'has_holdout': rc.get('has_holdout'),
            'validation_used': rc.get('validation_used'),
            'old_test_used': rc.get('old_test_used'),
            'test_evaluated': rc.get('test_evaluated'),
            'fit_metrics_are_in_sample': rc.get('fit_metrics_are_in_sample'),
            'fit_metrics_are_generalization': rc.get('fit_metrics_are_generalization'),
            'fit_metrics_are_oof': rc.get('fit_metrics_are_oof'),
            'epochs': der.get('fixed_epochs'),
            'checkpoint_selection': 'none; save last epoch checkpoint per seed',
            'full_data_refit_scope': rc.get('dataset_scope'),
            'normalization': {
                'mean_x': rc['normalization']['mean_x'],
                'mean_y': rc['normalization']['mean_y'],
                'std_x': rc['normalization']['std_x'],
                'std_y': rc['normalization']['std_y'],
                'n_valid_points': rc['normalization']['n_valid_points'],
                'n_valid_rows': rc['normalization']['n_valid_rows'],
                'n_invalid_rows': rc['normalization']['n_invalid_rows'],
            },
            'sampler': {
                'formula': 'w_c = n_c^(-0.35), n_c from all 28284 rows / 153 clips',
                'class_weights': rc['sampler']['class_weights'],
                'expected_draw_fraction': rc['sampler']['expected_draw_fraction'],
                'type': rc['sampler']['type'],
                'replacement': rc['sampler']['replacement'],
                'num_samples_per_epoch': rc['sampler']['num_samples_per_epoch'],
            },
            'in_sample_fit_metrics_3seed_mean_sd': {
                k: val['summary_three_seed_fit_metrics_in_sample_by_seed'][k]
                for k in ['loss', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1']
            },
            'scope_warning': 'IN-SAMPLE fit metrics only; not generalization/OOF/test; only stage2 3-fold OOF is generalization evidence.',
        },
        'source_hashes': {
            'data_files_sha256': rc.get('data_files_sha256'),
            'legacy_sources_sha256': rc.get('legacy_sources_sha256'),
            'stage2_sources_sha256': rc.get('stage2_sources_sha256'),
            'protocol': rc.get('protocol'),
        },
        'stage_manifests': {
            'stage1': val.get('stage1_manifest'),
            'stage2': val.get('stage2_manifest'),
            'stage2_top_level_copies': val.get('stage2_top_level_copies'),
        },
        'validation': {
            'path': 'validation_refit.json',
            'sha256': sha256_file(val_p),
            'bytes': val_p.stat().st_size,
            'pass': val.get('pass'),
            'n_checks': val.get('n_checks'),
            'n_checks_passed': val.get('n_checks_passed'),
            'n_errors': val.get('n_errors'),
        },
        'report': {
            'path': 'REFIT_ALPHA035.md',
            'sha256': sha256_file(report_p),
            'bytes': report_p.stat().st_size,
        },
        'checkpoint_sha256': {
            f'seed{s}': load(f'seed{s}/checkpoint_verification.json').get('checkpoint_sha256')
            for s in ['42', '43', '44']
        },
        'successful_run_state': {
            'status': state.get('status'),
            'elapsed_sec': state.get('elapsed_sec'),
            'started_utc': state.get('started_utc'),
            'finished_utc': state.get('finished_utc'),
            'seeds': state.get('seeds'),
        },
    }
    out['critical_settings']['epoch_derivation_sha256'] = sha256_file(ROOT / 'epoch_derivation.json')
    out['critical_settings']['fixed_epochs'] = der.get('fixed_epochs')

    w = ROOT / 'refit_manifest.json'
    w.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('wrote', w, 'n_files', len(files), 'total_bytes', out['total_bytes'])
    # one-shot integrity check of just-written manifest
    chk = json.loads(w.read_text(encoding='utf-8'))
    bad = []
    for rel, meta in chk['files'].items():
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size != meta['bytes'] or sha256_file(p) != meta['sha256']:
            bad.append(rel)
    print('manifest self-check bad =', len(bad), bad[:5])
    if bad:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
