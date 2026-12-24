import sys, json, tempfile, shutil, time
from pathlib import Path
sys.path.insert(0, 'D:/kuangshan/stgcn_work')
import train_eval as te
ROOT = Path('D:/kuangshan/stgcn_work/tuning_v3')
tmp_root = ROOT / '_clean_train_eval_tmp'
tmp_root.mkdir(exist_ok=True)
def evaluate_in_eval_mode(ckpt, data_dir):
    tmp = Path(tempfile.mkdtemp(prefix='fold_', dir=str(tmp_root)))
    try:
        shutil.copyfile(data_dir / 'dataset_meta.json', tmp / 'dataset_meta.json')
        shutil.copyfile(data_dir / 'train_data.npy', tmp / 'val_data.npy')
        shutil.copyfile(data_dir / 'train_label.pkl', tmp / 'val_label.pkl')
        return te.evaluate_checkpoint(ckpt, data_dir=tmp, split='val', device='cuda', batch_size=64)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
out = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'purpose': 'clean model.eval train-fold fit diagnostic; not a validation result', 'fold_models': [], 'refit_insample': []}
for seed in (42, 43, 44):
    for f in range(3):
        if seed == 42:
            base = ROOT / 'cv_grid1' / 'AUG' / ('fold%d' % f)
        else:
            base = ROOT / 'cv_grid2' / 'AUG' / ('seed%d' % seed) / ('fold%d' % f)
        res = evaluate_in_eval_mode(base / 'best_model.pth', ROOT / 'folds' / ('fold%d' % f))
        rec = {'seed': seed, 'fold': f, 'checkpoint': str(base / 'best_model.pth'), 'epoch': res['epoch'], 'n': res['n_samples'], 'accuracy': res['accuracy'], 'macro_f1': res['macro_f1'], 'loss': res['loss'], 'per_class_f1': [c['f1'] for c in res['per_class']]}
        out['fold_models'].append(rec)
        print('fold', seed, f, res['n_samples'], round(res['accuracy'],4), round(res['macro_f1'],4), flush=True)
for seed in (42,43,44):
    ckpt = ROOT / 'deliverables' / ('stgcn_AUG_all97_seed%d_epoch24_last.pth' % seed)
    res = te.evaluate_checkpoint(ckpt, data_dir=ROOT / 'refit_all97', split='val', device='cuda', batch_size=64)
    rec = {'seed': seed, 'checkpoint': str(ckpt), 'epoch': 24, 'n': res['n_samples'], 'accuracy': res['accuracy'], 'macro_f1': res['macro_f1'], 'loss': res['loss'], 'per_class_f1': [c['f1'] for c in res['per_class']]}
    out['refit_insample'].append(rec)
    print('refit', seed, res['n_samples'], round(res['accuracy'],4), round(res['macro_f1'],4), flush=True)
def mean(xs): return sum(xs)/len(xs)
out['fold_models_mean'] = {'accuracy': mean([r['accuracy'] for r in out['fold_models']]), 'macro_f1': mean([r['macro_f1'] for r in out['fold_models']])}
out['refit_insample_mean'] = {'accuracy': mean([r['accuracy'] for r in out['refit_insample']]), 'macro_f1': mean([r['macro_f1'] for r in out['refit_insample']])}
(ROOT / 'fit_diagnostics_clean_train_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'fold_models_mean': out['fold_models_mean'], 'refit_insample_mean': out['refit_insample_mean']}, ensure_ascii=False))
tmp_root.rmdir()