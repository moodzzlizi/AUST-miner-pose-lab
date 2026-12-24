from __future__ import annotations
import hashlib, json, pathlib, subprocess, sys, time, datetime

PYTHON = r'D:\anaconda3.5\envs\stgcn\python.exe'
SCRIPT = r'D:\kuangshan\stgcn_work\train_eval.py'
DATA = r'D:\kuangshan\data\stgcn_dslmf_v2'
ROOT = pathlib.Path(r'D:\kuangshan\stgcn_work\runs\formal_v2')
JOBS = [(v, s) for v in ('B0', 'C1', 'C2') for s in (42, 43, 44)]

def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def main():
    planned = []
    for v, s in JOBS:
        d = ROOT / f'{v}_seed{s}'
        metrics_path = d / 'metrics.json'
        ckpt = d / 'best_model.pth'
        out = d / 'eval_test_metrics.json'
        if out.exists():
            raise RuntimeError(f'Refusing to evaluate twice; already exists: {out}')
        m = json.loads(metrics_path.read_text(encoding='utf-8'))
        assert m['variant'] == v and int(m['seed']) == s
        assert ckpt.is_file()
        planned.append((v, s, ckpt, out, int(m['best_epoch']), sha256(ckpt)))
    lock = ROOT / 'test_evaluation_manifest.json'
    if lock.exists():
        raise RuntimeError(f'Previous test evaluation manifest already exists: {lock}')
    start_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.time()
    for v, s, ckpt, out, best_epoch, ckpt_sha in planned:
        cmd = [PYTHON, SCRIPT, '--mode', 'eval', '--data-dir', DATA,
               '--checkpoint', str(ckpt), '--eval-split', 'test',
               '--device', 'cuda', '--batch-size', '32', '--out-dir', str(ckpt.parent)]
        log = ckpt.parent / 'test_eval.log'
        with log.open('w', encoding='utf-8') as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT), timeout=180)
        if p.returncode != 0:
            tail = log.read_text(encoding='utf-8', errors='replace')[-2000:]
            print(f'FAIL {v}_seed{s} rc={p.returncode}\n{tail}', flush=True)
            return 1
        r = json.loads(out.read_text(encoding='utf-8'))
        assert r['split'] == 'test' and r['n_samples'] == 289
        assert int(r['epoch']) == best_epoch and r['variant'] == v
        print(f'TEST {v}_seed{s} epoch={best_epoch} acc={r["accuracy"]:.6f} macro_f1={r["macro_f1"]:.6f}', flush=True)
    end_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest = {
        'purpose': 'single locked evaluation of all nine val-selected best checkpoints on the untouched test split',
        'start_utc': start_utc, 'end_utc': end_utc, 'evaluation_wall_seconds': round(time.time()-t0, 3),
        'test_split_n': 289, 'selected_by': 'best checkpoint per run by val Macro-F1',
        'evaluation_script': SCRIPT, 'data_dir': DATA,
        'checks': [{'variant': v, 'seed': s, 'best_epoch': e, 'checkpoint_sha256': h,
                    'checkpoint': str(c), 'eval_test_metrics': str(o)} for v,s,c,o,e,h in planned],
    }
    lock.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'WROTE {lock}')
    print(f'EVAL_WALL_SECONDS {time.time()-t0:.2f}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
