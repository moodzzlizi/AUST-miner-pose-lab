#!/usr/bin/env python
"""Sequential grid runner for v2-stgcn oversampling runs. Up to --max-concurrent CUDA trainings."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE / 'train_oversample.py'
FOLDS = Path(r'D:/kuangshan/stgcn_work/tuning_v3/folds')


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--alphas', type=float, nargs='+', default=[0.5, 0.75, 1.0])
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--max-concurrent', type=int, default=2)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--runs-root', default=str(HERE / 'runs'))
    a = ap.parse_args()

    seed_root = Path(a.runs_root) / f'seed{a.seed}'
    logs = seed_root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for alpha in a.alphas:
        for fold in a.folds:
            out_dir = seed_root / f'alpha{alpha:.2f}' / f'fold{fold}'
            log = logs / f'alpha{alpha:.2f}_fold{fold}.log'
            jobs.append({'key': f'alpha{alpha:.2f}_fold{fold}', 'alpha': alpha, 'fold': fold,
                         'out_dir': str(out_dir), 'log': str(log)})

    status_path = seed_root / 'grid_status.json'
    status = {'seed': a.seed, 'alphas': a.alphas, 'folds': a.folds,
              'max_concurrent': a.max_concurrent, 'started_at': now(), 'jobs': {}}
    started = time.time()
    pending = list(jobs)
    active = {}
    while pending or active:
        while pending and len(active) < a.max_concurrent:
            j = pending.pop(0)
            out_dir = Path(j['out_dir'])
            done = (out_dir / 'metrics.json').exists() and (out_dir / 'run_config.json').exists()
            if done and not a.force:
                status['jobs'][j['key']] = {**j, 'state': 'skipped-existing', 'returncode': 0}
                print(f'[{now()}] SKIP existing {j["key"]}', flush=True)
                continue
            cmd = [sys.executable, str(TRAIN), '--fold-dir', str(FOLDS / f'fold{j["fold"]}'),
                   '--seed', str(a.seed), '--alpha', str(j['alpha']), '--out-dir', str(out_dir)]
            if a.force and done:
                cmd.append('--overwrite')
            env = os.environ.copy(); env['PYTHONUNBUFFERED'] = '1'
            logf = open(j['log'], 'w', encoding='utf-8')
            logf.write('CMD: ' + ' '.join(cmd) + '\n'); logf.flush()
            p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
            active[j['key']] = (j, p, logf, time.time())
            print(f'[{now()}] START {j["key"]} pid={p.pid}', flush=True)
        time.sleep(2.0)
        for key in list(active):
            j, p, logf, t0 = active[key]
            rc = p.poll()
            if rc is not None:
                logf.close()
                dur = round(time.time() - t0, 1)
                rec = {**j, 'state': 'completed' if rc == 0 else 'failed', 'returncode': rc,
                       'duration_s': dur, 'finished_at': now()}
                status['jobs'][key] = rec
                print(f'[{now()}] DONE {key} rc={rc} dur={dur}s', flush=True)
                del active[key]
                status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
    status['finished_at'] = now()
    status['total_wall_s'] = round(time.time() - started, 1)
    status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
    bad = [k for k, v in status['jobs'].items() if v.get('returncode') != 0]
    print(f'[{now()}] GRID seed{a.seed} FINISHED wall={status["total_wall_s"]}s bad={bad}', flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
