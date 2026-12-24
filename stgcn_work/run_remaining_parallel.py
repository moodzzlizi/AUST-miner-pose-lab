from __future__ import annotations
import json, os, pathlib, subprocess, time

PYTHON = r'D:\anaconda3.5\envs\stgcn\python.exe'
SCRIPT = r'D:\kuangshan\stgcn_work\train_eval.py'
DATA = r'D:\kuangshan\data\stgcn_dslmf_v2'
ROOT = pathlib.Path(r'D:\kuangshan\stgcn_work\runs\formal_v2')
JOBS = [('C1', 42), ('C1', 43), ('C1', 44), ('C2', 42), ('C2', 43), ('C2', 44)]

def last_line(p: pathlib.Path) -> str:
    try:
        lines = p.read_text(encoding='utf-8', errors='replace').strip().splitlines()
        return lines[-1][:260] if lines else '(no output yet)'
    except OSError:
        return '(log unavailable)'

def main():
    procs = []
    for variant, seed in JOBS:
        out_dir = ROOT / f'{variant}_seed{seed}'
        if (out_dir / 'metrics.json').is_file():
            print(f'SKIP completed {variant} seed {seed}', flush=True)
            continue
        if out_dir.exists():
            raise RuntimeError(f'Partial directory exists without metrics.json: {out_dir}')
        out_dir.mkdir(parents=True)
        log_path = out_dir / 'train_stdout.log'
        log = open(log_path, 'w', encoding='utf-8', buffering=1)
        cmd = [PYTHON, SCRIPT, '--mode', 'train', '--data-dir', DATA,
               '--variant', variant, '--seed', str(seed), '--epochs', '30',
               '--batch-size', '32', '--lr', '0.001', '--weight-decay', '0.0001',
               '--class-weighting', 'none', '--optimizer', 'adamw', '--deterministic',
               '--device', 'cuda', '--out-dir', str(out_dir)]
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'
        env['PYTHONIOENCODING'] = 'utf-8'
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
        procs.append((variant, seed, p, log, log_path))
        print(f'STARTED {variant} seed {seed} pid={p.pid}', flush=True)
    if not procs:
        print('Nothing to launch.', flush=True)
        return 0
    start = time.time()
    next_report = 0.0
    while any(p.poll() is None for _, _, p, _, _ in procs):
        now = time.time()
        if now >= next_report:
            done = sum((ROOT / f'{v}_seed{s}' / 'metrics.json').is_file() for v, s in JOBS)
            print(f'[elapsed {now-start:.1f}s] completed_metric_files={done}/6', flush=True)
            for v, s, p, _, lp in procs:
                print(f'  {v}_{s} rc={p.poll()} | {last_line(lp)}', flush=True)
            next_report = now + 15
        time.sleep(1)
    bad = []
    for v, s, p, log, _ in procs:
        log.close()
        print(f'FINISHED {v} seed {s} rc={p.returncode}', flush=True)
        if p.returncode != 0:
            bad.append((v, s, p.returncode))
    print(f'ALL_WALL_SECONDS {time.time()-start:.2f}', flush=True)
    if bad:
        print(f'FAILED_JOBS {bad}', flush=True)
        return 1
    missing = [f'{v}_seed{s}' for v, s in JOBS if not (ROOT / f'{v}_seed{s}' / 'metrics.json').is_file()]
    if missing:
        print(f'MISSING_METRICS {missing}', flush=True)
        return 1
    print('ALL_SIX_COMPLETED_WITH_METRICS', flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
