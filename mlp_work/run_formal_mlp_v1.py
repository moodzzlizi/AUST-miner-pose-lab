import csv, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(r'D:\kuangshan\mlp_work')
RUN_ROOT = ROOT / 'runs' / 'formal_v1'
LOGS = ROOT / 'runs' / 'formal_v1_logs'
PY = Path(r'D:\anaconda3.5\envs\stgcn\python.exe')
SCRIPT = ROOT / 'train_mlp.py'
DATA = Path(r'D:\kuangshan\data\mlp_dslmf_v1')
RUNS = [('M0',42),('M0',43),('M0',44),('M1',42),('M1',43),('M1',44)]
def utcnow(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
if RUN_ROOT.exists() and any(RUN_ROOT.iterdir()):
    raise SystemExit('formal_v1 already exists and is non-empty; refusing to overwrite: ' + str(RUN_ROOT))
RUN_ROOT.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
procs = {}
for v, s in RUNS:
    od = RUN_ROOT / f'{v}_seed{s}'
    if od.exists(): raise SystemExit('unexpected existing run dir: ' + str(od))
    log = open(LOGS / f'{v}_seed{s}.log', 'w', encoding='utf-8')
    args = [str(PY), str(SCRIPT), 'train', '--variant', v, '--data-dir', str(DATA), '--seed', str(s), '--epochs', '60', '--batch-size', '128', '--lr', '0.001', '--weight-decay', '0.0001', '--dropout', '0.3,0.2', '--class-weighting', 'none', '--label-smoothing', '0.0', '--optimizer', 'adamw', '--num-threads', '4', '--deterministic', '--device', 'cuda', '--out-dir', str(od)]
    env = os.environ.copy(); env['PYTHONUNBUFFERED'] = '1'
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
    procs[(v,s)] = (p, log, od)
try:
    nvsmi = None
    try:
        import shutil
        nvsmi = shutil.which('nvidia-smi')
    except Exception: pass
    mon = open(RUN_ROOT / 'gpu_monitor.csv', 'w', newline='', encoding='utf-8')
    mw = csv.writer(mon); mw.writerow(['utc','gpu_util_percent','memory_used_mib','power_draw_w','pstate'])
    launch = {'utc_started': utcnow(), 'python': str(PY), 'script': str(SCRIPT), 'epochs':60, 'batch_size':128, 'lr':0.001, 'weight_decay':0.0001, 'dropout':'0.3,0.2', 'class_weighting':'none', 'label_smoothing':0.0, 'optimizer':'adamw', 'num_threads':4, 'deterministic':True, 'device':'cuda', 'runs':[f'{v}_seed{s}' for v,s in RUNS], 'pids':{f'{v}_seed{s}':p.pid for (v,s),(p,_,_) in procs.items()}}
    (RUN_ROOT / 'training_launch.json').write_text(json.dumps(launch, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[orchestrator] launched', launch['pids'], flush=True)
    t0 = time.time(); rc = {}; nextmon=0.0
    while any(p.poll() is None for p,_,_ in procs.values()):
        now=time.time()
        if nvsmi and now >= nextmon:
            try:
                out = subprocess.check_output([nvsmi, '--query-gpu=utilization.gpu,memory.used,power.draw,pstate', '--format=csv,noheader,nounits'], text=True, timeout=10).strip().splitlines()[0].split(',')
                if len(out)==4: mw.writerow([utcnow(), out[0].strip(), out[1].strip(), out[2].strip(), out[3].strip()]); mon.flush()
            except Exception as e: pass
            nextmon = now + 2.0
        time.sleep(0.5)
    mon.close()
    for (v,s),(p,log,od) in procs.items():
        rc[f'{v}_seed{s}'] = p.wait(); log.close()
        print('[orchestrator] finished', v, s, 'rc=', p.returncode, 'elapsed=', round(time.time()-t0,1), flush=True)
    res={'utc_finished':utcnow(),'wall_seconds':round(time.time()-t0,2),'return_codes':rc,'all_zero':all(x==0 for x in rc.values())}
    (RUN_ROOT / 'training_orchestrator_result.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('[orchestrator] all done', json.dumps(res), flush=True)
    sys.exit(0 if res['all_zero'] else 1)
except BaseException:
    for p,log,od in procs.values():
        if p.poll() is None: p.terminate()
    raise