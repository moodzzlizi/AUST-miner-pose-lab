import hashlib, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(r'D:\kuangshan\mlp_work')
RR = ROOT / 'runs' / 'formal_v1'
LOG = ROOT / 'runs' / 'formal_v1_test_logs'
PY = r'D:\anaconda3.5\envs\stgcn\python.exe'
SCRIPT = str(ROOT / 'train_mlp.py')
RUNS = ['M0_seed42','M0_seed43','M0_seed44','M1_seed42','M1_seed43','M1_seed44']
def utcnow(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
lock = json.loads((RR / 'model_selection_lock.json').read_text(encoding='utf-8'))
assert lock.get('locked_before_test') is True
exist = list(RR.glob('**/eval_test*'))
if exist: raise SystemExit('REFUSING: eval_test files already exist: ' + repr(exist))
LOG.mkdir(parents=True, exist_ok=True)
procs = {}
for name in RUNS:
    log = open(LOG / (name + '.log'), 'w', encoding='utf-8')
    args = [PY, SCRIPT, 'eval', '--run-dir', str(RR/name), '--which', 'best', '--split', 'test', '--save-predictions', '--device', 'cuda', '--num-threads', '4']
    procs[name] = (subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT)), log)
started = utcnow(); t0=time.time(); rc={}
for name,(p,log) in procs.items(): rc[name]=p.wait(); log.close()
finished = utcnow(); elapsed=round(time.time()-t0,2)
manifest={'utc_started':started,'utc_finished':finished,'elapsed_seconds':elapsed,'split':'test','n_test_samples':4186,'evaluations': [], 'return_codes':rc, 'all_zero':all(v==0 for v in rc.values()), 'test_used_for_selection':False, 'note':'One explicit test evaluation per validation-selected best checkpoint; no test-driven tuning.'}
for name in RUNS:
    p=RR/name/'eval_test.json'; pp=RR/name/'eval_test_predictions.npz'
    d={'run':name,'exists':p.exists(),'predictions_exists':pp.exists(),'exit_code':rc[name]}
    if p.exists():
        d['sha256']=hashlib.sha256(p.read_bytes()).hexdigest(); d['bytes']=p.stat().st_size
        j=json.loads(p.read_text(encoding='utf-8')); d['accuracy']=j['metrics']['accuracy']; d['macro_f1']=j['metrics']['macro_f1']; d['macro_recall']=j['metrics']['macro_recall']; d['checkpoint_epoch']=j.get('checkpoint_epoch')
    manifest['evaluations'].append(d)
(RR/'test_evaluation_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=False)[:2000], flush=True)
if not manifest['all_zero']: sys.exit(1)