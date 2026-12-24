import json, os, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT=Path('D:/kuangshan/stgcn_work/tuning_v3')
PY='D:/anaconda3.5/envs/stgcn/python.exe'
TRAIN=ROOT/'train_tune.py'
DATA=ROOT/'refit_all97'
OUTROOT=ROOT/'refit_all97_runs'
SEEDS=[42,43,44]
outdirs={s:OUTROOT/'AUG'/f'seed{s}' for s in SEEDS}
if any(p.exists() for p in outdirs.values()): raise SystemExit('refuse overwrite existing refit outputs')
OUTROOT.mkdir(parents=True,exist_ok=True); (OUTROOT/'logs').mkdir(exist_ok=True); (OUTROOT/'progress').mkdir(exist_ok=True)
def mkjob(seed):
    out=outdirs[seed]; log=OUTROOT/'logs'/f'AUG__seed{seed}.log'
    a=[PY,str(TRAIN),'--data-dir',str(DATA),'--seed',str(seed),'--epochs','24','--batch-size','32','--lr','0.001','--device','cuda','--out-dir',str(out),'--variant','B0','--weight-decay','0.0001','--label-smoothing','0.0','--dropout','0.0','--class-weighting','none','--augment']
    return {'config':'AUG','seed':seed,'out_dir':str(out),'log':str(log),'argv':a}
jobs=[mkjob(s) for s in SEEDS]
manifest={'schema':'stgcn-final-refit-all97-v1','purpose':'Final all-97-clip refit of the selected AUG recipe; CV OOF metrics remain the reported numbers. This view has no held-out data.','epochs':24,'epochs_selection':'mean of the 9 best epochs over AUG 3 seeds x 3 folds: [16,23,29,14,29,30,27,26,22] = 24.0','config':'B0 + train-only augmentation; dropout 0; label smoothing 0; class_weighting none; AdamW lr1e-3 wd1e-4','data_dir':str(DATA),'data_note':'all 1936 windows/97 clips; val directory duplicates train for trainer interface only','seeds':SEEDS,'jobs':jobs}
(OUTROOT/'refit_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
def run(j):
    env=os.environ.copy(); env['OMP_NUM_THREADS']='2'; env['MKL_NUM_THREADS']='2'
    t0=time.time();
    with open(j['log'],'w',encoding='utf-8') as h:
        p=subprocess.run(j['argv'],stdout=h,stderr=subprocess.STDOUT,cwd=str(ROOT),env=env,timeout=1200)
    j2=dict(j); j2.update({'rc':p.returncode,'elapsed_s':round(time.time()-t0,3)})
    (OUTROOT/'progress'/f'AUG__seed{j["seed"]}.json').write_text(json.dumps(j2),encoding='utf-8')
    return j2
start=time.time(); res=[]
with ThreadPoolExecutor(max_workers=3) as ex:
    futs=[ex.submit(run,j) for j in jobs]
    for n,f in enumerate(as_completed(futs),1):
        r=f.result(); res.append(r); print(f'[{n}/3] rc={r["rc"]} seed={r["seed"]} elapsed={r["elapsed_s"]}',flush=True)
res=sorted(res,key=lambda x:x['seed'])
(OUTROOT/'job_results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print('refit elapsed',round(time.time()-start,1),flush=True)
