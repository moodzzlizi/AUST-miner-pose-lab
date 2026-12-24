import json, os, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT=Path(r"D:\kuangshan\stgcn_work\tuning_v3")
PY=r"D:\anaconda3.5\envs\stgcn\python.exe"
TRAIN=ROOT/"train_tune.py"
FOLDS=[ROOT/"folds"/f"fold{i}" for i in range(3)]
OUTROOT=ROOT/"cv_grid2"
CONFIGS={
 "AUG":{"augment":True},
 "AUG_LS05_DROP3_WD5":{"augment":True,"label_smoothing":0.05,"dropout":0.3,"weight_decay":5e-4},
}
SEEDS=[43,44]
def mkjob(cfg,seed,fold):
 out=OUTROOT/cfg/f"seed{seed}"/f"fold{fold}"
 log=OUTROOT/"logs"/f"{cfg}__seed{seed}__fold{fold}.log"
 o=CONFIGS[cfg]
 a=[PY,str(TRAIN),"--fold-dir",str(FOLDS[fold]),"--seed",str(seed),"--epochs","30","--batch-size","32","--lr","0.001","--device","cuda","--out-dir",str(out),"--variant","B0","--weight-decay",str(o.get("weight_decay",1e-4)),"--label-smoothing",str(o.get("label_smoothing",0.0)),"--dropout",str(o.get("dropout",0.0)),"--class-weighting",o.get("class_weighting","none")]
 if o.get("augment"): a.append("--augment")
 return {"config":cfg,"seed":seed,"fold":fold,"out_dir":str(out),"log":str(log),"argv":a}
jobs=[mkjob(c,s,f) for c in CONFIGS for s in SEEDS for f in range(3)]
OUTROOT.mkdir(parents=True,exist_ok=True); (OUTROOT/"logs").mkdir(exist_ok=True); (OUTROOT/"progress").mkdir(exist_ok=True)
if any(Path(j["out_dir"]).exists() for j in jobs): raise SystemExit("refuse overwrite")
(OUTROOT/"grid_manifest.json").write_text(json.dumps({"schema":"stgcn-tuning-grid2-confirm-v1","seed42_selection":"top2 pooled OOF Macro-F1: AUG, AUG_LS05_DROP3_WD5","configs":CONFIGS,"seeds":SEEDS,"jobs":jobs},ensure_ascii=False,indent=2),encoding="utf-8")
def run(j):
 env=os.environ.copy(); env["OMP_NUM_THREADS"]="2"; env["MKL_NUM_THREADS"]="2"
 t0=time.time()
 with open(j["log"],"w",encoding="utf-8") as h:
  p=subprocess.run(j["argv"],stdout=h,stderr=subprocess.STDOUT,cwd=str(ROOT),env=env,timeout=1200)
 j2=dict(j); j2.update({"rc":p.returncode,"elapsed_s":round(time.time()-t0,3)})
 (OUTROOT/"progress"/f"{j['config']}__seed{j['seed']}__fold{j['fold']}.json").write_text(json.dumps(j2),encoding="utf-8")
 return j2
start=time.time(); res=[]
with ThreadPoolExecutor(max_workers=8) as ex:
 futs=[ex.submit(run,j) for j in jobs]
 for n,f in enumerate(as_completed(futs),1):
  r=f.result(); res.append(r); print(f"[{n:02d}/{len(jobs)}] rc={r['rc']} {r['config']} seed{r['seed']} fold{r['fold']} elapsed={r['elapsed_s']}",flush=True)
(OUTROOT/"job_results.json").write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
print("grid2 elapsed",round(time.time()-start,1),flush=True)
