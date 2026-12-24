import json, os, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT=Path(r"D:\kuangshan\stgcn_work\tuning_v3"); PY=r"D:\anaconda3.5\envs\stgcn\python.exe"; TRAIN=ROOT/"train_tune.py"; OUT=ROOT/"cv_grid2"; CFG="NB0"; SEEDS=[43,44]
def mkjob(seed,fold):
 out=OUT/CFG/f"seed{seed}"/f"fold{fold}"; log=OUT/"logs"/f"{CFG}__seed{seed}__fold{fold}.log"
 a=[PY,str(TRAIN),"--fold-dir",str(ROOT/"folds"/f"fold{fold}"),"--seed",str(seed),"--epochs","30","--batch-size","32","--lr","0.001","--device","cuda","--out-dir",str(out),"--variant","B0","--weight-decay","0.0001","--label-smoothing","0.0","--dropout","0.0","--class-weighting","none"]
 return {"config":CFG,"seed":seed,"fold":fold,"out_dir":str(out),"log":str(log),"argv":a}
jobs=[mkjob(s,f) for s in SEEDS for f in range(3)]
if any(Path(j["out_dir"]).exists() for j in jobs): raise SystemExit("refuse overwrite")
(OUT/"baseline_confirm_manifest.json").write_text(json.dumps({"reason":"fair 3-seed comparison with AUG winner","jobs":jobs},ensure_ascii=False,indent=2),encoding="utf-8")
def run(j):
 env=os.environ.copy(); env["OMP_NUM_THREADS"]="2"; env["MKL_NUM_THREADS"]="2"; t0=time.time()
 with open(j["log"],"w",encoding="utf-8") as h:
  p=subprocess.run(j["argv"],stdout=h,stderr=subprocess.STDOUT,cwd=str(ROOT),env=env,timeout=1200)
 j2=dict(j); j2.update({"rc":p.returncode,"elapsed_s":round(time.time()-t0,3)})
 (OUT/"progress"/f"{j['config']}__seed{j['seed']}__fold{j['fold']}.json").write_text(json.dumps(j2),encoding="utf-8")
 return j2
start=time.time(); res=[]
with ThreadPoolExecutor(max_workers=6) as ex:
 for n,f in enumerate(as_completed([ex.submit(run,j) for j in jobs]),1):
  r=f.result(); res.append(r); print(f"[{n:02d}/6] rc={r['rc']} NB0 seed{r['seed']} fold{r['fold']} elapsed={r['elapsed_s']}",flush=True)
(OUT/"baseline_confirm_results.json").write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding="utf-8")
print("baseline confirmation elapsed",round(time.time()-start,1),flush=True)
