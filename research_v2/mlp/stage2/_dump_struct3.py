import json,glob,os
base=r"D:\kuangshan\research_v2\mlp\stage2"
for f in ["validation_stage2.json","validation_stage2_stageB.json","validation_stage2_baselines_B.json"]:
    d=json.load(open(os.path.join(base,f)))
    print("==",f,list(d.keys()))
    print({k:d[k] for k in d if k not in ("runs","checks") and not isinstance(d[k],(list,dict))})
    for k in ("errors","n_runs","n_runs_found","n_runs_expected","stage1_manifest_intact","sampler_audit","summary"):
        if k in d: print(k, json.dumps(d[k],ensure_ascii=False)[:600])
V=json.load(open(os.path.join(base,"verify_stage2_3seed.json"))) if os.path.exists(os.path.join(base,"verify_stage2_3seed.json")) else None
print("verify files", glob.glob(os.path.join(base,"*verif*")))