import json, glob, os
from pathlib import Path
st = Path(r"D:\kuangshan\research_v2\mlp\stage2")
for name in ["validation_stage2.json","validation_stage2_stageB.json","validation_stage2_baselines_B.json"]:
    v=json.load(open(st/name)); print(name, "pass",v["pass"],"n",v.get("n_runs_found"),"errors",len(v["errors"])); print(" keys", list(v.keys()))
    sa=v.get("sampler_audit"); 
    if sa: print(" sampler max dev pp", max(x["max_abs_deviation_pp"] for x in sa), "audit n", len(sa)); print(" audit sample", json.dumps(sa[1])[:500])
print("best epochs:")
for seed in (42,43,44):
    for f in range(3):
        for cfg in (["alpha0.35"] + (["baseline"] if seed>42 else [])):
            m=json.load(open(st/"runs"/f"seed{seed}"/f"fold{f}"/cfg/"metrics.json")); print(seed,f,cfg,m["best_epoch"], round(m["elapsed_sec"],1))
print("elapsed sums:")
for seed in (42,43,44):
    for cfg in (["baseline"] if seed>42 else []) + (["alpha0.35"]):
        es=[json.load(open(st/"runs"/f"seed{seed}"/f"fold{f}"/cfg/"metrics.json"))["elapsed_sec"] for f in range(3)]; print(seed,cfg,[round(e,1) for e in es],round(sum(es),1))
print("seed42 all elapsed sum", sum(json.load(open(p))["elapsed_sec"] for p in glob.glob(str(st/"runs"/"seed42"/"fold*"/"*"/"metrics.json"))))
print("stageB elapsed sum", sum(json.load(open(p))["elapsed_sec"] for p in glob.glob(str(st/"runs"/"seed43"/"fold*"/"*"/"metrics.json"))+glob.glob(str(st/"runs"/"seed44"/"fold*"/"*"/"metrics.json"))))
print("gate reports", sorted(p.name for p in (st/"protocol_gate_reports").glob("*.json")))