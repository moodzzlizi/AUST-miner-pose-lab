import json
s=json.load(open(r"D:\kuangshan\research_v2\mlp\stage2\summary_stage2.json"))
g=json.load(open(r"D:\kuangshan\research_v2\mlp\stage2\three_seed_gate_report.json"))
for seed in [42,43,44]:
    for cfg in ["baseline","alpha0.35"]:
        o=s["oof"][str(seed)][cfg]
        print(seed,cfg,"acc=%.6f f1=%.6f meanFold=%.6f sdFold=%.6f meanAcc=%.6f"%(o["pooled"]["accuracy"],o["pooled"]["macro_f1"],o["mean_fold_macro_f1"],o["sd_fold_macro_f1"],o["mean_fold_accuracy"]))
        print("   per_fold", [(f, round(o["per_fold"][f]["accuracy"],6), round(o["per_fold"][f]["macro_f1"],6)) for f in ["0","1","2"]])
print("--- 3seed ms ---")
c=g["candidates"]["alpha0.35"]["mean_sd_over_seeds_ddof1"]
for k,v in c.items():
    if isinstance(v,dict) and "mean" in v: print(k, round(v["mean"],4), round(v["sd"],4), [round(x,4) for x in v["values"]])
    elif isinstance(v,dict): print(k, {kk: (round(vv["mean"],3), round(vv["sd"],3)) for kk,vv in v.items() if isinstance(vv,dict) and "mean" in vv})
print("--- per class 3seed ---")
for cls, d in c["per_class"].items():
    print(cls, "f1delta %.3f±%.3f"%(d["f1_delta_pp"]["mean"],d["f1_delta_pp"]["sd"]), "recdelta %.3f±%.3f"%(d["recall_delta_pp"]["mean"],d["recall_delta_pp"]["sd"]), "candF1 %.4f±%.4f"%(d["candidate_f1"]["mean"],d["candidate_f1"]["sd"]), "candRec %.4f±%.4f"%(d["candidate_recall"]["mean"],d["candidate_recall"]["sd"]))
print("--- per seed gates ---")
for seed in [42,43,44]:
    gg=s["gates"][str(seed)]["alpha0.35"]
    print(seed, "pass",gg["gate_pass"], "crit", gg["criteria"])
    print("  mfgain %.4f pooledgain %.4f accdelta %.4f folddelta"%(gg["mean_fold_macro_f1_gain_pp"],gg["pooled_macro_f1_gain_pp"],gg["pooled_accuracy_delta_pp"]), {k:round(v,3) for k,v in gg["fold_macro_f1_delta_pp"].items()}, gg["folds_improved"], gg["rare_classes_improved"])