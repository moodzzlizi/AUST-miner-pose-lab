import json, numpy as np
s=json.load(open(r"D:\kuangshan\research_v2\mlp\stage2\summary_stage2.json"))
g=json.load(open(r"D:\kuangshan\research_v2\mlp\stage2\three_seed_gate_report.json"))
c=g["candidates"]["alpha0.35"]["mean_sd_over_seeds_ddof1"]
clsorder=[x["class_name"] for x in s["oof"]["42"]["alpha0.35"]["pooled"]["per_class"]]
print("class | candF1 mean±sd | baseF1 mean±sd | F1delta | candRec | baseRec | recdelta | candPrec | basePrec | precdelta")
for cls in clsorder:
    def get(which, key): return np.array([ [x for x in s["oof"][str(seed)][which]["pooled"]["per_class"] if x["class_name"]==cls][0][key] for seed in (42,43,44)])
    for k in ["f1","recall","precision"]:
        ca=get("alpha0.35",k); ba=get("baseline",k)
        print(cls,k,"cand %.4f±%.4f base %.4f±%.4f delta %.3f±%.3f"%(ca.mean()*100,ca.std(ddof=1)*100,ba.mean()*100,ba.std(ddof=1)*100,(ca.mean()-ba.mean())*100,((ca-ba).std(ddof=1))*100), "support", s["oof"]["42"]["alpha0.35"]["pooled"]["per_class"][clsorder.index(cls)]["support"])
print("rare only:")
for cls in ["operation","tumble","climb_over"]: print(cls, {k:(round(v["mean"],4),round(v["sd"],4)) for k,v in c["per_class"][cls].items() if isinstance(v,dict) and "mean" in v})
print("macro pooled per seed:")
for seed in (42,43,44): print(seed, "cand P/R/F1 %.4f %.4f %.4f"%tuple(s["oof"][str(seed)]["alpha0.35"]["pooled"][k] for k in ["macro_precision","macro_recall","macro_f1"]), "base %.4f %.4f %.4f"%tuple(s["oof"][str(seed)]["baseline"]["pooled"][k] for k in ["macro_precision","macro_recall","macro_f1"]))