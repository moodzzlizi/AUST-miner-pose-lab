import json
G=json.load(open(r"D:\kuangshan\research_v2\mlp\stage2\three_seed_gate_report.json"))
q=G["candidates"]["alpha0.35"]["per_seed"]["42"]
for k,v in q.items():
    if isinstance(v,(list,dict)): print(k, type(v).__name__, str(v)[:300])
ms=G["candidates"]["alpha0.35"]["mean_sd_over_seeds_ddof1"]
print("ms fold", type(ms["fold_macro_f1_delta_pp"]).__name__, str(ms["fold_macro_f1_delta_pp"])[:400])
print("ms per_class keys", list(ms["per_class"].keys()))
print("ms per_class walking keys", list(ms["per_class"]["walking"].keys()))
print("ms per_class walking", ms["per_class"]["walking"])
print("q per_class_delta walking", q["per_class_delta"]["walking"])