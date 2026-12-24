import json, sys
from pathlib import Path
p = Path(__file__).resolve().parent / "summary_stage2.json"
s = json.load(open(p, encoding="utf-8"))
g = s["gates"]["42"]
print("promotable:", s["promotable_seed42"], "best:", s["best_candidate_seed42"])
print("keys:", list(g["alpha0.35"].keys()))
for c in g:
    x = g[c]
    print("==", c, "PASS" if x["gate_pass"] else "fail")
    for k in ["mean_fold_macro_f1_gain_pp", "pooled_macro_f1_gain_pp", "pooled_accuracy_delta_pp", "fold_macro_f1_delta_pp", "folds_improved", "rare_classes_improved", "criteria"]:
        print("  ", k, x.get(k))
print()
for c in g:
    print("== per_class", c)
    for name, d in g[c]["per_class_delta"].items():
        print("   %-13s f1 %6.2f (%+6.2f) recall %6.2f (%+6.2f) precision %6.2f support %d" % (name, 100*d["f1"], d["f1_delta_pp"], 100*d["recall"], d["recall_delta_pp"], 100*d.get("precision", float("nan")), d["support"]))
print()
for c in ["baseline","alpha0.25","alpha0.35","target3_x2","target3_x4","target4_x2_stoop1.5"]:
    o = s["oof"]["42"][c]
    print(c, "acc %.4f F1 %.4f meanFold %.4f sd %.4f" % (o["pooled"]["accuracy"], o["pooled"]["macro_f1"], o["mean_fold_macro_f1"], o["sd_fold_macro_f1"]))
    print("   per fold F1", [round(o["per_fold"][str(f)]["macro_f1"],4) for f in range(3)], "acc", [round(o["per_fold"][str(f)]["accuracy"],4) for f in range(3)])
print()
print("per-class f1 per config")
for c in ["baseline","alpha0.25","alpha0.35","target3_x2","target3_x4","target4_x2_stoop1.5"]:
    pcs = s["oof"]["42"][c]["pooled"]["per_class"]
    print("%-22s" % c, " ".join("%6.2f" % (100*x["f1"]) for x in pcs), "| recall:", " ".join("%6.2f" % (100*x["recall"]) for x in pcs))
print()
print("runs:")
for r in s["runs"]:
    print("  ", r["config"], r["fold"], "best_epoch", r["best_epoch"], "valF1", round(r["val_macro_f1"],4), "valAcc", round(r["val_accuracy"],4), "sec", r["elapsed_sec"])
print("total elapsed sum", sum(r["elapsed_sec"] for r in s["runs"]))
print("baseline meta", json.dumps(s["baseline_meta"], ensure_ascii=False)[:400])