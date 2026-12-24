import json
from pathlib import Path
st = Path(__file__).resolve().parent
s = json.load(open(st / "summary_stage2.json", encoding="utf-8"))
keys = ["mean_fold_macro_f1_gain_pp", "pooled_macro_f1_gain_pp", "pooled_accuracy_delta_pp"]
worst = 0.0
for cfg in ["alpha0.25","alpha0.35","target3_x2","target3_x4","target4_x2_stoop1.5"]:
    rep = json.load(open(st / "protocol_gate_reports" / f"gate_{cfg}_seed42.json", encoding="utf-8"))
    g = s["gates"]["42"][cfg]
    rep = rep["gate"]
    if cfg == "alpha0.25": print("report keys:", list(rep.keys()))
    for k in keys:
        d = abs(rep[k] - g[k]); worst = max(worst, d)
    assert rep["gate_pass"] == g["gate_pass"], cfg
    assert rep["criteria"] == g["criteria"], cfg
    assert rep["folds_improved"] == g["folds_improved"], cfg
    assert rep["rare_classes_improved"] == g["rare_classes_improved"], cfg
    for f in ["0","1","2"]:
        worst = max(worst, abs(rep["fold_macro_f1_delta_pp"][f] - g["fold_macro_f1_delta_pp"][f]))
    for c, d in g["per_class_delta"].items():
        worst = max(worst, abs(rep["per_class_delta"][c]["f1_delta_pp"] - d["f1_delta_pp"]))
        worst = max(worst, abs(rep["per_class_delta"][c]["recall_delta_pp"] - d["recall_delta_pp"]))
print("protocol gate reports match summary gates exactly; max abs diff =", worst)
print("protocol report gate pass:", {c: json.load(open(st / "protocol_gate_reports" / f"gate_{c}_seed42.json", encoding="utf-8"))["gate"]["gate_pass"] for c in ["alpha0.25","alpha0.35","target3_x2","target3_x4","target4_x2_stoop1.5"]})
print("alpha0.35 summary gate_pass:", s["gates"]["42"]["alpha0.35"]["gate_pass"])