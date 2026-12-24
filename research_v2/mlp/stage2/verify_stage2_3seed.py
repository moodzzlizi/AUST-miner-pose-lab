#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent end-to-end check of stage-2 summary + 3-seed gate from OOF npz files."""
import json, sys
from pathlib import Path
import numpy as np
STAGE2 = Path(__file__).resolve().parent
ROOT = STAGE2.parents[2]
sys.path.insert(0, str(ROOT / "research_v2" / "protocol"))
import oof_metrics as om

def main():
    S = json.load(open(STAGE2 / "summary_stage2.json", encoding="utf-8"))
    G = json.load(open(STAGE2 / "three_seed_gate_report.json", encoding="utf-8"))
    errs = []; n_checks = 0
    def chk(cond, msg):
        nonlocal n_checks; n_checks += 1
        if not cond: errs.append(msg)
    cfg = "alpha0.35"
    for seed in (42, 43, 44):
        bnpz = (STAGE2.parent / "oof" / "baseline_seed42.npz") if seed == 42 else (STAGE2 / "oof" / f"baseline_seed{seed}.npz")
        cn = np.load(STAGE2 / "oof" / f"{cfg}_seed{seed}.npz", allow_pickle=True)
        bn = np.load(bnpz, allow_pickle=True)
        cs = om.summarize_oof(cn["y_true"], cn["y_pred"], cn["fold"])
        bs = om.summarize_oof(bn["y_true"], bn["y_pred"], bn["fold"])
        for tag, cur, saved in [("cand", cs, S["oof"][str(seed)][cfg]), ("base", bs, S["oof"][str(seed)]["baseline"])]:
            chk(abs(cur["pooled"]["macro_f1"] - saved["pooled"]["macro_f1"]) < 1e-12, f"{seed} {tag} pooled f1")
            chk(abs(cur["pooled"]["accuracy"] - saved["pooled"]["accuracy"]) < 1e-12, f"{seed} {tag} acc")
            chk(abs(cur["mean_fold_macro_f1"] - saved["mean_fold_macro_f1"]) < 1e-12, f"{seed} {tag} mean fold f1")
            for f in ("0","1","2"):
                chk(abs(cur["per_fold"][f]["macro_f1"] - saved["per_fold"][f]["macro_f1"]) < 1e-12, f"{seed} {tag} f{f} f1")
        ga = om.gate_assessment(cs, bs)
        sv = S["gates"][str(seed)][cfg]
        for k in ["mean_fold_macro_f1_gain_pp","pooled_macro_f1_gain_pp","pooled_accuracy_delta_pp"]:
            chk(abs(ga[k]-sv[k]) < 1e-9, f"{seed} gate {k}")
        chk(ga["gate_pass"] == sv["gate_pass"], f"{seed} gate_pass")
        chk(ga["criteria"] == sv["criteria"], f"{seed} criteria")
        chk(ga["folds_improved"] == sv["folds_improved"], f"{seed} folds")
        chk(ga["rare_classes_improved"] == sv["rare_classes_improved"], f"{seed} rare")
        rep = json.load(open(STAGE2 / "protocol_gate_reports" / f"gate_{cfg}_seed{seed}.json", encoding="utf-8"))["gate"]
        chk(abs(rep["mean_fold_macro_f1_gain_pp"] - ga["mean_fold_macro_f1_gain_pp"]) < 1e-12, f"{seed} report mean gain")
        chk(rep["gate_pass"] == ga["gate_pass"] and rep["criteria"] == ga["criteria"], f"{seed} report gate match")
    # multiseed means from per-seed gates
    C = G["candidates"][cfg]
    ps = C["per_seed"]
    def ms(key):
        v = np.array([ps[str(s)][key] for s in (42,43,44)], float); return float(v.mean()), float(v.std(ddof=1))
    for k in ["mean_fold_macro_f1_gain_pp","pooled_macro_f1_gain_pp","pooled_accuracy_delta_pp"]:
        m, sd = ms(k); r = C["mean_sd_over_seeds_ddof1"][k]
        chk(abs(m-r["mean"])<1e-12 and abs(sd-r["sd"])<1e-12, f"multiseed {k}")
        print(f"{k}: {m:+.4f} ± {sd:.4f} pp")
    for f in ("0","1","2"):
        v = np.array([ps[str(s)]["fold_macro_f1_delta_pp"][f] for s in (42,43,44)], float)
        chk(abs(v.mean()-C["mean_sd_over_seeds_ddof1"]["fold_macro_f1_delta_pp"][f]["mean"])<1e-12, f"fold {f} mean")
        chk(abs(v.std(ddof=1)-C["mean_sd_over_seeds_ddof1"]["fold_macro_f1_delta_pp"][f]["sd"])<1e-12, f"fold {f} sd")
        print(f"fold{f} delta: {v.mean():+.3f} ± {v.std(ddof=1):.3f} pp; per seed {v.round(3).tolist()}")
    chk(C["promoted"] is True and G["promoted"] == [cfg] and G["any_promoted"] is True, "promotion flags")
    chk(C["three_seed_mean_gate_pass"] is True and all(C["aggregate_criteria"].values()), "aggregate criteria")
    chk(set(S["promotable_seed42"]) == {cfg}, "seed42 promotable set")
    chk(S["seeds_completed"] == [42,43,44], "seeds_completed")
    print(json.dumps({"pass": len(errs)==0, "n_checks": n_checks, "errors": errs[:20]}, ensure_ascii=False))
    return 0 if not errs else 1

if __name__ == "__main__":
    raise SystemExit(main())