#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PROTOCOL 3.3 multi-seed promotion gate for stage-2 candidates (after seed42 screen)."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

STAGE2 = Path(__file__).resolve().parent
MLP = STAGE2.parent
ROOT = MLP.parents[1]
sys.path.insert(0, str(ROOT / "research_v2" / "protocol"))
import oof_metrics as om  # noqa: E402

RARE = ["operation", "tumble", "climb_over"]
CLASSES = ["walking", "sitting", "standing", "operation", "stoop", "lean_against", "tumble", "climb_over"]


def ms(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "values": [float(x) for x in a]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(STAGE2 / "summary_stage2.json"))
    ap.add_argument("--out", default=str(STAGE2 / "three_seed_gate_report.json"))
    ap.add_argument("--candidates", default="")
    ap.add_argument("--seeds", default="42,43,44")
    a = ap.parse_args()
    S = json.load(open(a.summary, encoding="utf-8"))
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    cands = [c for c in a.candidates.split(",") if c.strip()] if a.candidates else list(S.get("promotable_seed42", []))
    if not cands:
        print("[multiseed] no seed42-promotable candidates; nothing to aggregate (stage stops at seed42).")
        return 2
    thresholds = dict(om.GATE)
    out = {"format": "v2-mlp-stage2-multiseed-gate-v1",
           "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "task": "task-16", "owner": "v2-mlp", "seeds": seeds, "candidates": {},
           "gate_thresholds": thresholds,
           "rule": "PROTOCOL 3.3: promotion requires seed42 gate_pass AND all four 3-seed-mean criteria: G1 mean(mean_fold_macro_f1_gain_pp)>=2.00 and mean(pooled_macro_f1_gain_pp)>=2.00; G2 >=2/3 folds with mean_s(per-fold macro-F1 delta_pp)>0; G3 mean(pooled_accuracy_delta_pp)>=-1.00; G4 >=1 rare class with mean(f1_delta_pp)>=5.00 and mean(recall_delta_pp)>0. Mean/sd use ddof=1, n=3."}
    any_promoted = []
    for cfg in cands:
        per_seed = {}
        missing = []
        for seed in seeds:
            gate = S.get("gates", {}).get(str(seed), {}).get(cfg)
            oo = S.get("oof", {}).get(str(seed), {})
            if gate is None or cfg not in oo or "baseline" not in oo:
                missing.append(seed); continue
            per_seed[str(seed)] = {
                "gate_pass": bool(gate["gate_pass"]), "criteria": gate["criteria"],
                "candidate_mean_fold_macro_f1": gate["candidate_mean_fold_macro_f1"],
                "baseline_mean_fold_macro_f1": gate["baseline_mean_fold_macro_f1"],
                "mean_fold_macro_f1_gain_pp": gate["mean_fold_macro_f1_gain_pp"],
                "pooled_macro_f1_gain_pp": gate["pooled_macro_f1_gain_pp"],
                "pooled_accuracy_delta_pp": gate["pooled_accuracy_delta_pp"],
                "mean_fold_accuracy_delta_pp": gate.get("mean_fold_accuracy_delta_pp", 100.0 * (oo[cfg]["mean_fold_accuracy"] - oo["baseline"]["mean_fold_accuracy"])),
                "fold_macro_f1_delta_pp": gate["fold_macro_f1_delta_pp"],
                "folds_improved": gate["folds_improved"], "rare_classes_improved": gate["rare_classes_improved"],
                "per_class_delta": gate["per_class_delta"],
                "candidate_pooled_macro_f1": oo[cfg]["pooled"]["macro_f1"],
                "baseline_pooled_macro_f1": oo["baseline"]["pooled"]["macro_f1"],
                "candidate_pooled_accuracy": oo[cfg]["pooled"]["accuracy"],
                "baseline_pooled_accuracy": oo["baseline"]["pooled"]["accuracy"],
                "candidate_mean_fold_accuracy": oo[cfg]["mean_fold_accuracy"],
                "baseline_mean_fold_accuracy": oo["baseline"]["mean_fold_accuracy"],
                "candidate_sd_fold_macro_f1": oo[cfg].get("sd_fold_macro_f1"),
                "candidate_per_fold_macro_f1": {f: oo[cfg]["per_fold"][f]["macro_f1"] for f in ["0", "1", "2"]},
                "baseline_per_fold_macro_f1": {f: oo["baseline"]["per_fold"][f]["macro_f1"] for f in ["0", "1", "2"]},
                "candidate_per_fold_accuracy": {f: oo[cfg]["per_fold"][f]["accuracy"] for f in ["0", "1", "2"]},
            }
        if missing:
            out["candidates"][cfg] = {"complete": False, "missing_seeds": missing, "per_seed": per_seed,
                                     "three_seed_mean_gate_pass": False, "promoted": False}
            print(f"[multiseed] {cfg}: missing seeds {missing}")
            continue
        gs = list(per_seed.values())
        mf = ms([g["mean_fold_macro_f1_gain_pp"] for g in gs])
        pf = ms([g["pooled_macro_f1_gain_pp"] for g in gs])
        acc = ms([g["pooled_accuracy_delta_pp"] for g in gs])
        macc = ms([g["mean_fold_accuracy_delta_pp"] for g in gs])
        fold_mean = {}
        for f in ["0", "1", "2"]:
            fold_mean[f] = ms([g["fold_macro_f1_delta_pp"][f] for g in gs])
        n_pos = sum(1 for f in ["0", "1", "2"] if fold_mean[f]["mean"] > 0)
        rar = {}
        for c in RARE:
            rar[c] = {"f1_delta_pp": ms([g["per_class_delta"][c]["f1_delta_pp"] for g in gs]),
                      "recall_delta_pp": ms([g["per_class_delta"][c]["recall_delta_pp"] for g in gs]),
                      "candidate_f1": ms([g["per_class_delta"][c]["f1"] for g in gs]),
                      "candidate_recall": ms([g["per_class_delta"][c]["recall"] for g in gs])}
        for c in CLASSES:
            rar.setdefault(c, {})
            rar[c]["f1_delta_pp"] = ms([g["per_class_delta"][c]["f1_delta_pp"] for g in gs])
            rar[c]["recall_delta_pp"] = ms([g["per_class_delta"][c]["recall_delta_pp"] for g in gs])
        rare_ok = [c for c in RARE if rar[c]["f1_delta_pp"]["mean"] >= thresholds["rare_class_f1_gain_pp_min"] and rar[c]["recall_delta_pp"]["mean"] > 0]
        crit = {
            "g1_mean_fold_gain_ge_2": bool(mf["mean"] >= thresholds["mean_fold_macro_f1_gain_pp_min"]),
            "g1_pooled_gain_ge_2": bool(pf["mean"] >= thresholds["pooled_macro_f1_gain_pp_min"]),
            "g2_at_least_2_of_3_folds_improved_on_3seed_mean": bool(n_pos >= thresholds["folds_improved_min"]),
            "g3_pooled_accuracy_drop_le_1pp": bool(acc["mean"] >= -thresholds["accuracy_drop_pp_max"]),
            "g4_at_least_one_rare_class_clearly_improved": bool(len(rare_ok) >= 1),
            "seed42_gate_pass": bool(per_seed["42"]["gate_pass"]),
            "all_3_seeds_present": True,
        }
        three_pass = all(crit[k] for k in ["g1_mean_fold_gain_ge_2", "g1_pooled_gain_ge_2",
                                           "g2_at_least_2_of_3_folds_improved_on_3seed_mean",
                                           "g3_pooled_accuracy_drop_le_1pp", "g4_at_least_one_rare_class_clearly_improved"])
        promoted = bool(three_pass and per_seed["42"]["gate_pass"])
        rec = {"complete": True, "per_seed": per_seed, "mean_sd_over_seeds_ddof1": {
            "mean_fold_macro_f1_gain_pp": mf, "pooled_macro_f1_gain_pp": pf,
            "pooled_accuracy_delta_pp": acc, "mean_fold_accuracy_delta_pp": macc,
            "candidate_pooled_macro_f1": ms([g["candidate_pooled_macro_f1"] for g in gs]),
            "baseline_pooled_macro_f1": ms([g["baseline_pooled_macro_f1"] for g in gs]),
            "candidate_pooled_accuracy": ms([g["candidate_pooled_accuracy"] for g in gs]),
            "baseline_pooled_accuracy": ms([g["baseline_pooled_accuracy"] for g in gs]),
            "candidate_mean_fold_macro_f1": ms([g["candidate_mean_fold_macro_f1"] for g in gs]),
            "baseline_mean_fold_macro_f1": ms([g["baseline_mean_fold_macro_f1"] for g in gs]),
            "fold_macro_f1_delta_pp": fold_mean, "per_class": rar,
        }, "folds_improved_on_3seed_mean": n_pos, "rare_classes_clearly_improved_on_3seed_mean": rare_ok,
            "aggregate_criteria": crit, "three_seed_mean_gate_pass": three_pass, "promoted": promoted}
        out["candidates"][cfg] = rec
        if promoted: any_promoted.append(cfg)
        print(f"[multiseed] {cfg}: meanFoldGain={mf['mean']:+.2f}±{mf['sd']:.2f}pp pooledGain={pf['mean']:+.2f}±{pf['sd']:.2f}pp "
              f"accDelta={acc['mean']:+.2f}±{acc['sd']:.2f}pp foldsImproved={n_pos} rareOK={rare_ok} "
              f"three_seed_pass={three_pass} seed42_pass={per_seed['42']['gate_pass']} PROMOTED={promoted}")
    out["promoted"] = any_promoted
    out["any_promoted"] = len(any_promoted) > 0
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"[multiseed] wrote {a.out}; promoted={any_promoted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
