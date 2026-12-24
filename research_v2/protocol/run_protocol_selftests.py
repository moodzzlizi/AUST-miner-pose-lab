#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Re-runnable self-tests for oof_metrics.py (v2 shared protocol helper).

T1  pooled ST-GCN baseline seed42 npz -> exactly reproduces official pooled_oof_metrics.json
T2  3 per-fold npz concat -> per-fold + mean-fold metrics match official per_fold list
T3  candidate == baseline => gate_pass False, zero deltas, only the accuracy criterion holds
T4  synthetic perfect / all-zero predictions (edge denominators)
T5  gate thresholds equal the pre-registered numbers in PROTOCOL.md
Writes oof_metrics_selftest.json; exit code 1 on any FAIL.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "oof_metrics_selftest.json"
BASELINE = HERE.parent / "stgcn" / "baseline" / "seed42"

tests: list[dict] = []


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def add(tid: str, name: str, ok: bool, detail) -> None:
    tests.append({"id": tid, "name": name, "passed": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + tid + " " + name)


def load_helper():
    spec = importlib.util.spec_from_file_location("oof_metrics", HERE / "oof_metrics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    oom = load_helper()
    official = json.load(open(BASELINE / "pooled_oof_metrics.json", encoding="utf-8"))
    offp = official["pooled"]

    # ---- T1: pooled seed42 reproduction ----
    d = oom.load_oof_npz(str(BASELINE / "pooled_oof_prob.npz"))
    m = oom.compute_metrics(d["y_true"], d["y_pred"], d["class_names"])
    diffs = {k: abs(m[k] - offp[k]) for k in ("accuracy", "macro_f1", "macro_precision", "macro_recall")}
    per_class_equal = m["per_class"] == offp["per_class"]
    cm_equal = m["confusion_matrix"] == offp["confusion_matrix"]
    t1_ok = max(diffs.values()) == 0.0 and per_class_equal and cm_equal and m["n_samples"] == offp["n_samples"]
    add("T1", "pooled seed42 npz reproduces official accuracy/macro/precision/recall/per-class/confusion exactly", t1_ok,
        {"n_samples": m["n_samples"], "max_abs_diff": max(diffs.values()), "diffs": diffs,
         "per_class_equal": per_class_equal, "confusion_matrix_equal": cm_equal})

    # ---- T2: per-fold concat reproduction ----
    cc = oom.concat_npz([str(BASELINE / f"fold{f}" / "oof_prob.npz") for f in range(3)])
    s = oom.summarize_oof(cc["y_true"], cc["y_pred"], cc["fold"], cc["class_names"])
    off_folds = {int(p["fold"]): p for p in official["per_fold"]}
    per_fold_ok = True
    fold_detail = {}
    for f in range(3):
        got = s["per_fold"][str(f)]
        off = off_folds[f]
        f1_d = abs(got["macro_f1"] - off["macro_f1"])
        acc_d = abs(got["accuracy"] - off["accuracy"])
        pc_d = max(abs(got["per_class"][i]["f1"] - off["per_class_f1"][i]) for i in range(8))
        fold_detail[str(f)] = {"n_samples": got["n_samples"], "macro_f1": got["macro_f1"],
                               "accuracy": got["accuracy"], "max_abs_diff": max(f1_d, acc_d, pc_d)}
        if max(f1_d, acc_d, pc_d) > 0.0:
            per_fold_ok = False
    mean_off = float(np.mean([off_folds[f]["macro_f1"] for f in range(3)]))
    t2_ok = per_fold_ok and s["n_samples"] == 1936 and abs(s["mean_fold_macro_f1"] - mean_off) == 0.0
    add("T2", "3 per-fold npz concat: per-fold accuracy/macro-F1/per-class equal official; mean-fold F1 equal", t2_ok,
        {"n_samples": s["n_samples"], "mean_fold_macro_f1": s["mean_fold_macro_f1"],
         "sd_fold_macro_f1": s["sd_fold_macro_f1"], "official_mean_fold_macro_f1": mean_off, "per_fold": fold_detail})

    # ---- T3: candidate == baseline must NOT pass the gate ----
    g = oom.gate_assessment(s, s)
    true_criteria = sorted(k for k, v in g["criteria"].items() if v)
    t3_ok = (g["gate_pass"] is False and g["mean_fold_macro_f1_gain_pp"] == 0.0 and g["pooled_macro_f1_gain_pp"] == 0.0
             and g["pooled_accuracy_delta_pp"] == 0.0 and g["folds_improved"] == [] and g["rare_classes_improved"] == []
             and true_criteria == ["accuracy_drop_pp_le_1"])
    add("T3", "candidate==baseline: gate_pass False, zero gains, no fold/rare improvement; only accuracy-drop criterion holds", t3_ok,
        {"gate_pass": g["gate_pass"], "criteria": g["criteria"], "folds_improved": g["folds_improved"],
         "rare_classes_improved": g["rare_classes_improved"]})

    # ---- T4: synthetic edge cases ----
    yt = np.array([0, 0, 1, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    perf = oom.compute_metrics(yt, yt.copy())
    zero = oom.compute_metrics(yt, np.zeros(10, dtype=np.int64))
    t4_ok = (perf["accuracy"] == 1.0 and perf["macro_f1"] == 1.0 and int(np.asarray(perf["confusion_matrix"]).sum()) == 10
             and abs(zero["accuracy"] - 0.2) < 1e-15 and abs(zero["macro_f1"] - 1.0 / 24.0) < 1e-15
             and zero["confusion_matrix"][0][0] == 2 and int(np.asarray(zero["confusion_matrix"]).sum()) == 10
             and abs(zero["per_class"][0]["f1"] - 1.0 / 3.0) < 1e-15)
    add("T4", "synthetic perfect => Acc/MacroF1 1.0; all-zero preds => Acc 0.2, MacroF1 1/24, valid confusion", t4_ok,
        {"perfect": {"accuracy": perf["accuracy"], "macro_f1": perf["macro_f1"]},
         "all_zero": {"accuracy": zero["accuracy"], "macro_f1": zero["macro_f1"],
                      "class0_f1": zero["per_class"][0]["f1"], "cm00": zero["confusion_matrix"][0][0],
                      "cm_sum": int(np.asarray(zero["confusion_matrix"]).sum())}})

    # ---- T5: documented gate thresholds == helper GATE ----
    doc = (HERE / "PROTOCOL.md").read_text(encoding="utf-8") if (HERE / "PROTOCOL.md").exists() else ""
    tokens = ["mean_fold_macro_f1_gain_pp_min = 2.0", "pooled_macro_f1_gain_pp_min = 2.0",
              "folds_improved_min = 2", "accuracy_drop_pp_max = 1.0", "rare_class_f1_gain_pp_min = 5.0"]
    t5_ok = all(t in doc for t in tokens) and oom.GATE == {
        "mean_fold_macro_f1_gain_pp_min": 2.0, "pooled_macro_f1_gain_pp_min": 2.0, "folds_improved_min": 2,
        "accuracy_drop_pp_max": 1.0, "rare_class_f1_gain_pp_min": 5.0}
    add("T5", "helper GATE dict equals the gate thresholds written in PROTOCOL.md", t5_ok,
        {"GATE": oom.GATE, "missing_tokens": [t for t in tokens if t not in doc]})

    n_pass = sum(1 for t in tests if t["passed"])
    status = "PASS" if n_pass == len(tests) else "FAIL"
    out = {
        "schema": "v2-protocol-oof-metrics-selftest-v1",
        "created_utc": utc_now(),
        "status": status,
        "n_tests": len(tests), "n_passed": n_pass, "n_failed": len(tests) - n_pass,
        "helper": "oof_metrics.py", "helper_sha256": sha256_file(HERE / "oof_metrics.py"),
        "source_baseline": str(BASELINE),
        "official_metrics_sha256": sha256_file(BASELINE / "pooled_oof_metrics.json"),
        "tests": tests,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("=" * 70)
    print(f"{status}: {n_pass}/{len(tests)} self-tests passed; wrote {OUT}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
