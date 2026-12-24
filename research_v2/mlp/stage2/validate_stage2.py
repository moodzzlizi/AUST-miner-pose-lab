#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent validation of stage-2 MLP runs/artifacts (default: seed42)."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

STAGE2 = Path(__file__).resolve().parent
MLP = STAGE2.parent
ROOT = MLP.parents[1]
sys.path.insert(0, str(STAGE2))
from stage2_configs import CONFIG_ORDER, SAMPLER_FAMILY, ALPHA_CONFIGS, build_sampler_design  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--configs", default=",".join(CONFIG_ORDER))
    ap.add_argument("--out", default=str(STAGE2 / "validation_stage2.json"))
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    configs = [c.strip() for c in a.configs.split(",") if c.strip()]
    proto = json.load(open(ROOT / "research_v2" / "protocol" / "mlp_folds.json", encoding="utf-8"))
    labels = np.load(ROOT / "data" / "mlp_dslmf_v1" / "labels.npy", allow_pickle=False)
    spec = json.load(open(STAGE2 / "stage2_spec.json", encoding="utf-8"))
    proto_sha = sha(ROOT / "research_v2" / "protocol" / "mlp_folds.json")
    spec_sha = sha(STAGE2 / "stage2_spec.json")
    md_sha = sha(STAGE2 / "STAGE2_PREREGISTRATION.md")
    errs = []
    runs = []
    sampler_audit = []
    for seed in seeds:
        for cfg in configs:
            for f in range(3):
                d = STAGE2 / "runs" / f"seed{seed}" / f"fold{f}" / cfg
                tag = (seed, cfg, f)
                for fn in ["run_config.json", "metrics.json", "history.csv", "val_predictions.npz",
                           "best_model.pth", "sampler_epoch_class_counts.csv"]:
                    if not (d / fn).is_file():
                        errs.append([*map(str, tag), "missing", fn])
                if not (d / "metrics.json").is_file():
                    continue
                m = json.load(open(d / "metrics.json", encoding="utf-8"))
                rc = json.load(open(d / "run_config.json", encoding="utf-8"))
                h = list(csv.DictReader(open(d / "history.csv", encoding="utf-8")))
                if m.get("status") != "completed": errs.append([*map(str, tag), "status", m.get("status")])
                if m.get("stage") != "stage2": errs.append([*map(str, tag), "metrics.stage", m.get("stage")])
                if rc.get("stage") != "stage2": errs.append([*map(str, tag), "run_config.stage", rc.get("stage")])
                if m.get("sampler_family") != SAMPLER_FAMILY[cfg]: errs.append([*map(str, tag), "family"])
                if rc.get("sampler_family") != SAMPLER_FAMILY[cfg]: errs.append([*map(str, tag), "rc family"])
                if len(h) != 60: errs.append([*map(str, tag), "history rows", len(h)])
                f1 = np.array([float(r["val_macro_f1"]) for r in h])
                loss = np.array([float(r["val_loss"]) for r in h])
                best = max(range(len(h)), key=lambda i: (f1[i], -loss[i], -i))
                if best + 1 != m.get("best_epoch"): errs.append([*map(str, tag), "best epoch", best + 1, m.get("best_epoch")])
                if abs(m["best_val"]["macro_f1"] - f1[best]) > 1e-12: errs.append([*map(str, tag), "best f1"])
                cr = m.get("best_val_recomputed_from_checkpoint", {})
                if abs(cr.get("macro_f1", -1) - m["best_val"]["macro_f1"]) > 1e-12: errs.append([*map(str, tag), "ckpt recomp f1"])
                if abs(cr.get("accuracy", -1) - m["best_val"]["accuracy"]) > 1e-12: errs.append([*map(str, tag), "ckpt recomp acc"])
                z = np.load(d / "val_predictions.npz", allow_pickle=False)
                n = len(z["y_true"])
                if n != m["best_val"]["n_samples"]: errs.append([*map(str, tag), "n", n])
                if not np.array_equal(z["probs"].argmax(1), z["y_pred"]): errs.append([*map(str, tag), "argmax"])
                if int(z["best_epoch"]) != int(m["best_epoch"]): errs.append([*map(str, tag), "npz best_epoch"])
                valset = set(proto["val_row_indices"][str(f)])
                if not set(int(x) for x in z["row_indices"]).issubset(valset): errs.append([*map(str, tag), "val rows outside fold"])
                if not np.array_equal(z["y_true"].astype(np.int64), labels[z["row_indices"].astype(np.int64)]): errs.append([*map(str, tag), "y_true labels"])
                if set(np.unique(z["fold"].astype(int)).tolist()) != {f}: errs.append([*map(str, tag), "fold const", np.unique(z["fold"]).tolist()])
                if rc.get("old_test_used") is not False: errs.append([*map(str, tag), "old_test_used"])
                if rc.get("val_used_for_selection") is not True: errs.append([*map(str, tag), "val_used_for_selection"])
                if rc.get("val_distribution_changed") is not False: errs.append([*map(str, tag), "val_distribution_changed"])
                if rc.get("test_evaluated") is not False: errs.append([*map(str, tag), "test_evaluated"])
                if rc["protocol"]["sha256"] != proto_sha: errs.append([*map(str, tag), "proto sha"])
                pr = rc.get("stage2_preregistration", {})
                if pr.get("spec_sha256") != spec_sha: errs.append([*map(str, tag), "spec sha"])
                if pr.get("prereg_md_sha256") != md_sha: errs.append([*map(str, tag), "md sha"])
                if pr.get("stage2_configs_py_sha256") != sha(STAGE2 / "stage2_configs.py"): errs.append([*map(str, tag), "configs py sha"])
                if pr.get("cv_train_mlp_stage2_py_sha256") != sha(STAGE2 / "cv_train_mlp_stage2.py"): errs.append([*map(str, tag), "trainer py sha"])
                # sampler design must equal the pre-registered design for this fold
                tc = rc["train_class_counts"]
                des = build_sampler_design(np.asarray(tc, dtype=np.int64), cfg, seed)
                sw = np.asarray(rc["sampler"]["class_weights"], dtype=float)
                if np.abs(sw - np.asarray(des["class_weights"], dtype=float)).max() > 1e-12: errs.append([*map(str, tag), "sampler class_weights"])
                if np.abs(np.asarray(rc["sampler"]["expected_draw_count_per_epoch"]) - des["expected_draw_count_per_epoch"]).max() > 1e-9: errs.append([*map(str, tag), "sampler expected counts"])
                # sampler epoch class counts: sum per epoch == n_train, all classes seen
                sc = list(csv.DictReader(open(d / "sampler_epoch_class_counts.csv", encoding="utf-8")))
                cnt = np.array([[int(r[f"count_{c}"]) for c in range(8)] for r in sc], dtype=np.int64)
                if cnt.shape != (60, 8): errs.append([*map(str, tag), "sampler counts shape", cnt.shape])
                if not np.all(cnt.sum(axis=1) == len(z["y_true"]) if False else cnt.sum(axis=1) == int(np.sum(tc))): errs.append([*map(str, tag), "sampler counts sum"])
                if not np.all(cnt > 0): errs.append([*map(str, tag), "sampler zero class count"])
                obs = cnt.sum(axis=0) / cnt.sum()
                exp = np.asarray(des["expected_draw_fraction"], dtype=float)
                dev = float(np.abs(obs - exp).max() * 100)
                sampler_audit.append({"seed": seed, "config": cfg, "fold": f,
                                      "expected_fraction": [round(float(x), 6) for x in exp],
                                      "observed_fraction_60ep": [round(float(x), 6) for x in obs],
                                      "max_abs_deviation_pp": round(dev, 3),
                                      "epoch_count_sum_min_max": [int(cnt.sum(axis=1).min()), int(cnt.sum(axis=1).max())]})
                runs.append({"seed": seed, "config": cfg, "fold": f, "best_epoch": int(m["best_epoch"]),
                             "val_macro_f1": float(m["best_val"]["macro_f1"]), "val_accuracy": float(m["best_val"]["accuracy"]),
                             "val_loss": float(m["best_val"]["loss"]), "elapsed_sec": m.get("elapsed_sec"),
                             "sampler_max_abs_deviation_pp": round(dev, 3)})
        # pooled OOF coverage per (seed,cfg)
        pass
    for seed in seeds:
        for cfg in configs:
            p = STAGE2 / "oof" / f"{cfg}_seed{seed}.npz"
            if not p.is_file(): errs.append([str(seed), cfg, "missing oof npz"]); continue
            z = np.load(p, allow_pickle=False)
            if len(z["row_indices"]) != 28284 or len(np.unique(z["row_indices"])) != 28284: errs.append([str(seed), cfg, "oof coverage"])
            if not np.array_equal(z["y_true"].astype(np.int64), labels): errs.append([str(seed), cfg, "oof y_true labels"])
            if not np.array_equal(z["probs"].argmax(1).astype(np.int64), z["y_pred"].astype(np.int64)): errs.append([str(seed), cfg, "oof argmax"])
    # stage1 artifacts must be untouched (verify manifest_sha256.json entries)
    man = MLP / "manifest_sha256.json"
    intact = None
    if man.is_file():
        mm = json.load(open(man, encoding="utf-8"))
        entries = mm.get("files", mm)
        bad = []
        n = 0
        for rel, rec in entries.items():
            if rel == "manifest_sha256.json": continue
            fp = MLP / rel
            if not fp.is_file(): bad.append([rel, "missing"]); continue
            n += 1
            if sha(fp) != rec.get("sha256"): bad.append([rel, "changed"])
        intact = {"n_files_checked": n, "mismatches": bad, "intact": len(bad) == 0}
        if bad: errs.append(["stage1 manifest", len(bad), bad[:3]])
    out = {"schema": "v2-mlp-stage2-validation-v1", "seeds": seeds, "n_runs_expected": len(seeds) * len(configs) * 3,
           "n_runs_found": len(runs), "errors": errs, "pass": len(errs) == 0, "runs": runs,
           "sampler_audit": sampler_audit, "stage1_manifest_intact": intact,
           "hashes": {"protocol_sha256": proto_sha, "stage2_spec_sha256": spec_sha, "prereg_md_sha256": md_sha},
           "note": "per-run: completed, 60-epoch history, best_epoch==argmax(val_macro_f1, tie lower loss, earlier), checkpoint-recomputed best_val == metrics.best_val, argmax(probs)==y_pred, val rows inside protocol fold, y_true==labels, prereg hashes == files, sampler class weights/expected counts == pre-registered design, per-epoch sampler counts sum==n_train & all classes>0, old_test_used=false, val_used_for_selection=true. Independent of aggregate_oof_stage2.py."}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"pass": out["pass"], "n_runs_found": out["n_runs_found"], "n_errors": len(errs),
                      "errors": errs[:10], "stage1_manifest_intact": intact}, ensure_ascii=False)[:3000])
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
