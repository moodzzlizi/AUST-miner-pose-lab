#!/usr/bin/env python
"""Build stage-2 pre-registration spec + expected-sampler tables. Run BEFORE any training."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

STAGE2 = Path(__file__).resolve().parent
MLP = STAGE2.parent
ROOT = MLP.parents[1]
sys.path.insert(0, str(STAGE2))
import stage2_configs as sc  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def candidate_definition(cfg: str) -> dict:
    if cfg in sc.ALPHA_CONFIGS:
        a = sc.ALPHA_CONFIGS[cfg]
        return {
            "family": "alpha",
            "definition": f"w_c = n_c^(-{a}) ; per-sample weight sample_weights = class_weights[y_train] ; WeightedRandomSampler(num_samples=n_train, replacement=True, generator=torch.Generator(device=cpu).manual_seed(seed))",
            "alpha": a,
            "changed_factor": f"global inverse-frequency sampling exponent alpha={a} (all 8 classes)",
        }
    t = sc.TARGETED_CONFIGS[cfg]
    return {
        "family": t["family"],
        "definition": sc.TARGET_FORMULA,
        "rare_multiplier": t["rare_mult"],
        "stoop_multiplier": t["stoop_mult"],
        "changed_factor": f"targeted sampling multipliers: rare {t['rare_mult']}x expected count" + (f", stoop {t['stoop_mult']}x expected count" if t["stoop_mult"] is not None else "") + "; other classes share tau so total expected draws = n_train",
    }


def main() -> int:
    folds_path = ROOT / "research_v2" / "protocol" / "mlp_folds.json"
    folds = json.loads(folds_path.read_text(encoding="utf-8"))
    base_npz = MLP / "oof" / "baseline_seed42.npz"
    summary1 = json.loads((MLP / "summary.json").read_text(encoding="utf-8"))

    exp_by_fold: dict[str, dict] = {}
    for f in range(3):
        counts = folds["folds"][str(f)]["train_class_sample_counts"]
        assert sum(counts) == folds["folds"][str(f)]["n_train_samples"]
        exp_by_fold[str(f)] = {"train_class_counts": counts, "n_train": int(sum(counts)), "configs": {}}
        for cfg in sc.CONFIG_ORDER:
            d = sc.build_sampler_design(counts, cfg, 42)
            exp_by_fold[str(f)]["configs"][cfg] = {
                "class_weights": d["class_weights"],
                "expected_draw_count_per_epoch": d["expected_draw_count_per_epoch"],
                "expected_draw_fraction": d["expected_draw_fraction"],
                "expected_count_ratio_to_natural": d["expected_count_ratio_to_natural"],
            }
            assert abs(sum(d["expected_draw_count_per_epoch"]) - sum(counts)) < 1e-6
            # verify claimed ratios for boosted classes exactly
            for c in sc.RARE_IDX:
                assert abs(d["expected_count_ratio_to_natural"][c] - sc.TARGETED_CONFIGS.get(cfg, {}).get("rare_mult", 1 if cfg in sc.ALPHA_CONFIGS else 0)) < 1e-9 or cfg in sc.ALPHA_CONFIGS

    spec = {
        "format": "v2-mlp-stage2-preregistration-v1",
        "task": "task-16",
        "owner": "v2-mlp",
        "created_utc": utc_now(),
        "purpose": "Second-round MLP v2 CV screen: global alpha in {0.25,0.35} and targeted rare-class oversampling; same folds/recipe as stage1; pre-registered before any stage-2 training.",
        "protocol": {"path": str(folds_path), "sha256": sha256_file(folds_path),
                     "schema": folds.get("schema"), "seed": folds.get("seed"),
                     "note": "folds, row indices, class order and per-fold train-only standardization unchanged from v2-protocol / stage1"},
        "baseline_reference": {"path": str(base_npz), "sha256": sha256_file(base_npz),
                               "summary": str(MLP / "summary.json"), "summary_sha256": sha256_file(MLP / "summary.json"),
                               "source": "stage1 seed42 baseline OOF (frozen); same folds, seed, eval rows, standardization and training recipe",
                               "stage1_baseline_numbers": {"pooled_accuracy": summary1["oof"]["42"]["baseline"]["pooled"]["accuracy"], "pooled_macro_f1": summary1["oof"]["42"]["baseline"]["pooled"]["macro_f1"], "mean_fold_macro_f1": summary1["oof"]["42"]["baseline"]["mean_fold_macro_f1"]}},
        "fixed_recipe": {
            "model": "M0 BaselineMLP 56->128->64->8 (Linear+BN1d+ReLU+Dropout .3/.2), 16456 params, unchanged",
            "epochs": 60, "batch_size": 128, "optimizer": "AdamW lr=1e-3 wd=1e-4",
            "loss": "plain CrossEntropyLoss() (weight=None, label_smoothing=0.0)",
            "seed": 42, "deterministic": True, "torch_num_threads": 4, "device": "cuda",
            "standardization": "per-fold train-only refit, identical to stage1 / v2-protocol (no val points in fit)",
            "epoch_eval": "model.eval() metrics for both train and val every epoch",
            "selection": "best = max val_macro_f1; tie -> lower val_loss; tie -> earlier epoch; 60 epochs, no early stopping",
            "only_changed_factor": "per-sample sampling weights on fold-train rows only (WeightedRandomSampler, replacement=True, num_samples=n_train, torch.Generator(cpu).manual_seed(seed) persistent across epochs)",
            "val_or_test_usage": "no change to val rows/probability distribution; old split test rows not used for any selection or reported as test",
        },
        "candidates": {cfg: candidate_definition(cfg) for cfg in sc.CONFIG_ORDER},
        "candidate_order": sc.CONFIG_ORDER,
        "expected_draws_by_fold": exp_by_fold,
        "gate": {
            "authority": "research_v2/protocol/oof_metrics.py gate_assessment (PROTOCOL.md §3.2); same thresholds as stage1",
            "thresholds": summary1["gate_thresholds"],
            "G1": "mean_fold_macro_f1_gain_pp >= 2.00 AND pooled_macro_f1_gain_pp >= 2.00",
            "G2": "at least 2 of 3 folds with per-fold macro-F1 delta > 0",
            "G3": "pooled accuracy delta >= -1.00pp",
            "G4": "at least one of operation/tumble/climb_over has pooled F1 delta >= +5.00pp AND recall delta > 0 (all three reported)",
            "G5": "process: only pre-declared sampler weights differ; data/folds/standardization/features/architecture/optimizer/epoch budget unchanged; all candidates reported",
            "promotion": "need seed42 pass AND (if seed42 passes) 3-seed mean pass per PROTOCOL §3.3; otherwise not promoted",
            "no_threshold_relaxation": True,
        },
        "seed_policy": {
            "stage_a": "run seed42 for all 5 candidates x 3 folds (15 runs, max 2 concurrent CUDA processes), aggregate OOF with protocol oof_metrics.py, gate each candidate vs stage1 baseline seed42",
            "if_no_candidate_passes_seed42": "STOP: do not run seeds 43/44; report all five as screening failures",
            "if_any_candidate_passes_seed42": "for each candidate passing G1-G4 at seed42, run baseline and that candidate with seeds 43 and 44 (3 folds each), identical recipe; apply PROTOCOL §3.3 3-seed mean gate: G1 mean over 3 seeds of (candidate mean_fold - baseline mean_fold) >= 2.00pp AND mean over 3 seeds of (candidate pooled macro-F1 - baseline pooled macro-F1) >= 2.00pp; G2 at least 2 folds where the 3-seed mean per-fold macro-F1 delta > 0; G3 mean over 3 seeds of pooled accuracy delta >= -1.00pp; G4 at least one rare class with 3-seed mean pooled F1 delta >= +5.00pp and 3-seed mean recall delta > 0; plus seed42 must have passed",
            "reporting": "report mean +/- sample sd (ddof=1, n=3) and every seed value; no seed dropped; no seed fishing",
            "multiple_comparisons": "5 candidates vs one shared baseline; no multiple-comparison adjustment; all results (including failures) reported; gate is a screen, not a claim of significance",
        },
        "artifacts": {
            "prereg_md": str(STAGE2 / "STAGE2_PREREGISTRATION.md"),
            "spec_json": str(STAGE2 / "stage2_spec.json"),
            "runs": str(STAGE2 / "runs"), "oof": str(STAGE2 / "oof"),
            "gate_reports": str(STAGE2 / "protocol_gate_reports"), "logs": str(STAGE2 / "logs"),
            "summary": str(STAGE2 / "summary_stage2.json"), "results": str(STAGE2 / "RESULTS_stage2.md"),
        },
        "initial_hashes": {
            "stage2_configs_py_sha256": sha256_file(STAGE2 / "stage2_configs.py"),
            "make_stage2_prereg_py_sha256": sha256_file(STAGE2 / "make_stage2_prereg.py"),
        },
    }
    out = STAGE2 / "stage2_spec.json"
    out.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)

    # print markdown expected tables for the prerereg document
    print("\n### expected draw counts per epoch (train only)")
    hdr = "| fold | n_train | config | " + " | ".join(sc.CLASS_NAMES) + " |"
    print(hdr)
    print("|---|---|---|" + "---|" * 8)
    for f in range(3):
        for cfg in sc.CONFIG_ORDER:
            e = exp_by_fold[str(f)]["configs"][cfg]
            print(f"| {f} | {exp_by_fold[str(f)]['n_train']} | {cfg} | " + " | ".join(f"{v:.1f}" for v in e["expected_draw_count_per_epoch"]) + " |")
    print("\n### expected ratios to natural count")
    for f in range(3):
        for cfg in sc.CONFIG_ORDER:
            e = exp_by_fold[str(f)]["configs"][cfg]
            print(f"| {f} | {cfg} | " + " | ".join(f"{v:.4f}" for v in e["expected_count_ratio_to_natural"]) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
