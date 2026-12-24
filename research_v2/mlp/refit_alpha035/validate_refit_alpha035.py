#!/usr/bin/env python
"""Independent validation for task-19 full-data alpha0.35 refit (seeds 42/43/44).

Checks fixed epochs (50/50/43), flags (no holdout/val/old test), full-data
normalization and sampler, history, checkpoints, reload + output shape/finite,
and that stage1/stage2 artifacts were not modified.
Writes validation_refit.json. Exit 0 only if every check passes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MLP = HERE.parent
STAGE2 = MLP / "stage2"
DATA = ROOT / "data" / "mlp_dslmf_v1"
PROTOCOL = ROOT / "research_v2" / "protocol" / "mlp_folds.json"
LEGACY = ROOT / "mlp_work"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(MLP))
sys.path.insert(0, str(LEGACY))
import refit_alpha035 as R
from model_mlp import load_checkpoint, model_from_checkpoint
import train_mlp as legacy

SEEDS = [42, 43, 44]
EXPECTED_EPOCHS = {42: 50, 43: 50, 44: 43}
EXPECTED_COUNTS = [6631, 3390, 10952, 523, 1487, 4634, 359, 308]
EXPECTED_NORM = {
    "mean_x": 0.0012060291905323182, "mean_y": -0.11604626566108718,
    "std_x": 0.18752421255623214, "std_y": 0.48050153901637477,
}
EXPECTED_N = 28284
EXPECTED_CLIPS = 153
EXPECTED_PARAM_COUNT = 16456
EXPECTED_STATE_DICT_NUMEL = 16842
REQUIRED = ["final_model.pth", "run_config.json", "history.csv", "fit_metrics.json",
            "checkpoint_verification.json", "sampler_epoch_class_counts.csv"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sd_sha256(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def maxdiff(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def verify_manifest(path: Path) -> dict:
    m = json.loads(path.read_text(encoding="utf-8"))
    root = Path(m["root"])
    missing = []
    mismatch = []
    for rel, rec in m["files"].items():
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        if p.stat().st_size != int(rec["bytes"]) or sha256_file(p) != rec["sha256"]:
            mismatch.append(rel)
    return {
        "manifest": str(path), "schema": m.get("schema"), "root": str(root),
        "n_files": int(m["n_files"]), "n_checked": len(m["files"]),
        "n_missing": len(missing), "n_mismatch": len(mismatch),
        "missing": missing[:20], "mismatch": mismatch[:20],
        "intact": bool(len(missing) == 0 and len(mismatch) == 0 and len(m["files"]) == int(m["n_files"])),
    }


def main() -> int:
    t0 = time.perf_counter()
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    top_checks: dict[str, bool] = {}
    top_errors: list[str] = []

    def top_ck(name: str, cond: bool, detail: str = "") -> bool:
        ok = bool(cond)
        top_checks[name] = ok
        if not ok:
            top_errors.append(name + (": " + str(detail) if detail else ""))
        return ok

    deriv = json.loads((HERE / "epoch_derivation.json").read_text(encoding="utf-8"))
    deriv_sha = sha256_file(HERE / "epoch_derivation.json")
    top_ck("epoch_derivation_format", deriv.get("format") == "v2-mlp-refit-epoch-derivation-v1")
    top_ck("epoch_derivation_all_confirmed", deriv.get("all_confirmed") is True)
    top_ck("epoch_derivation_fixed_epochs_equal_task", deriv.get("fixed_epochs") == {str(k): v for k, v in EXPECTED_EPOCHS.items()}, deriv.get("fixed_epochs"))
    for seed in SEEDS:
        ps = deriv["per_seed"][str(seed)]
        folds = ps["fold_best_epochs"]
        mean = float(np.mean(folds))
        rounded = int(math.floor(mean + 0.5))
        top_ck(f"epoch_derivation_seed{seed}_from_fold_bests",
               folds == [int(f["stage2_best_epoch"]) for f in ps["folds"]] and len(folds) == 3)
        top_ck(f"epoch_derivation_seed{seed}_math",
               abs(mean - float(ps["mean"])) <= 1e-12 and rounded == int(ps["rounded"]) == EXPECTED_EPOCHS[seed] == int(deriv["fixed_epochs"][str(seed)]),
               (folds, mean, rounded, ps.get("rounded"), EXPECTED_EPOCHS[seed]))
        top_ck(f"epoch_derivation_seed{seed}_task_match", ps.get("matches_task") is True)

    # ----- dataset context, rebuild the full-data normalization independently -----
    meta = json.loads((DATA / "dataset_meta.json").read_text(encoding="utf-8"))
    features = np.load(DATA / "features.npy", allow_pickle=False)
    labels = np.load(DATA / "labels.npy", allow_pickle=False).astype(np.int64)
    samples = [json.loads(line) for line in open(DATA / "samples.jsonl", "r", encoding="utf-8")]
    clip_ids = [str(s["clip_id"]) for s in samples]
    counts = np.bincount(labels, minlength=8).astype(np.int64)
    top_ck("data_shape", tuple(features.shape) == (EXPECTED_N, 56) and tuple(labels.shape) == (EXPECTED_N,))
    top_ck("data_samples_rows", len(samples) == EXPECTED_N and all(int(s["row_index"]) == i for i, s in enumerate(samples)))
    top_ck("data_labels_match_samples", np.array_equal(labels, np.array([int(s["behavior_id"]) for s in samples], dtype=np.int64)))
    top_ck("data_n_clips_153", len(set(clip_ids)) == EXPECTED_CLIPS)
    top_ck("data_class_counts", counts.tolist() == EXPECTED_COUNTS, counts.tolist())
    top_ck("data_class_names", meta.get("class_names") == R.CLASS_NAMES)

    X_refit, norm = R.build_full_refit_features(features, labels, meta)
    top_ck("norm_recompute_shape_finite", tuple(X_refit.shape) == (EXPECTED_N, 56) and bool(np.isfinite(X_refit).all()))
    top_ck("norm_recompute_values", all(abs(float(norm[k]) - v) <= 1e-15 for k, v in EXPECTED_NORM.items()),
           {k: norm.get(k) for k in EXPECTED_NORM})
    top_ck("norm_recompute_valid_points", int(norm["n_valid_points"]) == 395815 and int(norm["n_valid_rows"]) == EXPECTED_N and int(norm["n_invalid_rows"]) == 0)
    top_ck("norm_recompute_valid_points_by_class", [int(x) for x in norm["valid_points_per_class"]] == [92808, 47455, 153252, 7322, 20818, 64828, 5022, 4310])
    top_ck("norm_recompute_after_refit", abs(float(norm["after_refit"]["mean_x"])) < 1e-9 and abs(float(norm["after_refit"]["mean_y"])) < 1e-9
           and abs(float(norm["after_refit"]["std_x"]) - 1.0) < 1e-8 and abs(float(norm["after_refit"]["std_y"]) - 1.0) < 1e-8,
           norm["after_refit"])

    # hashes of frozen inputs
    data_hashes = {n: sha256_file(DATA / n) for n in ["features.npy", "labels.npy", "samples.jsonl", "dataset_meta.json"]}
    legacy_hashes = {n: sha256_file(LEGACY / n) for n in ["model_mlp.py", "train_mlp.py"]}
    stage2_hashes = {n: sha256_file(STAGE2 / n) for n in ["stage2_configs.py", "cv_train_mlp_stage2.py"]}
    protocol_sha = sha256_file(PROTOCOL)

    # ----- frozen stage1 / stage2 integrity -----
    s1 = verify_manifest(MLP / "manifest_sha256.json")
    s2 = verify_manifest(STAGE2 / "manifest_sha256.json")
    top_ck("stage1_manifest_intact", s1["intact"], s1)
    top_ck("stage2_manifest_intact", s2["intact"], s2)

    copies_record = json.loads((STAGE2 / "top_level_copies_sha256.json").read_text(encoding="utf-8"))
    copies_info = {}
    copies_ok = True
    for name, rec in copies_record["copies"].items():
        good = sha256_file(Path(rec["top_level_path"])) == rec["sha256"]
        copies_info[name] = {"intact": bool(good), "sha256": rec["sha256"]}
        copies_ok = copies_ok and good
    top_ck("stage2_top_level_copies_intact", copies_ok, copies_info)
    top_ck("stage1_top_level_copies_intact", copies_record["stage1_manifest"].get("intact") is True and len(copies_record["stage1_manifest"].get("mismatches", [])) == 0)

    # ----- per-seed validation -----
    seed_results = {}
    total_checks = 0
    total_passed = 0
    all_errors: list[str] = list(top_errors)

    for seed in SEEDS:
        epochs = EXPECTED_EPOCHS[seed]
        sdir = HERE / f"seed{seed}"
        ck: dict[str, bool] = {}
        errs: list[str] = []

        def c(name: str, cond: bool, detail: str = "") -> bool:
            ok = bool(cond)
            ck[name] = ok
            if not ok:
                errs.append(name + (": " + str(detail) if detail else ""))
            return ok

        c("seedd_expected", True)
        for name in REQUIRED:
            c(f"file_exists:{name}", (sdir / name).is_file())
        c("log_exists_nonempty", (HERE / "logs" / f"refit_alpha035_seed{seed}.log").is_file() and (HERE / "logs" / f"refit_alpha035_seed{seed}.log").stat().st_size > 0)
        file_hashes = {n: {"sha256": sha256_file(sdir / n), "bytes": int((sdir / n).stat().st_size)} for n in REQUIRED if (sdir / n).is_file()}

        rc = json.loads((sdir / "run_config.json").read_text(encoding="utf-8"))
        fm = json.loads((sdir / "fit_metrics.json").read_text(encoding="utf-8"))
        cv = json.loads((sdir / "checkpoint_verification.json").read_text(encoding="utf-8"))
        with open(sdir / "history.csv", newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            header = list(rd.fieldnames or [])
            hrows = list(rd)
        with open(sdir / "sampler_epoch_class_counts.csv", newline="", encoding="utf-8") as fh:
            srows = list(csv.reader(fh))

        # run_config identity and flags
        c("rc_format", rc.get("format") == "v2-mlp-refit-run-v1")
        c("rc_task_stage", rc.get("task") == "task-19" and rc.get("stage") == "refit_alpha035")
        c("rc_status_completed", rc.get("status") == "completed")
        c("rc_seed_config_alpha", int(rc.get("seed", -1)) == seed and rc.get("config") == "alpha0.35" and float(rc.get("alpha", -1)) == 0.35)
        c("rc_epochs", int(rc.get("epochs", -1)) == epochs and int(rc.get("epochs_completed", -1)) == epochs
          and int(rc.get("final_epoch", -1)) == epochs and rc.get("early_stopped") is False)
        c("rc_no_holdout", rc.get("has_holdout") is False and rc.get("validation_used") is False)
        c("rc_old_test_not_used", rc.get("old_test_used") is False and rc.get("test_evaluated") is False)
        c("rc_fit_scope_flags", rc.get("full_data_refit") is True and rc.get("fit_metrics_are_in_sample") is True
          and rc.get("fit_metrics_are_generalization") is False and rc.get("fit_metrics_are_oof") is False)
        c("rc_checkpoint_selection_none", "none" in str(rc.get("checkpoint_selection", "")).lower() and "last epoch" in str(rc.get("checkpoint_selection", "")).lower())
        c("rc_device_cuda", str(rc.get("device")) == "cuda" and torch.cuda.is_available() and bool(torch.cuda.is_available()))
        c("rc_environment_gpu", "GPU" in str(rc.get("environment", {}).get("gpu", "")) or "NVIDIA" in str(rc.get("environment", {}).get("gpu", "")), rc.get("environment", {}).get("gpu"))
        c("rc_threads4", int(rc.get("torch_num_threads", -1)) == 4)
        c("rc_dataset_scope", rc.get("dataset_scope", {}).get("n_rows") == EXPECTED_N and rc.get("dataset_scope", {}).get("n_clips") == EXPECTED_CLIPS
          and rc.get("dataset_scope", {}).get("uses_all_rows") is True and rc.get("dataset_scope", {}).get("uses_all_clips") is True)
        c("rc_class_counts", rc.get("class_counts_full_data") == EXPECTED_COUNTS)
        c("rc_data_hashes", rc.get("data_files_sha256") == data_hashes)
        c("rc_legacy_hashes", rc.get("legacy_sources_sha256") == legacy_hashes)
        c("rc_stage2_hashes", rc.get("stage2_sources_sha256") == stage2_hashes)
        c("rc_protocol_hash", rc.get("protocol", {}).get("sha256") == protocol_sha)
        c("rc_param_count", int(rc.get("param_count", -1)) == EXPECTED_PARAM_COUNT)

        ed = rc.get("epoch_derivation", {})
        per = deriv["per_seed"][str(seed)]
        c("rc_epoch_derivation_matches", ed.get("seed_fold_best_epochs") == per["fold_best_epochs"]
          and int(ed.get("rounded_fixed_epochs", -1)) == epochs
          and abs(float(ed.get("seed_mean", 0.0)) - float(per["mean"])) <= 1e-12
          and ed.get("sha256") == deriv_sha)

        # full-data normalization recorded in run_config equals fresh recompute
        nr = rc.get("normalization", {})
        c("rc_norm_values", all(abs(float(nr.get(k, -999.0)) - v) <= 1e-15 for k, v in EXPECTED_NORM.items()),
          {k: nr.get(k) for k in EXPECTED_NORM})
        c("rc_norm_scope", nr.get("n_rows") == EXPECTED_N and nr.get("n_clips") == EXPECTED_CLIPS and nr.get("n_valid_points") == 395815
          and nr.get("n_valid_rows") == EXPECTED_N and nr.get("ddof") == 0)
        c("rc_norm_after_refit_matches", abs(float(nr.get("after_refit", {}).get("std_x", -1)) - 1.0) < 1e-8
          and abs(float(nr.get("after_refit", {}).get("std_y", -1)) - 1.0) < 1e-8)
        c("rc_norm_valid_points_per_class", nr.get("valid_points_per_class") == [92808, 47455, 153252, 7322, 20818, 64828, 5022, 4310])

        # alpha0.35 sampler: w_c = n_c^-0.35 from full data, expected draws consistent
        sm = rc.get("sampler", {})
        wc = np.asarray(sm.get("class_weights", []), dtype=np.float64)
        wc_ref = counts.astype(np.float64) ** (-0.35)
        c("sampler_class_weights_formula", wc.shape == (8,) and maxdiff(wc, wc_ref) <= 1e-15, maxdiff(wc, wc_ref) if wc.shape == (8,) else "bad shape")
        exp_frac = wc * counts.astype(np.float64)
        exp_frac = exp_frac / exp_frac.sum()
        c("sampler_expected_fraction", maxdiff(sm.get("expected_draw_fraction", []), exp_frac) <= 1e-15)
        c("sampler_expected_count", maxdiff(sm.get("expected_draw_count_per_epoch", []), exp_frac * EXPECTED_N) <= 1e-9)
        c("sampler_settings", sm.get("family") == "alpha" and float(sm.get("alpha", -1)) == 0.35 and sm.get("replacement") is True
          and int(sm.get("num_samples_per_epoch", -1)) == EXPECTED_N)

        # history.csv: exact columns, epochs, finite, last row equals fit_metrics
        expected_cols = R.history_columns()
        c("history_header", header == expected_cols, (len(header), len(expected_cols)))
        c("history_n_rows_epochs", len(hrows) == epochs and [int(float(r["epoch"])) for r in hrows] == list(range(1, epochs + 1)))
        hist_num = np.array([[float(r[col]) for col in header] for r in hrows], dtype=np.float64)
        c("history_all_finite", bool(np.isfinite(hist_num).all()))
        c("history_fit_support_each_epoch", all(all(int(float(r[f"fit_support_{i}"])) == int(counts[i]) for i in range(8)) for r in hrows))
        last = hrows[-1]
        ff = fm["fit_metrics"]
        scalar_map = {"loss": "fit_loss", "accuracy": "fit_accuracy", "macro_precision": "fit_macro_precision",
                      "macro_recall": "fit_macro_recall", "macro_f1": "fit_macro_f1", "weighted_f1": "fit_weighted_f1"}
        hist_scalar_diff = max(abs(float(last[col]) - float(ff[k])) for k, col in scalar_map.items())
        c("history_last_row_scalars_equal_fit_metrics", hist_scalar_diff <= 1e-14, hist_scalar_diff)
        hist_pc_ok = True
        for i, pc in enumerate(ff["per_class"]):
            for metric in ("precision", "recall", "f1"):
                if abs(float(last[f"fit_{metric}_{i}"]) - float(pc[metric])) > 1e-14:
                    hist_pc_ok = False
            if int(float(last[f"fit_support_{i}"])) != int(pc["support"]):
                hist_pc_ok = False
        c("history_last_row_per_class_equal_fit_metrics", hist_pc_ok)
        hist_cm_ok = all(int(float(last[f"fit_cm_{i}_{j}"])) == int(ff["confusion_matrix"][i][j]) for i in range(8) for j in range(8))
        c("history_last_row_confusion_matrix_equal_fit_metrics", hist_cm_ok)

        # sampler per-epoch counts
        c("sampler_csv_header", srows[0] == ["epoch"] + [f"count_{i}" for i in range(8)] and len(srows) == epochs + 1)
        scount = np.array([[int(x) for x in r[1:]] for r in srows[1:]], dtype=np.int64)
        c("sampler_csv_epochs_and_totals", [int(r[0]) for r in srows[1:]] == list(range(1, epochs + 1))
          and bool((scount.sum(axis=1) == EXPECTED_N).all()))
        obs_total = scount.sum(axis=0).astype(np.int64).tolist()
        sa = fm.get("sampler_audit", {})
        c("sampler_audit_total", int(sa.get("total_draws", -1)) == epochs * EXPECTED_N
          and sa.get("observed_draw_count_total") == obs_total and int(sa.get("epochs_counted", -1)) == epochs
          and sa.get("per_epoch_total_is_n_rows") is True)
        obs_frac = np.asarray(obs_total, dtype=np.float64) / float(epochs * EXPECTED_N)
        c("sampler_audit_observed_fraction", maxdiff(sa.get("observed_draw_fraction", []), obs_frac) <= 1e-15)
        recomputed_dev = float(np.max(np.abs(obs_frac - exp_frac)) * 100.0)
        c("sampler_audit_deviation_consistent", abs(float(sa.get("max_abs_fraction_deviation_pp", -1.0)) - recomputed_dev) <= 1e-12)
        c("sampler_observed_deviation_sane", recomputed_dev <= 0.5, recomputed_dev)

        # checkpoint verification document
        c("verify_doc_status", cv.get("format") == "v2-mlp-refit-checkpoint-verification-v1" and cv.get("status") == "passed" and cv.get("all_checks_passed") is True)
        c("verify_doc_all_checks_true", isinstance(cv.get("checks"), dict) and len(cv["checks"]) >= 15 and all(v is True for v in cv["checks"].values()),
          [k for k, v in cv.get("checks", {}).items() if v is not True])
        c("verify_doc_matches_checkpoint", cv.get("checkpoint_sha256") == file_hashes["final_model.pth"]["sha256"]
          and int(cv.get("checkpoint_bytes", -1)) == file_hashes["final_model.pth"]["bytes"]
          and int(cv.get("checkpoint_epoch", -1)) == epochs and int(cv.get("fixed_epochs", -1)) == epochs)
        c("verify_doc_shape_finite", cv.get("input_shape") == [EXPECTED_N, 56] and cv.get("logits_shape") == [EXPECTED_N, 8]
          and cv.get("probs_shape") == [EXPECTED_N, 8] and cv.get("logits_all_finite") is True and cv.get("probs_all_finite") is True)
        c("verify_doc_softmax_tolerance", float(cv.get("max_abs_diff_probs_vs_softmax_of_logits", 1.0)) <= 1e-5
          and float(cv.get("probs_softmax_tolerance", 0.0)) == 1e-5 and int(cv.get("logits_recompute_batch_size", -1)) == 256)
        c("verify_doc_param_counts", int(cv.get("param_count", -1)) == EXPECTED_PARAM_COUNT
          and int(cv.get("reloaded_trainable_param_count", -1)) == EXPECTED_PARAM_COUNT
          and int(cv.get("state_dict_numel", -1)) == EXPECTED_STATE_DICT_NUMEL)

        # fit_metrics.json
        c("fm_format_status", fm.get("format") == "v2-mlp-refit-fit-metrics-v1" and fm.get("status") == "completed"
          and fm.get("task") == "task-19" and fm.get("stage") == "refit_alpha035")
        c("fm_identity", int(fm.get("seed", -1)) == seed and fm.get("config") == "alpha0.35" and float(fm.get("alpha", -1)) == 0.35
          and int(fm.get("epochs", -1)) == epochs and int(fm.get("final_epoch", -1)) == epochs and fm.get("early_stopped") is False)
        c("fm_no_holdout_flags", fm.get("full_data_refit") is True and fm.get("has_holdout") is False and fm.get("validation_used") is False
          and fm.get("old_test_used") is False and fm.get("test_evaluated") is False)
        c("fm_fit_scope_flags", fm.get("fit_metrics_are_in_sample") is True and fm.get("fit_metrics_are_generalization") is False
          and fm.get("fit_metrics_are_oof") is False and "in-sample" in str(fm.get("fit_metrics_scope", "")).lower())
        c("fm_sizes", int(fm.get("n_rows", -1)) == EXPECTED_N and int(fm.get("n_clips", -1)) == EXPECTED_CLIPS and int(fm.get("param_count", -1)) == EXPECTED_PARAM_COUNT)
        c("fm_nsamples_support", int(ff.get("n_samples", -1)) == EXPECTED_N and [int(pc["support"]) for pc in ff["per_class"]] == EXPECTED_COUNTS)
        c("fm_ckpt_doc", fm.get("checkpoint", {}).get("sha256") == file_hashes["final_model.pth"]["sha256"]
          and int(fm.get("checkpoint", {}).get("bytes", -1)) == file_hashes["final_model.pth"]["bytes"]
          and int(fm.get("checkpoint", {}).get("epoch", -1)) == epochs)
        c("fm_verification_doc", fm.get("checkpoint_verification", {}).get("all_checks_passed") is True)
        c("fm_elapsed_gpu_recorded", float(fm.get("elapsed_sec", 0.0)) > 0 and float(fm.get("training_loop_elapsed_sec", 0.0)) > 0
          and int(fm.get("peak_gpu_memory_allocated_bytes", 0)) > 0)

        # ----- independent checkpoint reload and output check -----
        ckpt_path = sdir / "final_model.pth"
        payload = load_checkpoint(ckpt_path, map_location="cpu")
        re_model = model_from_checkpoint(payload, strict=True)
        reload_metrics = None
        independent = {}
        try:
            reload_ok = True
            re_model = re_model.to("cuda")
            re_model.eval()
            reload_metrics, re_preds = legacy.evaluate_model(re_model, X_refit, labels, R.CLASS_NAMES, "cuda", want_predictions=True)
            c("independent_reload_strict_ok", True)
            c("independent_ckpt_epoch_seed_config", int(payload.get("epoch", -1)) == epochs and int(payload.get("seed", -1)) == seed
              and payload.get("config") == "alpha0.35" and float(payload.get("alpha", -1)) == 0.35)
            c("independent_ckpt_full_data_flags", payload.get("full_data_refit") is True and payload.get("run_config", {}).get("has_holdout") is False
              and payload.get("run_config", {}).get("validation_used") is False and payload.get("run_config", {}).get("status") == "completed")
            c("independent_state_dict_hash", sd_sha256(payload["model_state_dict"]) == cv.get("state_dict_sha256"))
            c("independent_param_count", int(sum(p.numel() for p in re_model.parameters())) == EXPECTED_PARAM_COUNT)
            c("independent_prediction_shapes", re_preds["probs"].shape == (EXPECTED_N, 8) and re_preds["y_pred"].shape == (EXPECTED_N,)
              and np.array_equal(re_preds["y_true"], labels))

            # fresh forward logits in eval mode
            parts = []
            with torch.no_grad():
                for start in range(0, EXPECTED_N, 256):
                    xb = torch.from_numpy(np.ascontiguousarray(X_refit[start:start + 256])).to("cuda")
                    parts.append(re_model.forward_logits(xb).float().cpu().numpy())
            logits = np.concatenate(parts, axis=0).astype(np.float32)
            lm = logits.astype(np.float64).max(axis=1, keepdims=True)
            p = np.exp(logits.astype(np.float64) - lm)
            p /= p.sum(axis=1, keepdims=True)
            re_probs = re_preds["probs"].astype(np.float64)
            sm_diff = float(np.max(np.abs(p - re_probs)))
            row_sums = re_probs.sum(axis=1)
            y_hat = logits.argmax(axis=1).astype(np.int64)
            c("independent_logits_shape_finite", tuple(logits.shape) == (EXPECTED_N, 8) and bool(np.isfinite(logits).all()))
            c("independent_probs_finite_rowsum", bool(np.isfinite(re_probs).all()) and float(row_sums.min()) >= 1.0 - 1e-5 and float(row_sums.max()) <= 1.0 + 1e-5)
            c("independent_argmax_matches_y_pred", bool(np.array_equal(y_hat, re_preds["y_pred"])))
            c("independent_probs_match_softmax", sm_diff <= 1e-5, sm_diff)

            scalar_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "loss"]
            dd = {k: abs(float(reload_metrics[k]) - float(ff[k])) for k in scalar_keys}
            pc_ok = all(abs(float(a["precision"]) - float(b["precision"])) <= 1e-12
                        and abs(float(a["recall"]) - float(b["recall"])) <= 1e-12
                        and abs(float(a["f1"]) - float(b["f1"])) <= 1e-12
                        and int(a["support"]) == int(b["support"])
                        for a, b in zip(reload_metrics["per_class"], ff["per_class"]))
            cm_ok2 = reload_metrics["confusion_matrix"] == ff["confusion_matrix"]
            c("independent_metrics_match_fit_metrics", max(dd.values()) <= 1e-12 and pc_ok and cm_ok2,
              {"max_scalar_diff": max(dd.values()), "per_class_ok": pc_ok, "cm_ok": cm_ok2})
            independent = {
                "reload_ok": True, "device": "cuda", "input_shape": [EXPECTED_N, 56],
                "logits_shape": [int(x) for x in logits.shape], "logits_all_finite": bool(np.isfinite(logits).all()),
                "logits_min": float(logits.min()), "logits_max": float(logits.max()),
                "probs_shape": [int(x) for x in re_probs.shape], "probs_all_finite": bool(np.isfinite(re_probs).all()),
                "probs_row_sum_min": float(row_sums.min()), "probs_row_sum_max": float(row_sums.max()),
                "max_abs_diff_softmax_vs_eval_probs": sm_diff,
                "argmax_matches_y_pred": bool(np.array_equal(y_hat, re_preds["y_pred"])),
                "metrics_max_scalar_diff_vs_fit_metrics": float(max(dd.values())),
                "metrics_per_class_ok": bool(pc_ok), "confusion_matrix_ok": bool(cm_ok2),
                "accuracy": float(reload_metrics["accuracy"]), "macro_f1": float(reload_metrics["macro_f1"]),
                "loss": float(reload_metrics["loss"]),
            }
        except Exception as exc:  # noqa: BLE001
            c("independent_reload_and_forward", False, repr(exc))
            independent = {"reload_ok": False, "error": repr(exc)}

        n_checks = len(ck)
        n_passed = sum(1 for v in ck.values() if v)
        total_checks += n_checks
        total_passed += n_passed
        all_errors.extend(f"seed{seed}: {e}" for e in errs)

        seed_results[str(seed)] = {
            "epochs": epochs,
            "files": file_hashes,
            "run_config_summary": {
                "status": rc.get("status"), "device": rc.get("device"), "epochs": rc.get("epochs"),
                "epochs_completed": rc.get("epochs_completed"), "elapsed_sec": rc.get("elapsed_sec"),
                "training_loop_elapsed_sec": rc.get("training_loop_elapsed_sec"),
                "peak_gpu_memory_allocated_bytes": rc.get("peak_gpu_memory_allocated_bytes"),
                "peak_gpu_memory_reserved_bytes": rc.get("peak_gpu_memory_reserved_bytes"),
                "checkpoint_selection": rc.get("checkpoint_selection"),
                "full_data_refit": rc.get("full_data_refit"), "has_holdout": rc.get("has_holdout"),
                "validation_used": rc.get("validation_used"), "old_test_used": rc.get("old_test_used"),
                "test_evaluated": rc.get("test_evaluated"), "stop_epoch": rc.get("final_epoch"),
                "sampler_audit": fm.get("sampler_audit"),
            },
            "history": {
                "n_rows": len(hrows), "n_columns": len(header),
                "fit_macro_f1_min": float(min(float(r["fit_macro_f1"]) for r in hrows)),
                "fit_macro_f1_max": float(max(float(r["fit_macro_f1"]) for r in hrows)),
                "fit_macro_f1_max_epoch": int(hrows[int(np.argmax([float(r["fit_macro_f1"]) for r in hrows]))]["epoch"]),
                "fit_macro_f1_last": float(last["fit_macro_f1"]),
                "fit_accuracy_last": float(last["fit_accuracy"]),
                "fit_loss_last": float(last["fit_loss"]),
            },
            "fit_metrics": {
                "loss": float(ff["loss"]), "accuracy": float(ff["accuracy"]), "macro_precision": float(ff["macro_precision"]),
                "macro_recall": float(ff["macro_recall"]), "macro_f1": float(ff["macro_f1"]),
                "weighted_f1": float(ff["weighted_f1"]), "n_samples": int(ff["n_samples"]),
                "per_class": ff["per_class"], "confusion_matrix": ff["confusion_matrix"],
                "fit_metrics_scope": fm.get("fit_metrics_scope"),
            },
            "checkpoint": {
                "sha256": file_hashes["final_model.pth"]["sha256"], "bytes": file_hashes["final_model.pth"]["bytes"],
                "state_dict_sha256": cv.get("state_dict_sha256"), "epoch": int(cv.get("checkpoint_epoch", -1)),
                "param_count": cv.get("param_count"), "state_dict_numel": cv.get("state_dict_numel"),
                "logits_shape": cv.get("logits_shape"), "probs_shape": cv.get("probs_shape"),
                "logits_all_finite": cv.get("logits_all_finite"), "probs_all_finite": cv.get("probs_all_finite"),
                "max_abs_diff_probs_vs_softmax_of_logits": cv.get("max_abs_diff_probs_vs_softmax_of_logits"),
                "verification_all_checks_passed": cv.get("all_checks_passed"),
                "independent": independent,
            },
            "checks": ck,
            "n_checks": n_checks, "n_passed": n_passed,
            "failed_checks": [k for k, v in ck.items() if not v],
            "errors": errs,
        }
        print(f"[validate] seed{seed}: checks {n_passed}/{n_checks} pass; failed={seed_results[str(seed)]['failed_checks']}", flush=True)

    # summary across seeds (in-sample fit only)
    keys = ["loss", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    summary = {}
    for k in keys:
        vals = [seed_results[str(s)]["fit_metrics"][k] for s in SEEDS]
        summary[k] = {"values": vals, "mean": float(np.mean(vals)), "sd_ddof1": float(np.std(vals, ddof=1))}
    summary["scope_warning"] = "All values are IN-SAMPLE fit metrics on the same 28284 rows used for normalization, sampling and training; they are NOT generalization/OOF and must not be reported as such."

    if len(all_errors) == 0:
        pass_flag = True
    else:
        pass_flag = False

    out = {
        "format": "v2-mlp-refit-validation-v1",
        "task": "task-19",
        "created_utc": created,
        "root": str(HERE),
        "pass": pass_flag,
        "n_checks": total_checks + len(top_checks),
        "n_checks_passed": total_passed + sum(1 for v in top_checks.values() if v),
        "n_errors": len(all_errors),
        "errors": all_errors,
        "top_level_checks": top_checks,
        "epoch_derivation": {"path": str(HERE / "epoch_derivation.json"), "sha256": deriv_sha,
                              "fixed_epochs": deriv.get("fixed_epochs"), "all_confirmed": deriv.get("all_confirmed")},
        "dataset": {
            "n_rows": EXPECTED_N, "n_clips": EXPECTED_CLIPS, "class_counts": EXPECTED_COUNTS,
            "n_valid_points": int(norm["n_valid_points"]), "n_valid_rows": int(norm["n_valid_rows"]),
            "n_invalid_rows": int(norm["n_invalid_rows"]),
            "full_data_mean": [float(norm["mean_x"]), float(norm["mean_y"])],
            "full_data_std": [float(norm["std_x"]), float(norm["std_y"])],
            "after_refit": norm["after_refit"],
            "max_abs_diff_vs_original_xstd_ystd": float(norm["max_abs_diff_vs_original_xstd_ystd"]),
        },
        "stage1_manifest": s1, "stage2_manifest": s2,
        "stage2_top_level_copies": copies_info,
        "input_hashes": {"data": data_hashes, "legacy": legacy_hashes, "stage2_sources": stage2_hashes, "protocol_sha256": protocol_sha},
        "seeds": seed_results,
        "summary_three_seed_fit_metrics_in_sample_by_seed": summary,
        "runtime_sec": round(time.perf_counter() - t0, 3),
    }
    out_path = HERE / "validation_refit.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print(f"[validate] PASS={pass_flag} checks={out['n_checks_passed']}/{out['n_checks']} errors={len(all_errors)} wrote {out_path}", flush=True)
    for e in all_errors[:30]:
        print("  ERROR:", e, flush=True)
    return 0 if pass_flag else 1


if __name__ == "__main__":
    raise SystemExit(main())
