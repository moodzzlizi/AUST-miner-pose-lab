#!/usr/bin/env python
"""Aggregate v2 MLP CV fold predictions into pooled OOF metrics + gate assessment."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "mlp_work"))
from train_mlp import compute_classification_metrics  # noqa: E402

CLASS_NAMES = ["walking", "sitting", "standing", "operation", "stoop", "lean_against", "tumble", "climb_over"]
RARE_CLASSES = ["operation", "tumble", "climb_over"]
CONFIG_ORDER = ["baseline", "alpha0.50", "alpha0.75", "alpha1.00"]
ALPHAS = {"baseline": None, "alpha0.50": 0.5, "alpha0.75": 0.75, "alpha1.00": 1.0}
N = 28284

# operational gate thresholds from WORKFLOW.md
# Dual-aggregate gate per protocol PROTOCOL.md §3 (v2-protocol, frozen):
# mean-fold Macro-F1 gain >= 2pp AND pooled Macro-F1 gain >= 2pp (both), >=2/3 folds, acc drop <=1pp,
# >=1 rare class pooled F1 >= +5pp with recall delta > 0.
GATE = {"mean_fold_macro_f1_gain_pp_min": 2.0, "pooled_macro_f1_gain_pp_min": 2.0, "folds_improved_min": 2,
        "accuracy_drop_pp_max": 1.0, "rare_class_f1_gain_pp_min": 5.0}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def load_run(runs_dir: Path, seed: int, fold: int, config: str):
    return runs_dir / f"seed{seed}" / f"fold{fold}" / config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--runs-dir", default=str(HERE / "runs"))
    ap.add_argument("--out-dir", default=str(HERE / "oof"))
    ap.add_argument("--summary", default=str(HERE / "summary.json"))
    ap.add_argument("--folds-json", default=str(HERE.parent / "protocol" / "mlp_folds.json"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs_dir, out_dir = Path(args.runs_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    oofs = {}   # (seed, config) -> dict with metrics + arrays
    run_rows = []
    for seed in seeds:
        for cfg in CONFIG_ORDER:
            rp = [load_run(runs_dir, seed, f, cfg) for f in (0, 1, 2)]
            if not all((p / "val_predictions.npz").is_file() and (p / "metrics.json").is_file() for p in rp):
                print(f"[agg] skip incomplete {cfg} seed{seed}", flush=True)
                continue
            parts = [np.load(p / "val_predictions.npz", allow_pickle=False) for p in rp]
            all_idx = np.concatenate([parts[f]["row_indices"] for f in range(3)])
            assert len(all_idx) == N, (cfg, seed, len(all_idx))
            assert len(np.unique(all_idx)) == N, f"duplicate OOF rows for {cfg} seed{seed}"
            order = np.argsort(all_idx)
            y_true = np.concatenate([parts[f]["y_true"] for f in range(3)])[order].astype(np.int64)
            y_pred = np.concatenate([parts[f]["y_pred"] for f in range(3)])[order].astype(np.int64)
            probs = np.concatenate([parts[f]["probs"] for f in range(3)])[order].astype(np.float32)
            fold_arr = np.concatenate([parts[f]["fold"] for f in range(3)])[order].astype(np.int64)
            clip_ids = np.concatenate([parts[f]["clip_ids"] for f in range(3)])[order]
            assert np.array_equal(np.sort(all_idx), np.arange(N))
            assert np.array_equal(y_true, np.load(ROOT / "data" / "mlp_dslmf_v1" / "labels.npy")), "OOF y_true mismatch vs labels.npy"
            # probs sanity
            assert probs.shape == (N, 8) and np.isfinite(probs).all()
            assert np.abs(probs.sum(axis=1) - 1.0).max() < 1e-4
            assert np.array_equal(probs.argmax(axis=1).astype(np.int64), y_pred)
            pooled = compute_classification_metrics(y_true, y_pred, CLASS_NAMES)
            per_fold = {}
            for f in range(3):
                m = fold_arr == f
                met = compute_classification_metrics(y_true[m], y_pred[m], CLASS_NAMES)
                per_fold[str(f)] = met
                # cross-check vs the run metrics.json best_val
                rm = json.load(open(rp[f] / "metrics.json", "r", encoding="utf-8"))
                bv = rm["best_val"]
                assert abs(bv["macro_f1"] - met["macro_f1"]) < 1e-9, (cfg, seed, f, bv["macro_f1"], met["macro_f1"])
                assert abs(bv["accuracy"] - met["accuracy"]) < 1e-9
                run_rows.append({"config": cfg, "seed": seed, "fold": f, "alpha": ALPHAS[cfg],
                                 "best_epoch": int(rm["best_epoch"]), "elapsed_sec": rm.get("elapsed_sec"),
                                 "val_macro_f1": met["macro_f1"], "val_accuracy": met["accuracy"],
                                 "val_loss": bv["loss"], "val_n": met["n_samples"],
                                 "per_class_f1": [c["f1"] for c in met["per_class"]],
                                 "per_class_recall": [c["recall"] for c in met["per_class"]],
                                 "confusion_matrix": met["confusion_matrix"]})
            np.savez_compressed(out_dir / f"{cfg}_seed{seed}.npz", y_true=y_true, y_pred=y_pred, probs=probs,
                                row_indices=np.arange(N, dtype=np.int64), fold=fold_arr, clip_ids=clip_ids,
                                y_pred_argmax_unused=np.zeros(0, dtype=np.int64))
            oofs[(seed, cfg)] = {"pooled": pooled, "per_fold": per_fold,
                                 "mean_fold_macro_f1": float(np.mean([per_fold[str(f)]["macro_f1"] for f in range(3)])),
                                 "sd_fold_macro_f1": float(np.std([per_fold[str(f)]["macro_f1"] for f in range(3)], ddof=1)),
                                 "mean_fold_accuracy": float(np.mean([per_fold[str(f)]["accuracy"] for f in range(3)])),
                                 "sd_fold_accuracy": float(np.std([per_fold[str(f)]["accuracy"] for f in range(3)], ddof=1)),
                                 "std_fold_macro_f1": float(np.std([per_fold[str(f)]["macro_f1"] for f in range(3)], ddof=1))}
            doc = {"format": "v2-mlp-oof-v1", "seed": seed, "config": cfg, "alpha": ALPHAS[cfg],
                   "pooled_oof": pooled, "per_fold": per_fold,
                   "mean_fold_macro_f1": oofs[(seed, cfg)]["mean_fold_macro_f1"],
                   "sd_fold_macro_f1": oofs[(seed, cfg)]["sd_fold_macro_f1"],
                   "mean_fold_accuracy": oofs[(seed, cfg)]["mean_fold_accuracy"],
                   "sd_fold_accuracy": oofs[(seed, cfg)]["sd_fold_accuracy"],
                   "class_names": CLASS_NAMES, "rare_classes": RARE_CLASSES,
                   "metric_definitions": {"primary": "pooled clip-grouped OOF Macro-F1; also mean±sd over the 3 fold Macro-F1s",
                                          "macro_f1": "sklearn f1_score(labels=0..7, average=macro, zero_division=0)",
                                          "accuracy": "overall OOF accuracy"}}
            with open(out_dir / f"{cfg}_seed{seed}.json", "w", encoding="utf-8") as fh:
                json.dump(_jsonable(doc), fh, ensure_ascii=False, indent=2)
            print(f"[agg] {cfg} seed{seed}: OOF acc={pooled['accuracy']:.4f} macroF1={pooled['macro_f1']:.4f} "
                  f"meanFoldF1={oofs[(seed, cfg)]['mean_fold_macro_f1']:.4f}", flush=True)

    # ---- gate assessment (alpha vs baseline, same seed) ----
    gates = {}
    for seed in seeds:
        if (seed, "baseline") not in oofs:
            continue
        base = oofs[(seed, "baseline")]
        gs = {}
        for cfg in CONFIG_ORDER:
            if cfg == "baseline" or (seed, cfg) not in oofs:
                continue
            cur = oofs[(seed, cfg)]
            pf_base = base["per_fold"]
            pf_cur = cur["per_fold"]
            fold_f1_delta_pp = {str(f): 100.0 * (pf_cur[str(f)]["macro_f1"] - pf_base[str(f)]["macro_f1"]) for f in range(3)}
            folds_improved = [f for f in range(3) if pf_cur[str(f)]["macro_f1"] > pf_base[str(f)]["macro_f1"]]
            mean_fold_gain_pp = 100.0 * (cur["mean_fold_macro_f1"] - base["mean_fold_macro_f1"])
            pooled_gain_pp = 100.0 * (cur["pooled"]["macro_f1"] - base["pooled"]["macro_f1"])
            acc_delta_pp = 100.0 * (cur["pooled"]["accuracy"] - base["pooled"]["accuracy"])
            mean_fold_acc_delta_pp = 100.0 * (cur["mean_fold_accuracy"] - base["mean_fold_accuracy"])
            pc_base = {c["class_name"]: c for c in base["pooled"]["per_class"]}
            pc_cur = {c["class_name"]: c for c in cur["pooled"]["per_class"]}
            per_class_delta = {name: {"f1_delta_pp": 100.0 * (pc_cur[name]["f1"] - pc_base[name]["f1"]),
                                      "recall_delta_pp": 100.0 * (pc_cur[name]["recall"] - pc_base[name]["recall"]),
                                      "f1": pc_cur[name]["f1"], "recall": pc_cur[name]["recall"],
                                      "support": pc_cur[name]["support"]} for name in CLASS_NAMES}
            rare_improved = [name for name in RARE_CLASSES
                             if per_class_delta[name]["f1_delta_pp"] >= GATE["rare_class_f1_gain_pp_min"]
                             and per_class_delta[name]["recall_delta_pp"] > 0]
            crit = {
                "mean_fold_macro_f1_gain_pp_ge_2": bool(mean_fold_gain_pp >= GATE["mean_fold_macro_f1_gain_pp_min"]),
                "pooled_macro_f1_gain_pp_ge_2": bool(pooled_gain_pp >= GATE["pooled_macro_f1_gain_pp_min"]),
                "at_least_2_of_3_folds_improved": bool(len(folds_improved) >= GATE["folds_improved_min"]),
                "accuracy_drop_pp_le_1": bool(acc_delta_pp >= -GATE["accuracy_drop_pp_max"]),
                "at_least_one_rare_class_clearly_improved": bool(len(rare_improved) > 0),
            }
            gs[cfg] = {"alpha": ALPHAS[cfg], "baseline_mean_fold_macro_f1": base["mean_fold_macro_f1"],
                       "candidate_mean_fold_macro_f1": cur["mean_fold_macro_f1"],
                       "mean_fold_macro_f1_gain_pp": mean_fold_gain_pp,
                       "pooled_macro_f1_gain_pp": pooled_gain_pp,
                       "pooled_accuracy_delta_pp": acc_delta_pp,
                       "mean_fold_accuracy_delta_pp": mean_fold_acc_delta_pp,
                       "fold_macro_f1_delta_pp": fold_f1_delta_pp,
                       "folds_improved": folds_improved, "n_folds_improved": len(folds_improved),
                       "per_class_delta": per_class_delta, "rare_classes_improved": rare_improved,
                       "criteria": crit, "gate_pass": bool(all(crit.values()))}
            print(f"[gate] {cfg} seed{seed}: meanFoldF1 gain={mean_fold_gain_pp:+.2f}pp pooled={pooled_gain_pp:+.2f}pp "
                  f"acc={acc_delta_pp:+.2f}pp folds_improved={folds_improved} rare={rare_improved} PASS={all(crit.values())}", flush=True)
        gates[str(seed)] = gs

    # ---- summary.json ----
    proto = json.load(open(args.folds_json, "r", encoding="utf-8"))
    norm_by_fold = {}
    for f in (0, 1, 2):
        p = load_run(runs_dir, seeds[0], f, "baseline") / "run_config.json"
        if p.is_file():
            rc = json.load(open(p, "r", encoding="utf-8"))
            norm_by_fold[str(f)] = rc["normalization"]
    summary = {
        "format": "v2-mlp-summary-v1", "generated_utc": utc_now(),
        "owner": "v2-mlp", "task": "task-14 / task-11",
        "protocol": {"path": "research_v2/protocol/mlp_folds.json", "schema": proto.get("schema"),
                     "seed": proto.get("seed"), "num_clips": proto.get("num_clips")},
        "configs": {"definitions": {"baseline": "M0, uniform shuffle (no sampler)",
                                    "alpha0.50": "WeightedRandomSampler n_c^-0.50",
                                    "alpha0.75": "WeightedRandomSampler n_c^-0.75",
                                    "alpha1.00": "WeightedRandomSampler n_c^-1.00 (fully balanced)"},
                     "M0_config": {"architecture": "56->128->64->8, BatchNorm1d, ReLU, Dropout(.3,.2)",
                                   "epochs": 60, "batch_size": 128, "optimizer": "AdamW", "lr": 1e-3,
                                   "weight_decay": 1e-4, "class_weighting": "none", "label_smoothing": 0.0,
                                   "selection": "max val Macro-F1, tie lower val loss, tie earlier epoch",
                                   "loss": "plain CE"}},
        "normalization": {"per_fold": norm_by_fold,
                          "summary": "old mlp_dslmf_v1 train-107 standardization inverted on valid points, then mean/std refit on fold-train valid points only; val never used in fit; conf/valid_mask untouched; invalid points all-zero"},
        "gates": gates, "gate_thresholds": GATE,
        "runs": run_rows,
        "oof": {str(seed): {cfg: {k: v for k, v in oofs[(seed, cfg)].items()} for cfg in CONFIG_ORDER if (seed, cfg) in oofs} for seed in seeds},
        "seeds_completed": sorted(set(int(k[0]) for k in oofs)),
    }
    # best candidate: highest mean_fold_macro_f1 among seed42 alpha configs that pass gate
    best = None
    if "42" in gates and gates["42"]:
        passing = [(cfg, v) for cfg, v in gates["42"].items() if v["gate_pass"]]
        if passing:
            cfg, v = max(passing, key=lambda kv: kv[1]["mean_fold_macro_f1_gain_pp"])
            best = {"seed": 42, "config": cfg, "mean_fold_macro_f1": v["candidate_mean_fold_macro_f1"],
                    "mean_fold_macro_f1_gain_pp": v["mean_fold_macro_f1_gain_pp"],
                    "pooled_macro_f1": oofs[(42, cfg)]["pooled"]["macro_f1"],
                    "pooled_accuracy": oofs[(42, cfg)]["pooled"]["accuracy"]}
    summary["best_candidate_seed42"] = best
    with open(args.summary, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(summary), fh, ensure_ascii=False, indent=2)
    print(f"[agg] wrote {args.summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
