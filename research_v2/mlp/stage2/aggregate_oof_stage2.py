#!/usr/bin/env python
"""Aggregate stage-2 MLP CV fold predictions into pooled OOF + protocol gate assessment."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

STAGE2 = Path(__file__).resolve().parent
MLP = STAGE2.parent
ROOT = MLP.parents[1]
sys.path.insert(0, str(ROOT / "mlp_work"))
sys.path.insert(0, str(ROOT / "research_v2" / "protocol"))
sys.path.insert(0, str(STAGE2))
from train_mlp import compute_classification_metrics  # noqa: E402
import oof_metrics as om  # noqa: E402
from stage2_configs import (  # noqa: E402
    ALPHA_CONFIGS, CLASS_NAMES, CONFIG_ORDER, RARE_CLASSES, SAMPLER_FAMILY, TARGETED_CONFIGS,
)

N = 28284
DATASET = ROOT / "data" / "mlp_dslmf_v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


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


def load_run(runs_dir: Path, seed: int, fold: int, config: str) -> Path:
    return runs_dir / f"seed{seed}" / f"fold{fold}" / config


def summarize_arrays(y_true, y_pred, fold_arr):
    """Same metric definitions/order as the stage-1 aggregator (legacy compute_classification_metrics)."""
    pooled = compute_classification_metrics(y_true, y_pred, CLASS_NAMES)
    per_fold = {}
    for f in range(3):
        m = fold_arr == f
        per_fold[str(f)] = compute_classification_metrics(y_true[m], y_pred[m], CLASS_NAMES)
    f1s = [per_fold[str(f)]["macro_f1"] for f in range(3)]
    accs = [per_fold[str(f)]["accuracy"] for f in range(3)]
    return {"pooled": pooled, "per_fold": per_fold,
            "mean_fold_macro_f1": float(np.mean(f1s)),
            "sd_fold_macro_f1": float(np.std(f1s, ddof=1)),
            "mean_fold_accuracy": float(np.mean(accs)),
            "sd_fold_accuracy": float(np.std(accs, ddof=1))}


def baseline_from_stage1(stage1_summary_path: Path, npz_path: Path):
    """Load frozen stage1 seed42 baseline OOF npz, recompute metrics, cross-check summary numbers."""
    z = np.load(npz_path, allow_pickle=False)
    y_true = z["y_true"].astype(np.int64); y_pred = z["y_pred"].astype(np.int64)
    fold_arr = z["fold"].astype(np.int64)
    s = summarize_arrays(y_true, y_pred, fold_arr)
    s1 = json.load(open(stage1_summary_path, "r", encoding="utf-8"))["oof"]["42"]["baseline"]
    for key in ("mean_fold_macro_f1", "mean_fold_accuracy"):
        assert abs(s[key] - s1[key]) < 1e-12, (key, s[key], s1[key])
    for key in ("accuracy", "macro_f1"):
        assert abs(s["pooled"][key] - s1["pooled"][key]) < 1e-12, (key, s["pooled"][key], s1["pooled"][key])
    for f in range(3):
        assert abs(s["per_fold"][str(f)]["macro_f1"] - s1["per_fold"][str(f)]["macro_f1"]) < 1e-12
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--runs-dir", default=str(STAGE2 / "runs"))
    ap.add_argument("--out-dir", default=str(STAGE2 / "oof"))
    ap.add_argument("--summary", default=str(STAGE2 / "summary_stage2.json"))
    ap.add_argument("--folds-json", default=str(ROOT / "research_v2" / "protocol" / "mlp_folds.json"))
    ap.add_argument("--stage1-summary", default=str(MLP / "summary.json"))
    ap.add_argument("--stage1-baseline-npz", default=str(MLP / "oof" / "baseline_seed42.npz"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs_dir, out_dir = Path(args.runs_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proto = json.load(open(args.folds_json, "r", encoding="utf-8"))
    labels = np.load(DATASET / "labels.npy", allow_pickle=False).astype(np.int64)
    row_to_fold = np.asarray(proto["row_to_fold"], dtype=np.int64)

    oofs = {}   # (seed, cfg) -> summary dict
    run_rows = []
    baseline_meta = {}
    for seed in seeds:
        # ---- baseline (stage1 frozen seed42, or stage2 runs for seeds 43/44) ----
        bdirs = [load_run(runs_dir, seed, f, "baseline") for f in (0, 1, 2)]
        if all((p / "val_predictions.npz").is_file() for p in bdirs):
            # aggregate stage2 baseline runs (used only when 3-seed stage is triggered)
            parts = [np.load(p / "val_predictions.npz", allow_pickle=False) for p in bdirs]
            all_idx = np.concatenate([parts[f]["row_indices"] for f in range(3)])
            assert len(all_idx) == N and len(np.unique(all_idx)) == N
            order = np.argsort(all_idx)
            y_true = np.concatenate([parts[f]["y_true"] for f in range(3)])[order].astype(np.int64)
            y_pred = np.concatenate([parts[f]["y_pred"] for f in range(3)])[order].astype(np.int64)
            fold_arr = np.concatenate([parts[f]["fold"] for f in range(3)])[order].astype(np.int64)
            assert np.array_equal(y_true, labels)
            assert np.array_equal(fold_arr, row_to_fold)
            base = summarize_arrays(y_true, y_pred, fold_arr)
            baseline_meta[str(seed)] = {"source": "stage2_runs", "runs_dir": str(runs_dir)}
        elif seed == 42:
            base = baseline_from_stage1(Path(args.stage1_summary), Path(args.stage1_baseline_npz))
            baseline_meta[str(seed)] = {"source": "stage1_frozen_seed42", "npz": args.stage1_baseline_npz,
                                        "npz_sha256": sha256_file(Path(args.stage1_baseline_npz)),
                                        "stage1_summary": args.stage1_summary}
        else:
            print(f"[agg] no baseline for seed{seed} (stage2 runs + stage1 only seed42); skip", flush=True)
            continue
        oofs[(seed, "baseline")] = base
        print(f"[agg] baseline seed{seed}: OOF acc={base['pooled']['accuracy']:.4f} macroF1={base['pooled']['macro_f1']:.4f} meanFoldF1={base['mean_fold_macro_f1']:.4f}", flush=True)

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
            assert np.array_equal(y_true, labels), "OOF y_true mismatch vs labels.npy"
            assert np.array_equal(fold_arr, row_to_fold), "OOF fold mismatch vs protocol row_to_fold"
            assert probs.shape == (N, 8) and np.isfinite(probs).all()
            assert np.abs(probs.sum(axis=1) - 1.0).max() < 1e-4
            assert np.array_equal(probs.argmax(axis=1).astype(np.int64), y_pred)
            cur = summarize_arrays(y_true, y_pred, fold_arr)
            for f in range(3):
                rm = json.load(open(rp[f] / "metrics.json", "r", encoding="utf-8"))
                bv = rm["best_val"]
                assert abs(bv["macro_f1"] - cur["per_fold"][str(f)]["macro_f1"]) < 1e-9, (cfg, seed, f)
                assert abs(bv["accuracy"] - cur["per_fold"][str(f)]["accuracy"]) < 1e-9
                assert rm.get("old_test_used") is False and rm.get("val_distribution_changed") is False
                run_rows.append({"config": cfg, "seed": seed, "fold": f, "family": SAMPLER_FAMILY[cfg],
                                 "alpha": ALPHA_CONFIGS.get(cfg),
                                 "best_epoch": int(rm["best_epoch"]), "elapsed_sec": rm.get("elapsed_sec"),
                                 "val_macro_f1": cur["per_fold"][str(f)]["macro_f1"],
                                 "val_accuracy": cur["per_fold"][str(f)]["accuracy"],
                                 "val_loss": bv["loss"], "val_n": cur["per_fold"][str(f)]["n_samples"],
                                 "per_class_f1": [c["f1"] for c in cur["per_fold"][str(f)]["per_class"]],
                                 "per_class_recall": [c["recall"] for c in cur["per_fold"][str(f)]["per_class"]],
                                 "confusion_matrix": cur["per_fold"][str(f)]["confusion_matrix"]})
            np.savez_compressed(out_dir / f"{cfg}_seed{seed}.npz", y_true=y_true, y_pred=y_pred, probs=probs,
                                row_indices=np.arange(N, dtype=np.int64), fold=fold_arr, clip_ids=clip_ids,
                                class_names=np.array(CLASS_NAMES))
            oofs[(seed, cfg)] = cur
            doc = {"format": "v2-mlp-stage2-oof-v1", "seed": seed, "config": cfg, "family": SAMPLER_FAMILY[cfg],
                   "alpha": ALPHA_CONFIGS.get(cfg), "pooled_oof": cur["pooled"], "per_fold": cur["per_fold"],
                   "mean_fold_macro_f1": cur["mean_fold_macro_f1"], "sd_fold_macro_f1": cur["sd_fold_macro_f1"],
                   "mean_fold_accuracy": cur["mean_fold_accuracy"], "sd_fold_accuracy": cur["sd_fold_accuracy"],
                   "class_names": CLASS_NAMES, "rare_classes": RARE_CLASSES,
                   "sampler": "stage2 pre-registered sampler (see stage2_spec.json)",
                   "metric_definitions": {"primary": "pooled OOF Macro-F1; also mean±sd over 3 fold Macro-F1s",
                                          "macro_f1": "sklearn f1_score(labels=0..7, average=macro, zero_division=0)",
                                          "accuracy": "overall OOF accuracy"}}
            with open(out_dir / f"{cfg}_seed{seed}.json", "w", encoding="utf-8") as fh:
                json.dump(_jsonable(doc), fh, ensure_ascii=False, indent=2)
            print(f"[agg] {cfg} seed{seed}: OOF acc={cur['pooled']['accuracy']:.4f} macroF1={cur['pooled']['macro_f1']:.4f} "
                  f"meanFoldF1={cur['mean_fold_macro_f1']:.4f}", flush=True)

    # ---- protocol gate assessment: oof_metrics.gate_assessment (authoritative) ----
    gates = {}
    for seed in seeds:
        if (seed, "baseline") not in oofs:
            continue
        base = oofs[(seed, "baseline")]
        gs = {}
        for cfg in CONFIG_ORDER:
            if (seed, cfg) not in oofs:
                continue
            gate = om.gate_assessment(oofs[(seed, cfg)], base)
            gate["family"] = SAMPLER_FAMILY[cfg]
            gate["alpha"] = ALPHA_CONFIGS.get(cfg)
            gate["sampler"] = (f"alpha={ALPHA_CONFIGS[cfg]}" if cfg in ALPHA_CONFIGS else
                              f"rare x{TARGETED_CONFIGS[cfg]['rare_mult']}" +
                              (f", stoop x{TARGETED_CONFIGS[cfg]['stoop_mult']}" if TARGETED_CONFIGS[cfg]['stoop_mult'] is not None else ""))
            gs[cfg] = gate
            crit = gate["criteria"]
            print(f"[gate] {cfg} seed{seed}: meanFold gain={gate['mean_fold_macro_f1_gain_pp']:+.2f}pp "
                  f"pooled={gate['pooled_macro_f1_gain_pp']:+.2f}pp acc={gate['pooled_accuracy_delta_pp']:+.2f}pp "
                  f"folds={gate['folds_improved']} rare={gate['rare_classes_improved']} PASS={gate['gate_pass']}", flush=True)
            if not gate["gate_pass"]:
                print("        failed: " + ", ".join(k for k, v in crit.items() if not v), flush=True)
        gates[str(seed)] = gs

    # ---- summary_stage2.json ----
    summary = {
        "format": "v2-mlp-stage2-summary-v1", "generated_utc": utc_now(),
        "owner": "v2-mlp", "task": "task-16",
        "protocol": {"path": "research_v2/protocol/mlp_folds.json", "sha256": sha256_file(Path(args.folds_json)),
                     "schema": proto.get("schema"), "seed": proto.get("seed")},
        "preregistration": {"spec": str(STAGE2 / "stage2_spec.json"), "spec_sha256": sha256_file(STAGE2 / "stage2_spec.json"),
                            "md": str(STAGE2 / "STAGE2_PREREGISTRATION.md"),
                            "md_sha256": sha256_file(STAGE2 / "STAGE2_PREREGISTRATION.md")},
        "baseline_meta": baseline_meta,
        "gate_thresholds": dict(om.GATE),
        "candidates": {cfg: {"family": SAMPLER_FAMILY[cfg], "alpha": ALPHA_CONFIGS.get(cfg),
                             **({k: v for k, v in TARGETED_CONFIGS[cfg].items() if k != "family"} if cfg in TARGETED_CONFIGS else {})}
                       for cfg in CONFIG_ORDER},
        "gates": gates, "runs": run_rows,
        "oof": {str(seed): {cfg: {k: v for k, v in oofs[(seed, cfg)].items()}
                            for cfg in (["baseline"] + CONFIG_ORDER) if (seed, cfg) in oofs} for seed in seeds},
        "seeds_completed": sorted(set(int(k[0]) for k in oofs)),
    }
    promotable, best = [], None
    if "42" in gates and gates["42"]:
        passing = [(cfg, v) for cfg, v in gates["42"].items() if v["gate_pass"]]
        promotable = [cfg for cfg, _ in passing]
        if passing:
            cfg, v = max(passing, key=lambda kv: kv[1]["mean_fold_macro_f1_gain_pp"])
            best = {"seed": 42, "config": cfg, "mean_fold_macro_f1": v["candidate_mean_fold_macro_f1"],
                    "mean_fold_macro_f1_gain_pp": v["mean_fold_macro_f1_gain_pp"],
                    "pooled_macro_f1": oofs[(42, cfg)]["pooled"]["macro_f1"],
                    "pooled_accuracy": oofs[(42, cfg)]["pooled"]["accuracy"]}
    summary["promotable_seed42"] = promotable
    summary["best_candidate_seed42"] = best
    with open(args.summary, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(summary), fh, ensure_ascii=False, indent=2)
    print(f"[agg] wrote {args.summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
