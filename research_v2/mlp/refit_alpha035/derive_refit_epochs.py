#!/usr/bin/env python
"""Derive fixed full-data refit epochs from stage-2 CV alpha0.35 best epochs.

Task-19: for each seed, take the mean of its three fold best epochs (as recorded by
stage-2 alpha0.35), round to the nearest integer, and train the full-data refit for
exactly that many epochs. This script is read-only with respect to stage-2.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MLP_DIR = HERE.parent
STAGE2 = MLP_DIR / "stage2"
SEEDS = [42, 43, 44]
EXPECTED = {42: 50, 43: 50, 44: 43}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_history_best(path: Path) -> float:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return max(float(r["val_macro_f1"]) for r in rows)


def main() -> int:
    per_seed = {}
    all_ok = True
    for seed in SEEDS:
        folds = []
        for fold in range(3):
            run = STAGE2 / "runs" / f"seed{seed}" / f"fold{fold}" / "alpha0.35"
            metrics_path = run / "metrics.json"
            history_path = run / "history.csv"
            s = json.loads(metrics_path.read_text(encoding="utf-8"))
            assert s["status"] == "completed" and s["config"] == "alpha0.35" and int(s["seed"]) == seed and int(s["fold"]) == fold
            be = int(s["best_epoch"])
            hb = read_history_best(history_path)
            hb_epoch = None
            with open(history_path, "r", encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    if abs(float(r["val_macro_f1"]) - hb) < 1e-15:
                        hb_epoch = int(r["epoch"])
                        break
            folds.append({
                "fold": fold,
                "stage2_best_epoch": be,
                "stage2_best_val_macro_f1": float(s["best_val"]["macro_f1"]),
                "history_max_val_macro_f1": hb,
                "history_max_epoch": hb_epoch,
                "metrics_sha256": sha256_file(metrics_path),
                "history_sha256": sha256_file(history_path),
                "metrics_best_epoch_equals_history_argmax": bool(hb_epoch == be),
            })
            if hb_epoch != be:
                all_ok = False
        best_epochs = [f["stage2_best_epoch"] for f in folds]
        mean = sum(best_epochs) / len(best_epochs)
        rounded = int(math.floor(mean + 0.5))
        ok = (rounded == EXPECTED[seed]) and all_ok
        per_seed[str(seed)] = {
            "fold_best_epochs": best_epochs,
            "mean": mean,
            "rounded": rounded,
            "expected_by_task": EXPECTED[seed],
            "matches_task": bool(rounded == EXPECTED[seed]),
            "folds": folds,
        }
        print(f"seed{seed}: folds={best_epochs} mean={mean:.6f} rounded={rounded} expected={EXPECTED[seed]}", flush=True)
        if not ok:
            raise SystemExit(f"epoch derivation mismatch for seed {seed}")

    doc = {
        "format": "v2-mlp-refit-epoch-derivation-v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": "task-19",
        "purpose": "fixed number of full-data refit epochs = round(mean of 3 stage-2 alpha0.35 fold best_epoch values)",
        "source": "research_v2/mlp/stage2/runs/seed{seed}/fold{fold}/alpha0.35/{metrics.json,history.csv}",
        "rounding_rule": "int(floor(mean + 0.5)); no early stopping, no selection on refit",
        "per_seed": per_seed,
        "fixed_epochs": {str(s): per_seed[str(s)]["rounded"] for s in SEEDS},
        "all_confirmed": bool(all(v["matches_task"] for v in per_seed.values())),
    }
    out = HERE / "epoch_derivation.json"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out} all_confirmed={doc['all_confirmed']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
