#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build and verify a fixed 3-fold clip-grouped CV for ST-GCN DSLMF v2.

Scope
-----
Reads only D:/kuangshan/data/stgcn_dslmf_v2. Writes only under
D:/kuangshan/stgcn_work/tuning_v3:

  build_cv_folds.py                 this script
  cv_folds.json                     global CV manifest
  folds/fold0 ... fold2/            trainer-ready fold directories
  folds/verification_summary.json   result of the disk-level acceptance checks

No model is trained, no model metric is read, and the old v2 train/val/test
split is NOT used to choose folds. Fold selection sees only, for each of the
97 clips, its vector of 8 per-class window counts.

Usage
-----
  python build_cv_folds.py              # build all outputs, then verify
  python build_cv_folds.py --verify-only
  python build_cv_folds.py --build-only

Conventions
-----------
* global window index i in [0,1936) is row i of concat(v2 train_data.npy,
  val_data.npy, test_data.npy). The v2 windows_metadata.jsonl is in exactly
  that train -> val -> test order; this is asserted from names, labels and
  index_in_split. It is also row i of the global windows_metadata used to
  build the folds.
* In fold f: val windows = windows of the clips assigned to fold f; train
  windows = all remaining windows (the other two folds; complement over all
  1936). Every clip is wholly in one fold.
* v2 standardization: for valid points (valid_mask > 0.5)
      x_std = (raw_x - mean_x_v2) / std_x_v2
  and 0 otherwise (same for y). Raw values are recovered as
      raw = x_std * std_x_v2 + mean_x_v2
  (only the v2 train-only stats recorded in dataset_meta are used).
  For each fold we refit mean/std with ddof=0 on THAT FOLD'S TRAIN valid
  points (float64), then re-standardize x/y in both train_data.npy and
  val_data.npy with those fold-train stats. Invalid positions stay exactly 0
  in all four channels; confidence and valid_mask are copied unchanged.
  Validation points are transformed with the fold-train stats (not refit).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pickle
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
V2_DIR = Path("D:/kuangshan/data/stgcn_dslmf_v2")
FOLDS_DIR = HERE / "folds"
CV_MANIFEST_PATH = HERE / "cv_folds.json"
VERIFICATION_SUMMARY_PATH = FOLDS_DIR / "verification_summary.json"
NL = chr(10)

SEED = 20261224
NUM_FOLDS = 3
SPLITS = ("train", "val", "test")
ZT_CLIPS = ("zt1", "zt2", "zt5")
ZT_FIXED_FOLD = {"zt1": 0, "zt2": 1, "zt5": 2}
RARE_CLASSES = (3, 7)  # operation, climb_over

CLASS_NAMES_EXPECTED = [
    "walking", "sitting", "standing", "operation",
    "stoop", "lean_against", "tumble", "climb_over",
]
CHANNELS_EXPECTED = ["x_std", "y_std", "confidence", "valid_mask"]

# Fixed search configuration (recorded in cv_folds.json -> search).
SEARCH_RESTARTS = 24
SEARCH_ITERATIONS = 15000
SEARCH_T0 = 2.0
SEARCH_TEND = 0.002
SEARCH_SINGLE_PROB = 0.7

CV_SCHEMA = "stgcn-dslmf-v2-cv-folds-v1"
FOLD_META_SCHEMA = "stgcn-dslmf-v2-cvfold-v1"
FOLD_INFO_SCHEMA = "stgcn-dslmf-v2-cv-fold-info-v1"
FOLD_SPLIT_SCHEMA = "stgcn-dslmf-v2-cv-fold-split-v1"
VERIFY_SCHEMA = "stgcn-dslmf-v2-cv-verification-summary-v1"

FOLD_REQUIRED_FILES = [
    "train_data.npy", "val_data.npy",
    "train_label.pkl", "val_label.pkl",
    "dataset_meta.json", "windows_metadata.jsonl",
    "split_manifest.json", "fold_info.json",
]
FOLD_ARRAY_FILES = [
    "train_data.npy", "val_data.npy",
    "train_label.pkl", "val_label.pkl",
    "dataset_meta.json", "windows_metadata.jsonl",
    "split_manifest.json",
]

TOL_TRAIN_MEAN = 1e-5       # |valid train mean| after fold standardization
TOL_TRAIN_STD = 1e-5        # |valid train std - 1| after fold standardization
TOL_INVERSE_OLD = 1e-6      # recovered v2 old-train stats vs stored v2 stats
TOL_ROUNDTRIP = 1e-5        # normalized -> raw -> source raw
TOL_RECOMPUTE = 1e-6        # raw + fold stats -> saved normalized arrays


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + NL, encoding="utf-8")


def load_jsonl(path: Path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    text = NL.join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows) + NL
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# source load + alignment assertions
# ---------------------------------------------------------------------------
def load_source() -> dict:
    """Load v2 arrays/labels/metadata and assert global row alignment."""
    names_needed = ["dataset_meta.json", "split_manifest.json", "windows_metadata.jsonl"]
    for sp in SPLITS:
        names_needed += [sp + "_data.npy", sp + "_label.pkl"]
    missing = [n for n in names_needed if not (V2_DIR / n).is_file()]
    if missing:
        raise FileNotFoundError("missing v2 files: " + ", ".join(missing))

    meta = read_json(V2_DIR / "dataset_meta.json")
    manifest = read_json(V2_DIR / "split_manifest.json")
    rows = load_jsonl(V2_DIR / "windows_metadata.jsonl")

    assert meta["schema_version"] == "stgcn-dslmf-v2"
    assert meta["class_names"] == CLASS_NAMES_EXPECTED
    assert meta["channels"] == CHANNELS_EXPECTED
    assert int(meta["num_classes"]) == 8 and int(meta["T"]) == 8
    assert int(meta["num_keypoints"]) == 14 and int(meta["M"]) == 1
    assert int(meta["n_windows"]) == len(rows) == 1936

    split_x = {}
    split_names = {}
    split_labels = {}
    split_sizes = {}
    split_class_counts = {}
    offsets = {}
    max_valid_ratio_diff = 0.0
    off = 0
    for sp in SPLITS:
        x = np.load(V2_DIR / (sp + "_data.npy"), allow_pickle=False)
        with open(V2_DIR / (sp + "_label.pkl"), "rb") as fh:
            names, labels = pickle.load(fh)
        names = list(names)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)

        assert x.dtype == np.float32, (sp, x.dtype)
        assert x.ndim == 5 and x.shape[1:] == (4, 8, 14, 1), (sp, x.shape)
        assert x.shape[0] == len(names) == labels.shape[0], sp
        assert np.isfinite(x).all(), sp
        assert x.dtype == np.float32
        assert int(labels.min()) >= 0 and int(labels.max()) < 8

        rsp = [r for r in rows if r["split"] == sp]
        assert len(rsp) == len(names), (sp, len(rsp), len(names))
        assert [r["index_in_split"] for r in rsp] == list(range(len(names))), sp
        assert [r["window_id"] for r in rsp] == names, sp
        assert [int(r["label"]) for r in rsp] == labels.tolist(), sp

        mask = x[:, 3, :, :, 0] > 0.5
        assert bool(np.all((x[:, 3] == 0) | (x[:, 3] == 1))), sp
        arr4 = x[..., 0].transpose(0, 2, 3, 1)  # (N,8,14,4)
        assert bool(np.all(arr4[~mask] == 0)), sp
        conf = x[:, 2, :, :, 0]
        assert bool(np.isfinite(conf).all()) and float(conf.min()) >= 0.0 and float(conf.max()) <= 1.0
        d = float(np.max(np.abs(mask.mean(axis=(1, 2)) - np.asarray([float(r["valid_ratio"]) for r in rsp], dtype=np.float64))))
        max_valid_ratio_diff = max(max_valid_ratio_diff, d)
        assert d < 1e-5, (sp, d)

        bc = np.bincount(labels, minlength=8)
        ss = meta["split_summary"][sp]
        assert int(ss["windows"]) == len(names)
        assert list(ss["class_window_counts"]) == bc.tolist()

        split_x[sp] = x
        split_names[sp] = names
        split_labels[sp] = labels
        split_sizes[sp] = len(names)
        split_class_counts[sp] = bc.tolist()
        offsets[sp] = off
        off += len(names)

    assert off == len(rows) == 1936

    global_names = []
    for sp in SPLITS:
        global_names.extend(split_names[sp])
    global_labels = np.concatenate([split_labels[sp] for sp in SPLITS], axis=0).astype(np.int64)
    global_x = np.concatenate([split_x[sp] for sp in SPLITS], axis=0)

    # The decisive alignment assertion: file row order == concat(train,val,test).
    assert [r["window_id"] for r in rows] == global_names
    assert [int(r["label"]) for r in rows] == global_labels.tolist()
    assert [r["split"] for r in rows] == (["train"] * split_sizes["train"] + ["val"] * split_sizes["val"] + ["test"] * split_sizes["test"])

    clips = sorted({r["clip_id"] for r in rows})
    clip_of = [r["clip_id"] for r in rows]
    clip_index = {c: i for i, c in enumerate(clips)}
    clip_indices = {c: [] for c in clips}
    for i, c in enumerate(clip_of):
        clip_indices[c].append(i)
    clip_counts = np.zeros((len(clips), 8), dtype=np.int64)
    for c in clips:
        clip_counts[clip_index[c]] = np.bincount(global_labels[clip_indices[c]], minlength=8)

    # v2 split_manifest clip_to_split must agree with the row-level split labels.
    assert set(manifest["clip_to_split"].keys()) == set(clips)
    for c in clips:
        row_splits = {rows[i]["split"] for i in clip_indices[c]}
        assert len(row_splits) == 1
        assert manifest["clip_to_split"][c] == next(iter(row_splits))
    assert bool(manifest.get("clip_sets_disjoint_verified", False)) is True

    return {
        "data_dir": str(V2_DIR),
        "meta": meta,
        "manifest": manifest,
        "rows": rows,
        "x": global_x,
        "names": global_names,
        "labels": global_labels,
        "clips": clips,
        "clip_of": clip_of,
        "clip_index": clip_index,
        "clip_indices": clip_indices,
        "clip_counts": clip_counts,
        "splits": {sp: {"x": split_x[sp], "names": split_names[sp], "labels": split_labels[sp]} for sp in SPLITS},
        "split_sizes": split_sizes,
        "split_class_counts": split_class_counts,
        "offsets": offsets,
        "n": len(rows),
        "alignment": {
            "n_rows": len(rows),
            "n_clips": len(clips),
            "row_order": "train -> val -> test, index_in_split ascending",
            "rows_equal_concat_arrays": True,
            "index_in_split_sequential": True,
            "window_id_order_equal": True,
            "label_order_equal": True,
            "valid_ratio_vs_mask_max_abs_diff": max_valid_ratio_diff,
            "split_offsets": dict(offsets),
            "split_sizes": dict(split_sizes),
            "split_class_window_counts": {sp: list(split_class_counts[sp]) for sp in SPLITS},
        },
    }


# ---------------------------------------------------------------------------
# standardization helpers (mirror prepare_data.py:374-389 logic)
# ---------------------------------------------------------------------------
def invert_source_standardization(x: np.ndarray, old: dict):
    """Return raw x/y (float64, invalid positions 0) and valid mask."""
    mask = x[:, 3, :, :, 0] > 0.5
    raw_x = np.zeros(mask.shape, dtype=np.float64)
    raw_y = np.zeros(mask.shape, dtype=np.float64)
    raw_x[mask] = x[:, 0, :, :, 0][mask].astype(np.float64) * float(old["std_x"]) + float(old["mean_x"])
    raw_y[mask] = x[:, 1, :, :, 0][mask].astype(np.float64) * float(old["std_y"]) + float(old["mean_y"])
    return raw_x, raw_y, mask


def fit_standardization(raw_x: np.ndarray, raw_y: np.ndarray, mask: np.ndarray, idx) -> dict:
    idx = np.asarray(idx, dtype=np.int64)
    m = mask[idx]
    xv = raw_x[idx][m]
    yv = raw_y[idx][m]
    return {
        "mean_x": float(xv.mean()),
        "std_x": float(xv.std(ddof=0)),
        "mean_y": float(yv.mean()),
        "std_y": float(yv.std(ddof=0)),
        "ddof": 0,
        "n_valid_points": int(m.sum()),
    }


def apply_standardization(x_src: np.ndarray, raw_x: np.ndarray, raw_y: np.ndarray,
                          mask: np.ndarray, stats: dict) -> np.ndarray:
    out = np.zeros(x_src.shape, dtype=np.float32)
    out[:, 2] = x_src[:, 2]
    out[:, 3] = x_src[:, 3]
    ox = out[:, 0, :, :, 0]
    oy = out[:, 1, :, :, 0]
    ox[mask] = ((raw_x[mask] - stats["mean_x"]) / stats["std_x"]).astype(np.float32)
    oy[mask] = ((raw_y[mask] - stats["mean_y"]) / stats["std_y"]).astype(np.float32)
    return out


def observed_standardization(x_norm: np.ndarray) -> dict:
    m = x_norm[:, 3, :, :, 0] > 0.5
    xv = x_norm[:, 0, :, :, 0][m].astype(np.float64)
    yv = x_norm[:, 1, :, :, 0][m].astype(np.float64)
    return {
        "mean_x": float(xv.mean()),
        "std_x": float(xv.std(ddof=0)),
        "mean_y": float(yv.mean()),
        "std_y": float(yv.std(ddof=0)),
        "ddof": 0,
        "n_valid_points": int(m.sum()),
    }


def split_summary_from_source(src: dict, idx) -> dict:
    idx = list(idx)
    labels = src["labels"][idx]
    clip_ids = sorted({src["clip_of"][i] for i in idx})
    coverage = [int(sum(1 for c in clip_ids if src["clip_counts"][src["clip_index"][c], k] > 0)) for k in range(8)]
    return {
        "windows": int(len(idx)),
        "clips": int(len(clip_ids)),
        "clip_ids": clip_ids,
        "class_window_counts": np.bincount(labels, minlength=8).tolist(),
        "class_clip_coverage": coverage,
        "mean_valid_ratio": float(np.mean([src["rows"][i]["valid_ratio"] for i in idx])),
        "mean_conf": float(np.mean([src["rows"][i]["mean_conf"] for i in idx])),
    }


def class_clip_counts_for(clips_subset, clip_counts: np.ndarray, clip_index: dict) -> list:
    return [int(sum(1 for c in clips_subset if clip_counts[clip_index[c], k] > 0)) for k in range(8)]


# ---------------------------------------------------------------------------
# deterministic constrained fold search (per-clip class window counts ONLY)
# ---------------------------------------------------------------------------
def _search_assignment(W: np.ndarray, clips: list, seed: int = SEED):
    """Return (assignment list[clip index -> fold], search info dict).

    W[i, c] = number of windows of class c in clip i.
    Hard constraints: zt1->0, zt2->1, zt5->2; every fold must have >0 windows
    for every class (all candidate moves checked before acceptance).
    The only inputs are per-clip class window counts; no model output/old split.
    """
    n = W.shape[0]
    clip_index = {c: i for i, c in enumerate(clips)}
    fixed = {clip_index[z]: f for z, f in ZT_FIXED_FOLD.items()}
    WM = (W > 0).astype(np.float64)
    nonzt = [i for i in range(n) if i not in fixed]
    TOT = W.sum(axis=0)
    N = float(W.sum())
    K = float(n)

    def parts(M, C, Kf):
        tc = TOT / 3.0
        Lc = float(np.mean(np.sum((M - tc) ** 2 / tc, axis=0)))
        Lt = float(np.sum((M.sum(1) - N / 3.0) ** 2 / (N / 3.0)))
        Lk = float(np.sum((Kf - K / 3.0) ** 2 / (K / 3.0)))
        Lr = float(np.mean([np.sum((C[:, c] - C[:, c].sum() / 3.0) ** 2 / (C[:, c].sum() / 3.0)) for c in (3, 7)]))
        return Lc + 0.25 * Lt + 0.25 * Lk + 0.5 * Lr, Lc, Lt, Lk, Lr

    def state_of(a):
        M = np.zeros((3, 8))
        C = np.zeros((3, 8))
        Kf = np.bincount(a, minlength=3).astype(np.float64)
        for i, f in enumerate(a):
            M[f] += W[i]
            C[f] += WM[i]
        return M, C, Kf

    def init(rng):
        for _ in range(1000):
            a = [-1] * n
            for i, f in fixed.items():
                a[i] = f
            for c in (3, 7):
                cs = [i for i in range(n) if W[i, c] > 0]
                rng.shuffle(cs)
                for f in range(3):
                    a[cs[f]] = f
                for i in cs[3:]:
                    a[i] = rng.randrange(3)
            for i in range(n):
                if a[i] < 0:
                    a[i] = rng.randrange(3)
            M, C, Kf = state_of(a)
            if (M > 0).all():
                return a, M, C, Kf
        raise RuntimeError("could not find a feasible initial assignment")

    def polish(a, M, C, Kf):
        cur = parts(M, C, Kf)[0]
        while True:
            bv = cur
            bm = None
            for i in nonzt:
                o = a[i]
                for f in range(3):
                    if f == o:
                        continue
                    M2 = M.copy(); C2 = C.copy(); K2 = Kf.copy()
                    M2[o] -= W[i]; M2[f] += W[i]
                    C2[o] -= WM[i]; C2[f] += WM[i]
                    K2[o] -= 1; K2[f] += 1
                    if (M2 > 0).all():
                        j = parts(M2, C2, K2)[0]
                        if j < bv - 1e-12:
                            bv = j
                            bm = ("m", i, f, M2, C2, K2)
            for ii in range(len(nonzt)):
                i = nonzt[ii]
                for jj in range(ii + 1, len(nonzt)):
                    j = nonzt[jj]
                    fi = a[i]; fj = a[j]
                    if fi == fj:
                        continue
                    M2 = M.copy(); C2 = C.copy(); K2 = Kf.copy()
                    M2[fi] -= W[i]; M2[fj] += W[i]
                    C2[fi] -= WM[i]; C2[fj] += WM[i]
                    M2[fj] -= W[j]; M2[fi] += W[j]
                    C2[fj] -= WM[j]; C2[fi] += WM[j]
                    if (M2 > 0).all():
                        jv = parts(M2, C2, K2)[0]
                        if jv < bv - 1e-12:
                            bv = jv
                            bm = ("s", i, j, M2, C2, K2)
            if bm is None:
                break
            if bm[0] == "m":
                a[bm[1]] = bm[2]
            else:
                a[bm[1]], a[bm[2]] = a[bm[2]], a[bm[1]]
            M = bm[3]; C = bm[4]; Kf = bm[5]
            cur = bv
        return a, M, C, Kf

    best = None
    restart_polished = []
    best_restart = None
    for rr in range(SEARCH_RESTARTS):
        rng = random.Random(seed + 1009 * rr)
        a, M, C, Kf = init(rng)
        cur = parts(M, C, Kf)[0]
        b = cur
        ba = a[:]; bM = M.copy(); bC = C.copy(); bK = Kf.copy()
        for t in range(SEARCH_ITERATIONS):
            T = SEARCH_T0 * (SEARCH_TEND / SEARCH_T0) ** (t / SEARCH_ITERATIONS)
            if rng.random() < SEARCH_SINGLE_PROB:
                i = rng.choice(nonzt)
                o = a[i]
                f = rng.choice([x for x in range(3) if x != o])
                M2 = M.copy(); C2 = C.copy(); K2 = Kf.copy()
                M2[o] -= W[i]; M2[f] += W[i]
                C2[o] -= WM[i]; C2[f] += WM[i]
                K2[o] -= 1; K2[f] += 1
                if (M2 > 0).all():
                    nj = parts(M2, C2, K2)[0]
                    if nj < cur or rng.random() < math.exp(-(nj - cur) / T):
                        a[i] = f
                        M = M2; C = C2; Kf = K2
                        cur = nj
            else:
                i = rng.choice(nonzt)
                j = rng.choice(nonzt)
                fi = a[i]; fj = a[j]
                if fi == fj:
                    continue
                M2 = M.copy(); C2 = C.copy(); K2 = Kf.copy()
                M2[fi] -= W[i]; M2[fj] += W[i]
                C2[fi] -= WM[i]; C2[fj] += WM[i]
                M2[fj] -= W[j]; M2[fi] += W[j]
                C2[fj] -= WM[j]; C2[fi] += WM[j]
                if (M2 > 0).all():
                    nj = parts(M2, C2, K2)[0]
                    if nj < cur or rng.random() < math.exp(-(nj - cur) / T):
                        a[i], a[j] = fj, fi
                        M = M2; C = C2; Kf = K2
                        cur = nj
            if cur < b - 1e-12:
                b = cur
                ba = a[:]
                bM = M.copy(); bC = C.copy(); bK = Kf.copy()
        a2, M2, C2, K2 = polish(ba, bM, bC, bK)
        j2 = parts(M2, C2, K2)[0]
        restart_polished.append(float(j2))
        print("  restart %02d: sa_best=%.6f polished=%.6f" % (rr, b, j2), flush=True)
        if best is None or j2 < best[0] - 1e-12:
            best = (j2, a2, M2.copy(), C2.copy(), K2.copy(), rr)
            best_restart = rr

    j2, a2, M2, C2, K2, best_restart = best
    jj, Lc, Lt, Lk, Lr = parts(M2, C2, K2)
    assert abs(jj - j2) < 1e-12
    assert (M2 > 0).all()
    assert int(K2.sum()) == n
    assert abs(K2.sum() - K) < 1e-9
    assert int(M2.sum()) == int(N)
    assignment = [int(x) for x in a2]

    info = {
        "method": "deterministic seeded simulated annealing over hard-feasible clip-to-fold assignments, followed by best-improvement local-search polish",
        "deterministic": True,
        "seed": int(seed),
        "seed_meaning": "base seed; restart r uses Python random.Random(seed + 1009 * r)",
        "num_folds": NUM_FOLDS,
        "restarts": SEARCH_RESTARTS,
        "iterations_per_restart": SEARCH_ITERATIONS,
        "temperature": {"schedule": "geometric", "start": SEARCH_T0, "end": SEARCH_TEND},
        "move_probabilities": {"single_clip_move": SEARCH_SINGLE_PROB, "swap_two_clips": round(1.0 - SEARCH_SINGLE_PROB, 10)},
        "initialization": "zt clips fixed to folds 0/1/2; for classes 3 and 7, shuffle the class clips and seed one clip per fold; assign remaining non-zt clips uniformly at random; retry initialization until every fold has >0 windows of every class",
        "hard_constraints": [
            "zt1 -> fold 0, zt2 -> fold 1, zt5 -> fold 2",
            "every fold must have at least one validation window of every one of the 8 classes; any candidate move violating this is rejected",
            "a clip is never split: a move relocates or swaps whole clips",
        ],
        "post_search": "best-improvement local search over all single-clip moves and all pairwise clip swaps until no objective decrease",
        "objective": {
            "total": "class_window_imbalance + 0.25*total_window_imbalance + 0.25*clip_count_imbalance + 0.5*rare_clip_imbalance",
            "weights": {
                "class_window_imbalance": 1.0,
                "total_window_imbalance": 0.25,
                "clip_count_imbalance": 0.25,
                "rare_clip_imbalance": 0.5,
            },
            "terms": {
                "class_window_imbalance": "mean over classes c=0..7 of sum over folds f of (M[f,c] - N_c/3)^2 / (N_c/3); M[f,c] = number of validation windows of class c in fold f",
                "total_window_imbalance": "sum over folds f of (N_f - N/3)^2 / (N/3); N_f = number of validation windows in fold f",
                "clip_count_imbalance": "sum over folds f of (K_f - K/3)^2 / (K/3); K_f = number of clips assigned to fold f",
                "rare_clip_imbalance": "mean over c in {3=operation, 7=climb_over} of sum over folds f of (k[f,c] - k_c/3)^2 / (k_c/3); k[f,c] = number of class-c clips assigned to fold f",
            },
        },
        "uses": {
            "per_clip_class_window_counts": True,
            "model_metrics": False,
            "old_split": False,
            "window_features": False,
            "raw_data_values": False,
        },
        "best_restart": int(best_restart),
        "best_objective": float(j2),
        "best_objective_terms": {
            "total": float(jj),
            "class_window_imbalance": float(Lc),
            "total_window_imbalance": float(Lt),
            "clip_count_imbalance": float(Lk),
            "rare_clip_imbalance": float(Lr),
        },
        "restart_polished_objectives": restart_polished,
    }
    return assignment, info


# ---------------------------------------------------------------------------
# build outputs
# ---------------------------------------------------------------------------
def build_outputs() -> None:
    t0 = time.time()
    src = load_source()
    x = src["x"]
    labels = src["labels"]
    clips = src["clips"]
    clip_index = src["clip_index"]
    clip_counts = src["clip_counts"]
    rows = src["rows"]

    old = src["meta"]["coordinate_normalization"]["standardization_train_only"]
    raw_x, raw_y, valid = invert_source_standardization(x, old)

    print("searching fixed 3-fold assignment (seed=%d, restarts=%d, iterations=%d) ..." % (SEED, SEARCH_RESTARTS, SEARCH_ITERATIONS), flush=True)
    assignment, search_info = _search_assignment(clip_counts.astype(np.float64), clips)
    clip_to_fold = {c: int(assignment[i]) for i, c in enumerate(clips)}
    fold_of_window = np.asarray([clip_to_fold[c] for c in src["clip_of"]], dtype=np.int64)
    print("search done in %.1fs; best objective=%.9f" % (time.time() - t0, search_info["best_objective"]), flush=True)

    FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    cv_folds = []
    fold_info_by_id = {}
    index_convention = {
        "global_window_index": "0..1935; row i of concat(v2 train_data.npy, val_data.npy, test_data.npy) == row i of the v2 windows_metadata.jsonl (file is already in train -> val -> test order)",
        "source_split_offsets": {sp: int(src["offsets"][sp]) for sp in SPLITS},
        "source_split_sizes": {sp: int(src["split_sizes"][sp]) for sp in SPLITS},
        "fold_arrays_order": "per-fold train_data.npy / val_data.npy rows follow that fold's train_window_indices / val_window_indices order",
        "note": "all indices in cv_folds.json and fold_info.json are global v2 indices, never fold-relative row positions",
    }

    for f in range(NUM_FOLDS):
        val_idx = np.flatnonzero(fold_of_window == f).tolist()
        train_idx = np.flatnonzero(fold_of_window != f).tolist()
        val_clips = sorted([c for c in clips if clip_to_fold[c] == f])
        train_clips = sorted([c for c in clips if clip_to_fold[c] != f])
        assert sorted({src["clip_of"][i] for i in val_idx}) == val_clips
        assert sorted({src["clip_of"][i] for i in train_idx}) == train_clips
        assert set(val_clips).isdisjoint(train_clips) and len(val_clips) + len(train_clips) == len(clips)

        stats = fit_standardization(raw_x, raw_y, valid, train_idx)
        out = apply_standardization(x, raw_x, raw_y, valid, stats)
        x_tr = np.ascontiguousarray(out[train_idx], dtype=np.float32)
        x_va = np.ascontiguousarray(out[val_idx], dtype=np.float32)
        y_tr = labels[train_idx].astype(np.int64).copy()
        y_va = labels[val_idx].astype(np.int64).copy()
        names_tr = [src["names"][i] for i in train_idx]
        names_va = [src["names"][i] for i in val_idx]
        obs_va = observed_standardization(x_va)

        s_tr = split_summary_from_source(src, train_idx)
        s_va = split_summary_from_source(src, val_idx)
        vc = s_va["class_window_counts"]
        tc = s_tr["class_window_counts"]
        assert all(v > 0 for v in vc) and all(v > 0 for v in tc)
        assert [a + b for a, b in zip(tc, vc)] == np.bincount(labels, minlength=8).tolist()

        fold_dir = FOLDS_DIR / ("fold%d" % f)
        fold_dir.mkdir(parents=True, exist_ok=True)

        # --- arrays + labels
        np.save(fold_dir / "train_data.npy", x_tr, allow_pickle=False)
        np.save(fold_dir / "val_data.npy", x_va, allow_pickle=False)
        with open(fold_dir / "train_label.pkl", "wb") as fh:
            pickle.dump((names_tr, y_tr), fh, protocol=4)
        with open(fold_dir / "val_label.pkl", "wb") as fh:
            pickle.dump((names_va, y_va), fh, protocol=4)

        # --- dataset_meta.json (keep v2 schema_version for consumer compatibility)
        meta = copy.deepcopy(src["meta"])
        cn = meta["coordinate_normalization"]
        cn["standardization_train_only"] = {
            "mean_x": stats["mean_x"],
            "std_x": stats["std_x"],
            "mean_y": stats["mean_y"],
            "std_y": stats["std_y"],
        }
        cn["standardization_scope"] = {
            "fit_split": "train",
            "fold_id": int(f),
            "valid_rule": "valid_mask > 0.5",
            "ddof": 0,
            "n_valid_points": stats["n_valid_points"],
            "statistics": "fold-train-only refit on raw coordinates recovered by inverting the v2 train-only standardization",
            "filled_note": "invalid positions remain exactly 0 in x,y,confidence,valid_mask; validation x/y use these fold-train stats, not a val refit",
        }
        meta["cv_fold_schema"] = FOLD_META_SCHEMA
        meta["split_rule"] = {
            "method": "fixed 3-fold clip-grouped cross-validation",
            "seed": SEED,
            "num_folds": NUM_FOLDS,
            "fold_id": int(f),
            "cv_manifest": "../../cv_folds.json",
            "clip_grouping": "all windows of a clip share exactly one fold",
            "val_rule": "val = all windows of the clips assigned to this fold",
            "train_rule": "train = all windows of the other two folds (complement over all 1936 windows / all 97 clips)",
            "assignment_selection": "deterministic seeded constrained search using only per-clip per-class window counts; no model metrics; old v2 split not used",
            "note": "this split_rule and split_summary describe the CV fold and replace the original v2 train/val/test split in this fold directory",
        }
        meta["split_summary"] = {"train": s_tr, "val": s_va}
        meta["split_grouping_disjoint_verified"] = True
        meta["cv_fold"] = {
            "fold_id": int(f),
            "num_folds": NUM_FOLDS,
            "seed": SEED,
            "cv_manifest": "../../cv_folds.json",
            "fold_info": "fold_info.json",
            "n_train_windows": len(train_idx),
            "n_val_windows": len(val_idx),
            "train_clips": train_clips,
            "val_clips": val_clips,
            "train_standardization": stats,
            "val_standardization_observed": obs_va,
            "index_convention": index_convention,
            "source_v2_split_ignored_for_selection": True,
        }
        write_json(fold_dir / "dataset_meta.json", meta)

        # --- windows_metadata.jsonl: this fold's train rows then val rows
        wm = []
        for split_name, idxs in (("train", train_idx), ("val", val_idx)):
            for pos, gi in enumerate(idxs):
                r = copy.deepcopy(rows[gi])
                r["original_split"] = r.get("split")
                r["original_index_in_split"] = r.get("index_in_split")
                r["split"] = split_name
                r["index_in_split"] = int(pos)
                r["global_index"] = int(gi)
                r["cv_fold_id"] = int(f)
                wm.append(r)
        write_jsonl(fold_dir / "windows_metadata.jsonl", wm)

        # --- split_manifest.json (fold-specific view of the global assignment)
        fold_split_manifest = {
            "schema": FOLD_SPLIT_SCHEMA,
            "schema_version": FOLD_SPLIT_SCHEMA,
            "fold_id": int(f),
            "num_folds": NUM_FOLDS,
            "seed": SEED,
            "clip_to_split": {c: ("val" if clip_to_fold[c] == f else "train") for c in clips},
            "clip_to_fold": dict(clip_to_fold),
            "clip_ids": clips,
            "clip_window_class_counts": {c: [int(v) for v in clip_counts[clip_index[c]].tolist()] for c in clips},
            "val_clips": val_clips,
            "train_clips": train_clips,
            "train_windows": len(train_idx),
            "val_windows": len(val_idx),
            "class_window_counts": {"train": tc, "val": vc},
            "rule": "whole-clip grouping; val = clips assigned to this fold; train = all other clips (complement over all 97 clips / 1936 windows)",
            "selection": {
                "method": "global fixed clip-grouped 3-fold assignment, see ../../cv_folds.json search section",
                "seed": SEED,
                "uses_only": "per-clip per-class window counts",
                "model_metrics_used": False,
                "old_v2_split_used": False,
            },
            "clip_sets_disjoint_verified": True,
        }
        write_json(fold_dir / "split_manifest.json", fold_split_manifest)

        # --- fold_info.json (detailed fold record; hashes computed before fold_info)
        hashes = {name: sha256_file(fold_dir / name) for name in FOLD_ARRAY_FILES}
        fold_info = {
            "schema": FOLD_INFO_SCHEMA,
            "fold_id": int(f),
            "num_folds": NUM_FOLDS,
            "seed": SEED,
            "fold_dir": "folds/fold%d" % f,
            "source_data_dir": str(V2_DIR),
            "index_convention": index_convention,
            "train_window_indices": train_idx,
            "val_window_indices": val_idx,
            "train_clips": train_clips,
            "val_clips": val_clips,
            "n_train_windows": len(train_idx),
            "n_val_windows": len(val_idx),
            "n_train_clips": len(train_clips),
            "n_val_clips": len(val_clips),
            "train_class_window_counts": tc,
            "val_class_window_counts": vc,
            "train_class_clip_counts": s_tr["class_clip_coverage"],
            "val_class_clip_counts": s_va["class_clip_coverage"],
            "train_standardization": stats,
            "val_standardization_observed": obs_va,
            "standardization_formula": "raw = normalized * std_v2train + mean_v2train (valid points only); fold normalized = (raw - mean_fold_train) / std_fold_train; mean/std ddof=0 on fold train valid points (valid_mask>0.5); invalid x,y,confidence,valid_mask remain 0",
            "standardization_scope": "per-fold TRAIN-only refit; validation uses the same fold-train stats; no validation/test point contributes to mean or std",
            "leakage_guards": [
                "fold selection uses only per-clip class window counts (no model metrics, no old split)",
                "standardization statistics fit on this fold's train windows only, valid_mask>0.5",
                "validation windows are transformed with fold-train statistics",
                "invalid points stay exactly 0 in all four channels",
                "no test arrays are written into the fold directory",
            ],
            "constraints": {
                "whole_clip_single_fold": True,
                "all_classes_nonzero_in_val": True,
                "all_classes_nonzero_in_train": True,
                "zt_clips_fold": {z: int(clip_to_fold[z]) for z in ZT_CLIPS},
                "val_window_count": len(val_idx),
                "train_window_count": len(train_idx),
            },
            "files": sorted(FOLD_REQUIRED_FILES),
            "file_sha256": hashes,
            "notes": [
                "all window indices are global v2 indices (0..1935), not fold-relative positions",
                "use this directory as --data-dir for the fold; train_eval load_split contract is unchanged",
                "the original v2 split is not used by the fold selection; all 97 clips / 1936 windows participate",
            ],
        }
        write_json(fold_dir / "fold_info.json", fold_info)

        fold_entry = {
            "fold_id": int(f),
            "train_window_indices": train_idx,
            "val_window_indices": val_idx,
            "train_clips": train_clips,
            "val_clips": val_clips,
            "n_train_windows": len(train_idx),
            "n_val_windows": len(val_idx),
            "n_train_clips": len(train_clips),
            "n_val_clips": len(val_clips),
            "train_class_window_counts": tc,
            "val_class_window_counts": vc,
            "train_class_clip_counts": s_tr["class_clip_coverage"],
            "val_class_clip_counts": s_va["class_clip_coverage"],
            "train_standardization": stats,
            "val_standardization_observed": obs_va,
            "fold_dir": "folds/fold%d" % f,
            "file_sha256": {name: sha256_file(fold_dir / name) for name in FOLD_REQUIRED_FILES},
        }
        cv_folds.append(fold_entry)
        fold_info_by_id[f] = fold_info
        print("built fold%d: train_n=%d val_n=%d train_clips=%d val_clips=%d val_class_counts=%s" % (
            f, len(train_idx), len(val_idx), len(train_clips), len(val_clips), vc), flush=True)

    # --- global diagnostics / constraints summary
    fold_sizes = [len(f["val_window_indices"]) for f in cv_folds]
    fold_clip_counts = [len(f["val_clips"]) for f in cv_folds]
    op_clips = [sum(1 for c in f["val_clips"] if clip_counts[clip_index[c], 3] > 0) for f in cv_folds]
    co_clips = [sum(1 for c in f["val_clips"] if clip_counts[clip_index[c], 7] > 0) for f in cv_folds]
    op_windows = [f["val_class_window_counts"][3] for f in cv_folds]
    co_windows = [f["val_class_window_counts"][7] for f in cv_folds]

    source_files = ["dataset_meta.json", "split_manifest.json", "windows_metadata.jsonl"]
    for sp in SPLITS:
        source_files += [sp + "_data.npy", sp + "_label.pkl"]
    source_sha = {name: sha256_file(V2_DIR / name) for name in source_files}

    cv_manifest = {
        "schema": CV_SCHEMA,
        "schema_version": CV_SCHEMA,
        "created_at_utc": utc_now(),
        "seed": SEED,
        "num_folds": NUM_FOLDS,
        "dataset": {
            "name": "stgcn_dslmf_v2",
            "data_dir": str(V2_DIR),
            "schema_version": src["meta"]["schema_version"],
            "n_windows": src["n"],
            "n_clips": len(clips),
            "class_names": src["meta"]["class_names"],
            "num_classes": 8,
            "channels": src["meta"]["channels"],
            "T": 8, "num_keypoints": 14, "M": 1,
            "source_sha256": source_sha,
        },
        "index_convention": index_convention,
        "folds": cv_folds,
        "clip_to_fold": dict(clip_to_fold),
        "clip_window_class_counts": {c: [int(v) for v in clip_counts[clip_index[c]].tolist()] for c in clips},
        "search": search_info,
        "standardization": {
            "method": "invert v2 train-only standardized x/y to raw coordinates, then per-fold refit mean/std on fold-train valid points and re-standardize train and val with fold-train stats",
            "source_v2_train_only_stats": {k: float(old[k]) for k in ("mean_x", "std_x", "mean_y", "std_y")},
            "inverse_formula": "raw_x = x_std * std_x_v2 + mean_x_v2; raw_y = y_std * std_y_v2 + mean_y_v2; used only where valid_mask > 0.5",
            "fold_fit": "per-fold train windows only; over valid points (valid_mask > 0.5); computed in float64; ddof=0 (numpy.std default, matches prepare_data.py)",
            "fold_apply": "train and val: (raw - fold_train_mean) / fold_train_std for valid points; invalid positions remain exactly 0 in all four channels; confidence and valid_mask unchanged",
            "invalid_handling": "valid_mask, confidence copied from v2; invalid x/y/conf/mask remain 0",
            "ddof": 0,
            "leakage_guard": "no validation or test point enters any fold's mean/std; old v2 statistics are used only to invert the stored normalization",
            "validation_stats_are_not_recentered": True,
        },
        "constraints": {
            "whole_clip_single_fold": True,
            "all_1936_windows_in_exactly_one_val_fold": True,
            "val_folds_disjoint": True,
            "train_folds_are_complement": True,
            "all_classes_nonzero_per_fold_val": True,
            "all_classes_nonzero_per_fold_train": True,
            "zt_clips_in_distinct_folds": {z: int(clip_to_fold[z]) for z in ZT_CLIPS},
            "operation_clip_counts_per_fold": op_clips,
            "climb_over_clip_counts_per_fold": co_clips,
            "operation_window_counts_per_fold": op_windows,
            "climb_over_window_counts_per_fold": co_windows,
            "fold_val_window_counts": fold_sizes,
            "fold_clip_counts": fold_clip_counts,
            "balance_check": {
                "target_val_windows": sum(fold_sizes) / NUM_FOLDS,
                "max_abs_deviation": float(max(abs(s - sum(fold_sizes) / NUM_FOLDS) for s in fold_sizes)),
                "clip_count_max_minus_min": int(max(fold_clip_counts) - min(fold_clip_counts)),
            },
        },
        "outputs": {
            "fold_dirs": ["folds/fold%d" % f for f in range(NUM_FOLDS)],
            "fold_files": list(FOLD_REQUIRED_FILES),
            "verification_summary": "folds/verification_summary.json",
        },
        "verification": {
            "script": "build_cv_folds.py",
            "verify_command": "D:/anaconda3.5/envs/stgcn/python.exe build_cv_folds.py --verify-only",
            "summary_path": "folds/verification_summary.json",
        },
        "notes": [
            "This is a fixed, pre-computed clip-grouped 3-fold CV. For tuning, every fold uses its own train/val files and refit standardization; do not use the old v2 test split for selection anymore.",
            "Fold selection used only the 97x8 matrix of per-clip class window counts. No model output, loss, prediction or old split membership was used.",
            "Because tumble occurs in only 3 clips (zt1=36 windows, zt2=8, zt5=8) and operation is concentrated in numeric (295 windows), exact per-class balance is impossible; the hard zt split is respected and common-class counts are near 1/3 targets.",
            "Validation statistics are shown only as diagnostics after using fold-train statistics; they are NOT standardized to zero mean or unit std.",
            "The old v2 train/val/test split is not a constraint on this CV; all 97 clips are partitioned into the 3 folds.",
        ],
    }
    write_json(CV_MANIFEST_PATH, cv_manifest)
    print("wrote %s in %.1fs" % (CV_MANIFEST_PATH, time.time() - t0), flush=True)


# ---------------------------------------------------------------------------
# verification (reads outputs back from disk; every requirement is asserted)
# ---------------------------------------------------------------------------
def verify_cv() -> dict:
    t0 = time.time()
    checks = []
    fold_reports = []

    def check(name, cond, detail=None):
        ok = bool(cond)
        checks.append({"name": name, "passed": ok, "detail": detail})
        if not ok:
            raise AssertionError("CHECK FAILED: " + name + " | detail=" + repr(detail))
        return ok

    try:
        src = load_source()
        cv = read_json(CV_MANIFEST_PATH)
        labels = src["labels"]
        clips = src["clips"]
        clip_of = src["clip_of"]
        clip_index = src["clip_index"]
        clip_counts = src["clip_counts"]
        rows = src["rows"]
        N = src["n"]

        # ---------------- top-level manifest
        check("cv.schema", cv.get("schema") == CV_SCHEMA, cv.get("schema"))
        check("cv.num_folds", cv.get("num_folds") == NUM_FOLDS)
        check("cv.seed", cv.get("seed") == SEED, cv.get("seed"))
        folds = cv["folds"]
        check("cv.folds_len", len(folds) == NUM_FOLDS, len(folds))
        check("cv.fold_ids", [f["fold_id"] for f in folds] == [0, 1, 2])

        # ---------------- source alignment evidence (load_source asserted all of it)
        ae = src["alignment"]
        check("source.rows_1936", ae["n_rows"] == 1936 and N == 1936, ae["n_rows"])
        check("source.clips_97", ae["n_clips"] == 97 and len(clips) == 97, ae["n_clips"])
        check("source.rows_equal_concat_arrays", ae["rows_equal_concat_arrays"] is True)
        check("source.index_in_split_sequential", ae["index_in_split_sequential"] is True)
        check("source.window_id_order_equal", ae["window_id_order_equal"] is True)
        check("source.label_order_equal", ae["label_order_equal"] is True)
        check("source.valid_ratio_matches_mask", ae["valid_ratio_vs_mask_max_abs_diff"] < 1e-5, {"max_abs_diff": ae["valid_ratio_vs_mask_max_abs_diff"]})
        check("source.class_names", src["meta"]["class_names"] == CLASS_NAMES_EXPECTED)
        check("source.channels", src["meta"]["channels"] == CHANNELS_EXPECTED)
        check("source.dims", (int(src["meta"]["T"]), int(src["meta"]["num_keypoints"]), int(src["meta"]["M"])) == (8, 14, 1))
        for sp in SPLITS:
            check("source.split.%s.class_counts" % sp,
                  src["meta"]["split_summary"][sp]["class_window_counts"] == src["split_class_counts"][sp],
                  src["split_class_counts"][sp])
        global_counts = np.bincount(labels, minlength=8).tolist()
        check("source.total_class_window_counts", global_counts == [212, 374, 896, 34, 61, 296, 52, 11], global_counts)

        # ---------------- partition of all 1936 windows
        val_union = set()
        disjoint = True
        for fold in folds:
            f = fold["fold_id"]
            vi = fold["val_window_indices"]
            ti = fold["train_window_indices"]
            check("fold%d.val_sorted_unique" % f, vi == sorted(vi) and len(vi) == len(set(vi)), {"n_val": len(vi)})
            check("fold%d.train_sorted_unique" % f, ti == sorted(ti) and len(ti) == len(set(ti)), {"n_train": len(ti)})
            check("fold%d.indices_in_range" % f, min(vi) >= 0 and max(vi) < N and min(ti) >= 0 and max(ti) < N)
            svi = set(vi)
            if val_union & svi:
                disjoint = False
            val_union |= svi
            check("fold%d.train_is_complement" % f, ti == sorted(set(range(N)) - svi), {"n_train": len(ti)})
            check("fold%d.train_disjoint_val" % f, set(ti).isdisjoint(svi))
            check("fold%d.n_train_matches" % f, fold["n_train_windows"] == len(ti) and fold["n_val_windows"] == len(vi))
        check("cv.val_folds_pairwise_disjoint", disjoint)
        check("cv.val_folds_union_all_1936", val_union == set(range(N)), {"union": len(val_union)})

        # ---------------- clip grouping
        inferred = {}
        for fold in folds:
            f = fold["fold_id"]
            for i in fold["val_window_indices"]:
                inferred.setdefault(clip_of[i], set()).add(f)
        check("cv.clips.all_97_accounted", len(inferred) == 97 and set(inferred) == set(clips))
        check("cv.clips.no_clip_crosses_fold", all(len(s) == 1 for s in inferred.values()))
        clip_to_fold = {c: int(next(iter(s))) for c, s in inferred.items()}
        check("cv.clip_to_fold_consistent", cv["clip_to_fold"] == clip_to_fold)
        all_val_clips = []
        for fold in folds:
            f = fold["fold_id"]
            vc = sorted({clip_of[i] for i in fold["val_window_indices"]})
            tc = sorted(set(clips) - set(fold["val_clips"]))
            check("fold%d.val_clips_match_indices" % f, vc == fold["val_clips"])
            check("fold%d.train_clips_complement" % f, tc == fold["train_clips"])
            check("fold%d.clips_disjoint" % f, set(fold["val_clips"]).isdisjoint(set(fold["train_clips"])))
            check("fold%d.n_clips_match" % f,
                  fold.get("n_train_clips", len(tc)) == len(tc) and fold.get("n_val_clips", len(vc)) == len(vc))
            all_val_clips.extend(fold["val_clips"])
        check("cv.val_clips_partition", sorted(all_val_clips) == sorted(clips), {"n": len(all_val_clips)})

        zt_folds = {z: clip_to_fold[z] for z in ZT_CLIPS}
        check("cv.constraint.zt_distinct_folds", sorted(zt_folds.values()) == [0, 1, 2], zt_folds)
        check("cv.constraint.zt_fixed_mapping", zt_folds == ZT_FIXED_FOLD, zt_folds)

        # ---------------- class window counts and rare class spread
        for fold in folds:
            f = fold["fold_id"]
            vc = np.bincount(labels[fold["val_window_indices"]], minlength=8).tolist()
            tc = np.bincount(labels[fold["train_window_indices"]], minlength=8).tolist()
            check("fold%d.val_class_window_counts" % f, fold["val_class_window_counts"] == vc, vc)
            check("fold%d.train_class_window_counts" % f, fold["train_class_window_counts"] == tc, tc)
            check("fold%d.all_classes_nonzero_val" % f, all(v > 0 for v in vc), vc)
            check("fold%d.all_classes_nonzero_train" % f, all(v > 0 for v in tc), tc)
            check("fold%d.counts_sum_to_global" % f, [a + b for a, b in zip(vc, tc)] == global_counts)
            vclip = [int(sum(1 for c in fold["val_clips"] if clip_counts[clip_index[c], k] > 0)) for k in range(8)]
            tclip = [int(sum(1 for c in fold["train_clips"] if clip_counts[clip_index[c], k] > 0)) for k in range(8)]
            check("fold%d.val_class_clip_counts" % f, fold["val_class_clip_counts"] == vclip, vclip)
            check("fold%d.train_class_clip_counts" % f, fold["train_class_clip_counts"] == tclip, tclip)

        op_clip_counts = [int(sum(1 for c in fold["val_clips"] if clip_counts[clip_index[c], 3] > 0)) for fold in folds]
        co_clip_counts = [int(sum(1 for c in fold["val_clips"] if clip_counts[clip_index[c], 7] > 0)) for fold in folds]
        check("cv.constraint.operation_clips_every_fold", min(op_clip_counts) > 0, op_clip_counts)
        check("cv.constraint.climb_over_clips_every_fold", min(co_clip_counts) > 0, co_clip_counts)
        check("cv.constraint.operation_clips_spread", sorted(op_clip_counts) == [1, 2, 2] and max(op_clip_counts) - min(op_clip_counts) <= 1, op_clip_counts)
        check("cv.constraint.climb_over_clips_spread", sorted(co_clip_counts) == [1, 2, 2] and max(co_clip_counts) - min(co_clip_counts) <= 1, co_clip_counts)
        op_windows = [fold["val_class_window_counts"][3] for fold in folds]
        co_windows = [fold["val_class_window_counts"][7] for fold in folds]
        check("cv.constraint.operation_windows_every_fold", min(op_windows) > 0, op_windows)
        check("cv.constraint.climb_over_windows_every_fold", min(co_windows) > 0, co_windows)

        fold_sizes = [len(f["val_window_indices"]) for f in folds]
        fold_clip_counts = [len(f["val_clips"]) for f in folds]
        check("cv.balance.fold_val_sizes", max(abs(s - N / 3.0) for s in fold_sizes) <= (N / 3.0) * 0.02,
              {"sizes": fold_sizes, "target": N / 3.0, "max_abs_dev": float(max(abs(s - N / 3.0) for s in fold_sizes))})
        check("cv.balance.fold_clip_counts", max(fold_clip_counts) - min(fold_clip_counts) <= 1, fold_clip_counts)

        # ---------------- search provenance
        se = cv["search"]
        uses = se["uses"]
        check("cv.search.seed", se["seed"] == SEED and se["deterministic"] is True)
        check("cv.search.no_model_metrics", uses["model_metrics"] is False)
        check("cv.search.no_old_split", uses["old_split"] is False)
        check("cv.search.only_clip_class_window_counts", uses["per_clip_class_window_counts"] is True and uses["window_features"] is False and uses["raw_data_values"] is False)
        check("cv.search.config_matches", se["restarts"] == SEARCH_RESTARTS and se["iterations_per_restart"] == SEARCH_ITERATIONS and se["temperature"]["start"] == SEARCH_T0 and se["temperature"]["end"] == SEARCH_TEND)
        check("cv.search.best_objective_consistent", abs(se["best_objective"] - se["best_objective_terms"]["total"]) < 1e-12, se["best_objective_terms"])

        # ---------------- inversion of old standardization + old train stats
        old = src["meta"]["coordinate_normalization"]["standardization_train_only"]
        raw_x, raw_y, valid = invert_source_standardization(src["x"], old)
        old_tr = list(range(src["offsets"]["train"], src["offsets"]["train"] + src["split_sizes"]["train"]))
        m_old = valid[old_tr]
        inv_stats = {
            "mean_x": float(raw_x[old_tr][m_old].mean()), "std_x": float(raw_x[old_tr][m_old].std(ddof=0)),
            "mean_y": float(raw_y[old_tr][m_old].mean()), "std_y": float(raw_y[old_tr][m_old].std(ddof=0)),
        }
        inv_diffs = {k: float(inv_stats[k] - old[k]) for k in inv_stats}
        check("standardization.inverse_old_train_stats",
              all(abs(v) < TOL_INVERSE_OLD for v in inv_diffs.values()), inv_diffs)
        # Applying the v2 (prepare_data.py) formula to the recovered raw values must
        # reproduce the stored v2 normalized arrays exactly (float32).
        old_xn = np.zeros(valid.shape, dtype=np.float32)
        old_yn = np.zeros(valid.shape, dtype=np.float32)
        old_xn[valid] = ((raw_x[valid] - float(old["mean_x"])) / float(old["std_x"])).astype(np.float32)
        old_yn[valid] = ((raw_y[valid] - float(old["mean_y"])) / float(old["std_y"])).astype(np.float32)
        old_rt_err = {
            "x": float(np.max(np.abs(old_xn.astype(np.float64) - src["x"][:, 0, :, :, 0].astype(np.float64)))),
            "y": float(np.max(np.abs(old_yn.astype(np.float64) - src["x"][:, 1, :, :, 0].astype(np.float64)))),
        }
        check("standardization.old_forward_formula_recovers_v2_exactly",
              old_rt_err["x"] == 0.0 and old_rt_err["y"] == 0.0, old_rt_err)

        all_idx = list(range(N))
        all_stats = fit_standardization(raw_x, raw_y, valid, all_idx)
        old_stats = {k: float(old[k]) for k in ("mean_x", "std_x", "mean_y", "std_y")}

        # ---------------- per-fold disk-level checks
        for fold in folds:
            f = fold["fold_id"]
            vi = fold["val_window_indices"]
            ti = fold["train_window_indices"]
            fold_dir = FOLDS_DIR / ("fold%d" % f)
            rep = {"fold_id": f}

            check("fold%d.dir_exists" % f, fold_dir.is_dir(), str(fold_dir))
            present = {name: (fold_dir / name).is_file() for name in FOLD_REQUIRED_FILES}
            check("fold%d.required_files" % f, all(present.values()), present)
            check("fold%d.no_test_files" % f,
                  not (fold_dir / "test_data.npy").exists() and not (fold_dir / "test_label.pkl").exists())
            check("fold%d.folder_has_no_test_artifact" % f, all(not p.name.lower().startswith("test") for p in fold_dir.iterdir()))

            x_tr = np.load(fold_dir / "train_data.npy", allow_pickle=False)
            x_va = np.load(fold_dir / "val_data.npy", allow_pickle=False)
            with open(fold_dir / "train_label.pkl", "rb") as fh:
                names_tr, labels_tr_raw = pickle.load(fh)
            with open(fold_dir / "val_label.pkl", "rb") as fh:
                names_va, labels_va_raw = pickle.load(fh)
            names_tr = list(names_tr); names_va = list(names_va)
            labels_tr = np.asarray(labels_tr_raw, dtype=np.int64).reshape(-1)
            labels_va = np.asarray(labels_va_raw, dtype=np.int64).reshape(-1)

            check("fold%d.train_shape" % f, x_tr.shape == (len(ti), 4, 8, 14, 1), list(x_tr.shape))
            check("fold%d.val_shape" % f, x_va.shape == (len(vi), 4, 8, 14, 1), list(x_va.shape))
            check("fold%d.dtype_float32" % f, x_tr.dtype == np.float32 and x_va.dtype == np.float32)
            check("fold%d.labels_dtype" % f, np.asarray(labels_tr_raw).dtype == np.int64 and np.asarray(labels_va_raw).dtype == np.int64)
            check("fold%d.finite" % f, bool(np.isfinite(x_tr).all()) and bool(np.isfinite(x_va).all()))
            check("fold%d.names_match_global" % f,
                  names_tr == [src["names"][i] for i in ti] and names_va == [src["names"][i] for i in vi])
            check("fold%d.labels_match_global" % f,
                  labels_tr.tolist() == labels[ti].tolist() and labels_va.tolist() == labels[vi].tolist())
            check("fold%d.names_count_matches_arrays" % f,
                  len(names_tr) == x_tr.shape[0] and len(names_va) == x_va.shape[0] and len(labels_tr) == x_tr.shape[0] and len(labels_va) == x_va.shape[0])
            check("fold%d.label_range" % f, labels_tr.min() >= 0 and labels_tr.max() < 8 and labels_va.min() >= 0 and labels_va.max() < 8)

            # confidence / valid mask unchanged from source
            check("fold%d.confidence_mask_unchanged" % f,
                  np.array_equal(x_tr[:, 2:4], src["x"][ti][:, 2:4]) and np.array_equal(x_va[:, 2:4], src["x"][vi][:, 2:4]))
            mask_tr = x_tr[:, 3, :, :, 0] > 0.5
            mask_va = x_va[:, 3, :, :, 0] > 0.5
            check("fold%d.valid_mask_equals_source" % f,
                  np.array_equal(mask_tr, valid[ti]) and np.array_equal(mask_va, valid[vi]))
            arr_tr = x_tr.transpose(0, 2, 3, 4, 1)  # (N,8,14,1,4)
            arr_va = x_va.transpose(0, 2, 3, 4, 1)
            check("fold%d.invalid_all_four_channels_zero" % f,
                  bool(np.all(arr_tr[~mask_tr] == 0)) and bool(np.all(arr_va[~mask_va] == 0)))

            stats = fold["train_standardization"]
            # (a) manifest fit equals a fresh recomputation from inverted source raw
            sm = valid[ti]
            fit_re = {
                "mean_x": float(raw_x[ti][sm].mean()), "std_x": float(raw_x[ti][sm].std(ddof=0)),
                "mean_y": float(raw_y[ti][sm].mean()), "std_y": float(raw_y[ti][sm].std(ddof=0)),
            }
            fit_diffs = {k: float(fit_re[k] - stats[k]) for k in fit_re}
            check("fold%d.standardization.manifest_matches_train_recompute" % f,
                  all(abs(v) < 1e-12 for v in fit_diffs.values()) and stats.get("ddof") == 0 and stats.get("n_valid_points") == int(sm.sum()),
                  {"diffs": fit_diffs, "n_valid_points": stats.get("n_valid_points")})
            check("fold%d.standardization.not_old_global_stats" % f,
                  max(abs(stats[k] - old_stats[k]) for k in old_stats) > 1e-8,
                  {"max_abs_diff_vs_old": float(max(abs(stats[k] - old_stats[k]) for k in old_stats))})
            check("fold%d.standardization.not_all_data_stats" % f,
                  max(abs(stats[k] - all_stats[k]) for k in old_stats) > 1e-8,
                  {"max_abs_diff_vs_all": float(max(abs(stats[k] - all_stats[k]) for k in old_stats))})

            # (b) saved normalized arrays have ~0 mean and ~1 std on TRAIN valid points (ddof=0)
            obs_tr = observed_standardization(x_tr)
            check("fold%d.standardization.train_observed_mean_0" % f,
                  abs(obs_tr["mean_x"]) < TOL_TRAIN_MEAN and abs(obs_tr["mean_y"]) < TOL_TRAIN_MEAN,
                  {"mean_x": obs_tr["mean_x"], "mean_y": obs_tr["mean_y"]})
            check("fold%d.standardization.train_observed_std_1" % f,
                  abs(obs_tr["std_x"] - 1.0) < TOL_TRAIN_STD and abs(obs_tr["std_y"] - 1.0) < TOL_TRAIN_STD,
                  {"std_x": obs_tr["std_x"], "std_y": obs_tr["std_y"]})

            # (c) validation observed stats match manifest diagnostics (not forced to 0/1)
            obs_va = observed_standardization(x_va)
            vd = {k: abs(obs_va[k] - fold["val_standardization_observed"][k]) for k in ("mean_x", "std_x", "mean_y", "std_y")}
            check("fold%d.standardization.val_observed_matches_manifest" % f,
                  all(v < 1e-12 for v in vd.values()) and obs_va["n_valid_points"] == fold["val_standardization_observed"]["n_valid_points"], vd)

            # (d) raw -> re-standardize == saved arrays; normalized -> raw == source raw
            mtr = mask_tr
            ex = ((raw_x[ti][mtr] - stats["mean_x"]) / stats["std_x"]).astype(np.float32)
            ey = ((raw_y[ti][mtr] - stats["mean_y"]) / stats["std_y"]).astype(np.float32)
            err_re_x = float(np.max(np.abs(x_tr[:, 0, :, :, 0][mtr].astype(np.float64) - ex.astype(np.float64))))
            err_re_y = float(np.max(np.abs(x_tr[:, 1, :, :, 0][mtr].astype(np.float64) - ey.astype(np.float64))))
            mva = mask_va
            exv = ((raw_x[vi][mva] - stats["mean_x"]) / stats["std_x"]).astype(np.float32)
            eyv = ((raw_y[vi][mva] - stats["mean_y"]) / stats["std_y"]).astype(np.float32)
            err_re_vx = float(np.max(np.abs(x_va[:, 0, :, :, 0][mva].astype(np.float64) - exv.astype(np.float64))))
            err_re_vy = float(np.max(np.abs(x_va[:, 1, :, :, 0][mva].astype(np.float64) - eyv.astype(np.float64))))
            check("fold%d.standardization.recompute_train_matches" % f,
                  max(err_re_x, err_re_y) <= TOL_RECOMPUTE, {"max_abs_err": max(err_re_x, err_re_y)})
            check("fold%d.standardization.recompute_val_matches" % f,
                  max(err_re_vx, err_re_vy) <= TOL_RECOMPUTE, {"max_abs_err": max(err_re_vx, err_re_vy)})

            rec_tr_x = x_tr[:, 0, :, :, 0][mtr].astype(np.float64) * stats["std_x"] + stats["mean_x"]
            rec_tr_y = x_tr[:, 1, :, :, 0][mtr].astype(np.float64) * stats["std_y"] + stats["mean_y"]
            rec_va_x = x_va[:, 0, :, :, 0][mva].astype(np.float64) * stats["std_x"] + stats["mean_x"]
            rec_va_y = x_va[:, 1, :, :, 0][mva].astype(np.float64) * stats["std_y"] + stats["mean_y"]
            rt_err = {
                "train_x": float(np.max(np.abs(rec_tr_x - raw_x[ti][mtr]))),
                "train_y": float(np.max(np.abs(rec_tr_y - raw_y[ti][mtr]))),
                "val_x": float(np.max(np.abs(rec_va_x - raw_x[vi][mva]))),
                "val_y": float(np.max(np.abs(rec_va_y - raw_y[vi][mva]))),
            }
            check("fold%d.standardization.inverse_roundtrip" % f, max(rt_err.values()) <= TOL_ROUNDTRIP, rt_err)

            # (e) dataset_meta
            meta = read_json(fold_dir / "dataset_meta.json")
            check("fold%d.meta.class_names" % f, meta["class_names"] == src["meta"]["class_names"])
            check("fold%d.meta.basic_fields" % f,
                  int(meta["num_classes"]) == 8 and int(meta["T"]) == 8 and int(meta["num_keypoints"]) == 14 and int(meta["M"]) == 1 and int(meta["n_windows"]) == 1936)
            check("fold%d.meta.cv_fold_schema" % f, meta.get("cv_fold_schema") == FOLD_META_SCHEMA)
            check("fold%d.meta.cv_fold_id" % f, meta["cv_fold"]["fold_id"] == f and meta["cv_fold"]["num_folds"] == NUM_FOLDS and meta["cv_fold"]["seed"] == SEED)
            cstd = meta["coordinate_normalization"]["standardization_train_only"]
            check("fold%d.meta.standardization_4keys" % f, set(cstd.keys()) == {"mean_x", "std_x", "mean_y", "std_y"})
            check("fold%d.meta.standardization_equals_fold_stats" % f,
                  all(abs(cstd[k] - stats[k]) < 1e-12 for k in ("mean_x", "std_x", "mean_y", "std_y")))
            check("fold%d.meta.standardization_scope" % f,
                  meta["coordinate_normalization"]["standardization_scope"]["fold_id"] == f and meta["coordinate_normalization"]["standardization_scope"]["ddof"] == 0 and meta["coordinate_normalization"]["standardization_scope"]["n_valid_points"] == stats["n_valid_points"])
            check("fold%d.meta.split_summary_keys" % f, set(meta["split_summary"].keys()) == {"train", "val"})
            check("fold%d.meta.split_summary_train" % f, meta["split_summary"]["train"] == split_summary_from_source(src, ti))
            check("fold%d.meta.split_summary_val" % f, meta["split_summary"]["val"] == split_summary_from_source(src, vi))
            check("fold%d.meta.split_rule_fold" % f, meta["split_rule"]["fold_id"] == f and meta["split_rule"]["seed"] == SEED and meta["split_rule"]["num_folds"] == NUM_FOLDS)
            check("fold%d.meta.split_grouping_verified" % f, meta["split_grouping_disjoint_verified"] is True)
            check("fold%d.meta.cv_fold_counts" % f,
                  meta["cv_fold"]["n_train_windows"] == len(ti) and meta["cv_fold"]["n_val_windows"] == len(vi)
                  and meta["cv_fold"]["train_clips"] == fold["train_clips"] and meta["cv_fold"]["val_clips"] == fold["val_clips"])
            check("fold%d.meta.cv_fold_stats" % f,
                  meta["cv_fold"]["train_standardization"] == stats and meta["cv_fold"]["val_standardization_observed"] == fold["val_standardization_observed"])

            # (f) windows_metadata.jsonl
            wm = load_jsonl(fold_dir / "windows_metadata.jsonl")
            gi_all = ti + vi
            check("fold%d.windows_metadata.n_rows" % f, len(wm) == len(ti) + len(vi), len(wm))
            check("fold%d.windows_metadata.global_index_order" % f, [int(r["global_index"]) for r in wm] == gi_all)
            check("fold%d.windows_metadata.split_order" % f, [r["split"] for r in wm] == ["train"] * len(ti) + ["val"] * len(vi))
            check("fold%d.windows_metadata.index_in_split" % f,
                  [int(r["index_in_split"]) for r in wm] == list(range(len(ti))) + list(range(len(vi))))
            check("fold%d.windows_metadata.window_ids" % f, [r["window_id"] for r in wm] == [src["names"][i] for i in gi_all])
            check("fold%d.windows_metadata.labels" % f, [int(r["label"]) for r in wm] == labels[gi_all].tolist())
            check("fold%d.windows_metadata.original_refs" % f,
                  all(int(r["original_index_in_split"]) == int(rows[gi]["index_in_split"]) and r["original_split"] == rows[gi]["split"] for r, gi in zip(wm, gi_all)))
            check("fold%d.windows_metadata.cv_fold_id" % f, all(int(r["cv_fold_id"]) == f for r in wm))

            # (g) split_manifest.json
            sm = read_json(fold_dir / "split_manifest.json")
            check("fold%d.split_manifest.schema" % f, sm.get("schema") == FOLD_SPLIT_SCHEMA and sm["fold_id"] == f and sm["seed"] == SEED)
            check("fold%d.split_manifest.clip_to_split" % f,
                  sm["clip_to_split"] == {c: ("val" if clip_to_fold[c] == f else "train") for c in clips})
            check("fold%d.split_manifest.clip_to_fold" % f, sm["clip_to_fold"] == clip_to_fold)
            check("fold%d.split_manifest.clips" % f, sm["val_clips"] == fold["val_clips"] and sm["train_clips"] == fold["train_clips"])
            check("fold%d.split_manifest.window_counts" % f, sm["train_windows"] == len(ti) and sm["val_windows"] == len(vi))
            check("fold%d.split_manifest.class_counts" % f,
                  sm["class_window_counts"] == {"train": fold["train_class_window_counts"], "val": fold["val_class_window_counts"]})
            check("fold%d.split_manifest.clip_counts_table" % f,
                  sm["clip_window_class_counts"] == cv["clip_window_class_counts"])
            check("fold%d.split_manifest.disjoint_verified" % f, sm["clip_sets_disjoint_verified"] is True)

            # (h) fold_info.json
            fi = read_json(fold_dir / "fold_info.json")
            check("fold%d.fold_info.schema" % f, fi.get("schema") == FOLD_INFO_SCHEMA and fi["fold_id"] == f and fi["seed"] == SEED)
            check("fold%d.fold_info.indices" % f, fi["train_window_indices"] == ti and fi["val_window_indices"] == vi)
            check("fold%d.fold_info.clips" % f, fi["train_clips"] == fold["train_clips"] and fi["val_clips"] == fold["val_clips"])
            check("fold%d.fold_info.counts" % f,
                  fi["train_class_window_counts"] == fold["train_class_window_counts"] and fi["val_class_window_counts"] == fold["val_class_window_counts"]
                  and fi["train_class_clip_counts"] == fold["train_class_clip_counts"] and fi["val_class_clip_counts"] == fold["val_class_clip_counts"])
            check("fold%d.fold_info.stats" % f,
                  fi["train_standardization"] == stats and fi["val_standardization_observed"] == fold["val_standardization_observed"])
            check("fold%d.fold_info.files" % f, sorted(fi["files"]) == sorted(FOLD_REQUIRED_FILES))

            cur_hashes = {name: sha256_file(fold_dir / name) for name in FOLD_REQUIRED_FILES}
            check("fold%d.file_sha256.matches_fold_info" % f,
                  all(fi["file_sha256"][name] == cur_hashes[name] for name in FOLD_ARRAY_FILES))
            check("fold%d.file_sha256.matches_cv_manifest" % f,
                  all(fold["file_sha256"][name] == cur_hashes[name] for name in FOLD_REQUIRED_FILES))

            rep.update({
                "n_train_windows": len(ti), "n_val_windows": len(vi),
                "n_train_clips": len(fold["train_clips"]), "n_val_clips": len(fold["val_clips"]),
                "train_class_window_counts": fold["train_class_window_counts"],
                "val_class_window_counts": fold["val_class_window_counts"],
                "train_class_clip_counts": fold["train_class_clip_counts"],
                "val_class_clip_counts": fold["val_class_clip_counts"],
                "train_standardization": stats,
                "train_observed_mean_std": {"mean_x": obs_tr["mean_x"], "std_x": obs_tr["std_x"], "mean_y": obs_tr["mean_y"], "std_y": obs_tr["std_y"]},
                "val_standardization_observed": obs_va,
                "inverse_roundtrip_max_abs_err": rt_err,
                "recompute_max_abs_err": {"train_x": err_re_x, "train_y": err_re_y, "val_x": err_re_vx, "val_y": err_re_vy},
                "n_valid_points_train": stats["n_valid_points"],
                "file_sha256": cur_hashes,
            })
            fold_reports.append(rep)

        # ---------------- direct load_split compatibility through the existing train_eval.py
        sys.path.insert(0, str(HERE.parent))
        import train_eval  # noqa: E402
        for fold in folds:
            f = fold["fold_id"]
            fold_dir = FOLDS_DIR / ("fold%d" % f)
            xt, yt, nt = train_eval.load_split(fold_dir, "train")
            xv, yv, nv = train_eval.load_split(fold_dir, "val")
            check("fold%d.train_eval.load_split.train_contract" % f,
                  xt.shape == (len(fold["train_window_indices"]), 4, 8, 14, 1) and xt.dtype == np.float32
                  and yt.dtype == np.int64 and yt.shape == (len(fold["train_window_indices"]),)
                  and len(nt) == len(fold["train_window_indices"])
                  and np.array_equal(yt, np.asarray(labels[fold["train_window_indices"]], dtype=np.int64))
                  and nt == [src["names"][i] for i in fold["train_window_indices"]])
            check("fold%d.train_eval.load_split.val_contract" % f,
                  xv.shape == (len(fold["val_window_indices"]), 4, 8, 14, 1) and xv.dtype == np.float32
                  and yv.dtype == np.int64 and yv.shape == (len(fold["val_window_indices"]),)
                  and len(nv) == len(fold["val_window_indices"])
                  and np.array_equal(yv, np.asarray(labels[fold["val_window_indices"]], dtype=np.int64))
                  and nv == [src["names"][i] for i in fold["val_window_indices"]])

        # ---------------- no test arrays anywhere under folds/
        all_fold_files = [p.name for p in FOLDS_DIR.rglob("*") if p.is_file()]
        check("cv.no_test_data_npy_or_label_pkl_under_folds",
              all(name not in ("test_data.npy", "test_label.pkl") for name in all_fold_files),
              {"n_files": len(all_fold_files)})

        # ---------------- global diagnostics
        old_split_by_fold = []
        for fold in folds:
            c = {sp: int(sum(1 for i in fold["val_window_indices"] if rows[i]["split"] == sp)) for sp in SPLITS}
            old_split_by_fold.append(c)

        global_summary = {
            "n_windows": N,
            "n_clips": len(clips),
            "class_window_counts_total": global_counts,
            "fold_val_sizes": fold_sizes,
            "fold_clip_counts": fold_clip_counts,
            "val_fold_size_target": N / NUM_FOLDS,
            "max_abs_val_size_deviation": float(max(abs(s - N / NUM_FOLDS) for s in fold_sizes)),
            "zt_fold_map": zt_folds,
            "operation_clip_counts_per_fold": op_clip_counts,
            "climb_over_clip_counts_per_fold": co_clip_counts,
            "operation_window_counts_per_fold": op_windows,
            "climb_over_window_counts_per_fold": co_windows,
            "old_v2_split_window_counts_by_cv_fold": old_split_by_fold,
            "tsne_note": "old v2 split composition is diagnostic only; it was not used by the search",
            "source_alignment": ae,
            "source_sha256": {name: sha256_file(V2_DIR / name) for name in (["dataset_meta.json", "split_manifest.json", "windows_metadata.jsonl"] + [s + "_data.npy" for s in SPLITS] + [s + "_label.pkl" for s in SPLITS])},
            "cv_manifest_sha256": sha256_file(CV_MANIFEST_PATH),
            "source_v2_train_only_stats": old_stats,
            "inverse_old_train_stats_recomputed": inv_stats,
            "all_data_stats_for_contrast": {k: float(all_stats[k]) for k in ("mean_x", "std_x", "mean_y", "std_y")},
        }

        summary = {
            "schema": VERIFY_SCHEMA,
            "generated_at_utc": utc_now(),
            "all_checks_passed": True,
            "num_checks": len(checks),
            "cv_manifest": str(CV_MANIFEST_PATH),
            "verification_duration_seconds": round(time.time() - t0, 2),
            "checks": checks,
            "folds": fold_reports,
            "global": global_summary,
            "limitations": [
                "Clip identity is filename-based, inherited from v2; no independent video identity was available.",
                "Class imbalance is structurally constrained by whole-clip grouping: tumble has only 3 clips (zt1=36, zt2=8, zt5=8 windows) and operation has 5 clips including numeric with 295 windows (28 of the 34 operation windows). The hard zt spread forces tumble [36,8,8]; the best achievable operation window split is [28,3,3] and climb_over is [6,2,3].",
                "Fold totals are 650/639/647 windows (clip counts 33/32/32) rather than exactly 645.33 each; this is due to indivisible clip sizes and is within 1% of the target.",
                "The fold assignment is a deterministic heuristic optimum (24 seeded restarts + local polish) of a label-count-only objective, not a proven global optimum.",
                "The old v2 test split has already been looked at; this CV provides an internal clip-grouped estimate for tuning, but there is no longer a pristine held-out test set. Report CV-only selection and note the limitation.",
                "Per-fold validation mean/std are intentionally not 0/1 because validation is standardized with train-fold statistics; train-fold valid-point mean is ~0 and std (ddof=0) is ~1 to floating precision.",
                "Inversion of v2 standardization and re-standardization use float32 stored data; inverse round-trip error is < 1e-5 (measured and recorded per fold).",
            ],
            "commands": {
                "build_and_verify": "D:/anaconda3.5/envs/stgcn/python.exe build_cv_folds.py",
                "verify_only": "D:/anaconda3.5/envs/stgcn/python.exe build_cv_folds.py --verify-only",
            },
        }
        write_json(VERIFICATION_SUMMARY_PATH, summary)
        print("VERIFICATION PASSED: %d checked assertions; summary -> %s" % (len(checks), VERIFICATION_SUMMARY_PATH))
        return summary
    except Exception as exc:
        failure = {
            "schema": VERIFY_SCHEMA,
            "generated_at_utc": utc_now(),
            "all_checks_passed": False,
            "num_checks": len(checks),
            "checks": checks,
            "error": type(exc).__name__ + ": " + str(exc),
        }
        try:
            write_json(VERIFICATION_SUMMARY_PATH, failure)
        except Exception:
            pass
        raise


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Build and verify fixed 3-fold clip-grouped CV for stgcn_dslmf_v2")
    ap.add_argument("--verify-only", action="store_true", help="only re-read and verify existing outputs")
    ap.add_argument("--build-only", action="store_true", help="build outputs without running verification")
    args = ap.parse_args()
    if args.verify_only and args.build_only:
        ap.error("choose at most one of --verify-only / --build-only")
    if not args.verify_only:
        build_outputs()
    if not args.build_only:
        summary = verify_cv()
        for rep in summary["folds"]:
            print("fold%d: n_train=%d n_val=%d val_counts=%s train_counts=%s" % (
                rep["fold_id"], rep["n_train_windows"], rep["n_val_windows"],
                rep["val_class_window_counts"], rep["train_class_window_counts"]))
        print("global: val_sizes=%s clip_counts=%s zt=%s" % (
            summary["global"]["fold_val_sizes"], summary["global"]["fold_clip_counts"], summary["global"]["zt_fold_map"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
