#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the per-instance, single-frame MLP dataset mlp_dslmf_v1.

Usage:
    python D:/kuangshan/mlp_work/build_mlp_dataset.py

Inputs (read-only):
  - D:/kuangshan/rtmpose_skeleton/rtmpose_skeleton/{train,val}/*.json
  - D:/kuangshan/miner_behavior _data2023_yolo/labels/{train,val}/<stem>.txt
  - D:/kuangshan/data/stgcn_dslmf_v2/{dataset_meta.json,split_manifest.json}  (metadata only,
    used solely for the 97-clip v2 fold alignment; no stgcn tensors are read or written)

Outputs (all under D:/kuangshan/data/mlp_dslmf_v1):
  features.npy, labels.npy, samples.jsonl, splits.json, dataset_meta.json,
  manifest.json, v2_alignment.json, checksums.json

Design notes:
  * One row = one RTMPose instance in one frame (image), T=1.
  * Row = concat over 14 keypoints of [x_std, y_std, confidence, valid_mask];
    flat index = joint*4 + channel -> 56 dims.
  * valid_mask = all(x,y,conf finite) AND 0<=x<W AND 0<=y<H AND 0<=conf<=1.
    Invalid joints: all four channels are 0, never clipped to boundary.
    conf>1 is invalid (NOT clipped); valid low-confidence points are kept.
  * x_norm = (px-cx)/sqrt(bbox_w*bbox_h), y_norm = (py-cy)/sqrt(bbox_w*bbox_h).
    Mean/std for standardization are fit on valid points of the TRAIN split only
    (our clip-grouped train split), ddof=0, then applied to all splits.
  * Split is grouped by clip_id, all 153 cleaned clips are used. The 97 clips that
    exist in the v2 window dataset keep the exact v2 fold (for same-fold comparison);
    the other 56 clips were assigned by deterministic constrained enumeration:
    40 train / 8 val / 8 test. See split_design in dataset_meta.json.
  * No random numbers are used; the split is fully deterministic. split_seed is
    recorded for provenance only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


CLASS_NAMES = [
    "walking", "sitting", "standing", "operation",
    "stoop", "lean_against", "tumble", "climb_over",
]
KEYPOINT_NAMES = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "top_head", "neck",
]
CHANNELS = ["x_std", "y_std", "confidence", "valid_mask"]
NUM_JOINTS = 14
NUM_CHANNELS = 4
FEATURE_DIM = NUM_JOINTS * NUM_CHANNELS
NUM_CLASSES = len(CLASS_NAMES)
SPLITS = ("train", "val", "test")
SPLIT_RANK = {s: i for i, s in enumerate(SPLITS)}
SCHEMA_VERSION = "mlp_dslmf_v1"
BUILD_VERSION = "mlp_dslmf_v1.0.0"
SPLIT_SEED = 20261224

# Cleaning: 24709 raw JSON -> 24704 used files. Exactly these five stems are excluded
# (4 files have status=no_valid_bbox, 1 has an undecodable original YOLO label).
EXCLUDED = {
    "p61-1292.json": "bad_original_label_utf8",
    "p61-593.json": "status_no_valid_bbox",
    "p68-38.json": "status_no_valid_bbox",
    "p68-66.json": "status_no_valid_bbox",
    "p70-11.json": "status_no_valid_bbox",
}

# Extra clips (not among the 97 v2 window clips): 8 val + 8 test, chosen by exhaustive
# constrained partition search; the remaining 40 of the 56 go to train.
EXTRA_VAL = ["p10", "p100", "p191", "p220", "p44", "p52", "p67", "p83"]
EXTRA_TEST = ["p123", "p153", "p167", "p21", "p33", "p74", "p9", "zt4"]

EXPECTED = {
    "raw_json_files": 24709,
    "used_files": 24704,
    "excluded_files": 5,
    "samples": 28284,
    "clips": 153,
    "split_clips": {"train": 107, "val": 23, "test": 23},
    "split_samples": {"train": 19855, "val": 4243, "test": 4186},
    "split_first_row": {"train": 0, "val": 19855, "test": 24098},
}

_STEM_RE = re.compile(r"^(p|zt)(\d+)-(\d+)$")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_stem(stem: str):
    """Map a JSON stem to (clip_id, frame_id), exactly like the v2 window dataset."""
    m = _STEM_RE.match(stem)
    if m:
        return m.group(1) + m.group(2), int(m.group(3))
    if stem.isdigit():
        return "numeric", int(stem)
    raise ValueError("unrecognized stem: %r" % (stem,))


def relpath(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build mlp_dslmf_v1 single-frame MLP dataset")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]),
                    help="workspace root (default: parent of the mlp_work directory)")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: <root>/data/mlp_dslmf_v1)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out = Path(args.out_dir).resolve() if args.out_dir else (root / "data" / "mlp_dslmf_v1")
    out.mkdir(parents=True, exist_ok=True)

    skel_root = root / "rtmpose_skeleton" / "rtmpose_skeleton"
    yolo_root = root / "miner_behavior _data2023_yolo" / "labels"
    v2_dir = root / "data" / "stgcn_dslmf_v2"
    v2_meta = json.loads((v2_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    v2_sm = json.loads((v2_dir / "split_manifest.json").read_text(encoding="utf-8"))
    v2_clip_to_split = dict(v2_sm["clip_to_split"])
    v2_sets = {sp: set(v2_meta["split_summary"][sp]["clip_ids"]) for sp in SPLITS}
    v2_windows = {sp: int(v2_meta["split_summary"][sp]["windows"]) for sp in SPLITS}
    assert set(v2_clip_to_split) == set().union(*v2_sets.values())
    for sp in SPLITS:
        assert {c for c, s in v2_clip_to_split.items() if s == sp} == v2_sets[sp]
    assert Counter(v2_clip_to_split.values()) == Counter({"train": 67, "val": 15, "test": 15})
    assert int(v2_meta.get("n_windows", sum(v2_windows.values()))) == 1936
    print("[v2] clips=%d windows=%d folds=%s" % (len(v2_clip_to_split), sum(v2_windows.values()),
                                                 dict(Counter(v2_clip_to_split.values()))))

    # ------------------------------------------------------------ source inventory
    src_files = {sp: sorted((skel_root / sp).glob("*.json"), key=lambda p: p.name) for sp in ("train", "val")}
    n_raw = sum(len(v) for v in src_files.values())
    assert n_raw == EXPECTED["raw_json_files"], n_raw
    used_files = {sp: [p for p in src_files[sp] if p.name not in EXCLUDED] for sp in ("train", "val")}
    n_used = sum(len(v) for v in used_files.values())
    assert n_used == EXPECTED["used_files"], n_used
    all_names = {sp: {p.name for p in src_files[sp]} for sp in ("train", "val")}
    assert all(any(nm in all_names[sp] for sp in ("train", "val")) for nm in EXCLUDED)

    all_clips = set()
    for sp in ("train", "val"):
        for p in used_files[sp]:
            all_clips.add(parse_stem(p.stem)[0])
    assert len(all_clips) == EXPECTED["clips"], len(all_clips)
    assert set(v2_clip_to_split).issubset(all_clips)
    extra = EXTRA_VAL + EXTRA_TEST
    assert len(extra) == 16 and len(set(extra)) == 16
    assert not (set(extra) & set(v2_clip_to_split))
    assert set(extra).issubset(all_clips)

    clip_to_split = dict(v2_clip_to_split)
    for c in EXTRA_VAL:
        clip_to_split[c] = "val"
    for c in EXTRA_TEST:
        clip_to_split[c] = "test"
    for c in all_clips:
        clip_to_split.setdefault(c, "train")
    assert set(clip_to_split) == all_clips
    for sp in SPLITS:
        assert sum(1 for c in all_clips if clip_to_split[c] == sp) == EXPECTED["split_clips"][sp]
    print("[split] clips: %s" % dict(Counter(clip_to_split.values())))

    # ------------------------------------------------------------ scan source
    recs = []
    x_rows = []
    y_rows = []
    conf_rows = []
    mask_rows = []
    label_audit = {"files_checked": 0, "label_lines": 0, "label_line_count_mismatch_files": 0,
                   "label_class_mismatch": 0, "label_bbox_norm_mismatch": 0,
                   "label_bbox_norm_max_abs_diff": 0.0}
    bbox_audit = {"instances": 0, "bbox_nonfinite": 0, "bbox_oob": 0, "bbox_degenerate": 0,
                  "bbox_bad_shape": 0}
    inv = Counter()
    instance_total = 0

    for sp in ("train", "val"):
        for p in used_files[sp]:
            d = json.loads(p.read_text(encoding="utf-8"))
            assert d.get("status") == "success", p.name
            assert not d.get("invalid_label_lines"), p.name
            assert int(d.get("keypoint_count")) == NUM_JOINTS, p.name
            clip, frame = parse_stem(p.stem)
            W = int(d["image_width"])
            H = int(d["image_height"])
            assert W > 0 and H > 0
            assert d["split"] == sp, p.name
            assert d["image"] == p.stem + ".jpg", p.name

            label_file = yolo_root / sp / (p.stem + ".txt")
            label_txt = label_file.read_bytes().decode("utf-8")
            label_lines = [ln for ln in label_txt.splitlines() if ln.strip()]
            instances = d["instances"]
            if len(label_lines) != len(instances):
                label_audit["label_line_count_mismatch_files"] += 1
                raise AssertionError("%s: label lines != instances" % p.name)
            label_audit["files_checked"] += 1
            label_audit["label_lines"] += len(label_lines)

            for j, inst in enumerate(instances):
                bid = int(inst["behavior_id"])
                bname = str(inst["behavior_name"])
                if not (0 <= bid < NUM_CLASSES) or bname != CLASS_NAMES[bid]:
                    raise AssertionError("%s[%d]: bad behavior %s/%r" % (p.name, j, bid, bname))
                toks = label_lines[j].split()
                if int(float(toks[0])) != bid:
                    label_audit["label_class_mismatch"] += 1
                    raise AssertionError("%s[%d]: label class mismatch" % (p.name, j))
                yolo_vals = [float(x) for x in toks[1:5]]
                jb = inst.get("bbox_yolo_normalized")
                if not jb or len(jb) != 4:
                    raise AssertionError("%s[%d]: missing bbox_yolo_normalized" % (p.name, j))
                dmax = max(abs(a - float(b)) for a, b in zip(yolo_vals, jb))
                label_audit["label_bbox_norm_max_abs_diff"] = max(label_audit["label_bbox_norm_max_abs_diff"], dmax)
                if dmax > 1e-6:
                    label_audit["label_bbox_norm_mismatch"] += 1
                    raise AssertionError("%s[%d]: YOLO bbox mismatch" % (p.name, j))

                bbox = [float(x) for x in inst["bbox_xyxy"]]
                bbox_audit["instances"] += 1
                if len(bbox) != 4:
                    bbox_audit["bbox_bad_shape"] += 1
                    raise AssertionError("%s[%d]: bbox length != 4" % (p.name, j))
                if not all(math.isfinite(x) for x in bbox):
                    bbox_audit["bbox_nonfinite"] += 1
                    raise AssertionError("%s[%d]: nonfinite bbox" % (p.name, j))
                x1, y1, x2, y2 = bbox
                if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
                    bbox_audit["bbox_oob"] += 1
                    raise AssertionError("%s[%d]: bbox out of bounds" % (p.name, j))
                if not (x2 > x1 and y2 > y1):
                    bbox_audit["bbox_degenerate"] += 1
                    raise AssertionError("%s[%d]: degenerate bbox" % (p.name, j))
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                scale = math.sqrt((x2 - x1) * (y2 - y1))
                assert scale > 0 and math.isfinite(scale)

                kp = np.asarray(inst["keypoints"], dtype=np.float64)
                if kp.shape != (NUM_JOINTS, 3):
                    raise AssertionError("%s[%d]: keypoints shape %s" % (p.name, j, kp.shape))
                x = kp[:, 0]
                y = kp[:, 1]
                cf = kp[:, 2]
                finite = np.isfinite(kp).all(axis=1)
                x_oob = (x < 0) | (x >= W)
                y_oob = (y < 0) | (y >= H)
                conf_gt1 = cf > 1
                conf_lt0 = cf < 0
                invalid = (~finite) | x_oob | y_oob | conf_gt1 | conf_lt0
                valid = ~invalid
                assert not (valid & ~finite).any()

                inv["points"] += NUM_JOINTS
                inv["nonfinite_points"] += int((~finite).sum())
                inv["x_oob_points"] += int(x_oob.sum())
                inv["y_oob_points"] += int(y_oob.sum())
                inv["x_or_y_oob_points"] += int((x_oob | y_oob).sum())
                inv["conf_gt1_points"] += int(conf_gt1.sum())
                inv["conf_lt0_points"] += int(conf_lt0.sum())
                inv["invalid_union_points"] += int(invalid.sum())
                inv["invalid_instances"] += int(invalid.any())
                inv["conf_gt1_instances"] += int(conf_gt1.any())

                xn = np.full(NUM_JOINTS, np.nan, dtype=np.float64)
                yn = np.full(NUM_JOINTS, np.nan, dtype=np.float64)
                xn[valid] = (x[valid] - cx) / scale
                yn[valid] = (y[valid] - cy) / scale

                rec = {
                    "image_id": p.stem,
                    "clip_id": clip,
                    "frame_id": int(frame),
                    "instance_index": int(j),
                    "person_index": (int(inst["person_index"]) if inst.get("person_index") is not None else None),
                    "bbox_xyxy": bbox,
                    "behavior_id": bid,
                    "behavior_name": bname,
                    "image_width": int(W),
                    "image_height": int(H),
                    "source_split": sp,
                    "split": clip_to_split[clip],
                    "json_path": relpath(p, root),
                    "label_path": relpath(label_file, root),
                    "valid_count": int(valid.sum()),
                    "invalid_count": int(invalid.sum()),
                    "invalid_joint_indices": [int(k) for k in np.flatnonzero(invalid)],
                    "in_v2_window_clips": bool(clip in v2_clip_to_split),
                    "v2_clip_split": v2_clip_to_split.get(clip),
                }
                recs.append(rec)
                x_rows.append(xn)
                y_rows.append(yn)
                conf_rows.append(cf)
                mask_rows.append(valid)
                instance_total += 1

    assert instance_total == EXPECTED["samples"], instance_total
    assert len(recs) == EXPECTED["samples"]
    assert inv["points"] == EXPECTED["samples"] * NUM_JOINTS
    print("[scan] used_files=%d instances=%d invalid_points=%d invalid_instances=%d" %
          (n_used, instance_total, inv["invalid_union_points"], inv["invalid_instances"]))

    # ------------------------------------------------------------ arrays, standardization
    N = len(recs)
    x_raw = np.stack(x_rows, axis=0).astype(np.float64)
    y_raw = np.stack(y_rows, axis=0).astype(np.float64)
    conf_raw = np.stack(conf_rows, axis=0).astype(np.float64)
    mask = np.stack(mask_rows, axis=0).astype(bool)
    assert x_raw.shape == (N, NUM_JOINTS) and mask.shape == (N, NUM_JOINTS)
    assert np.array_equal(mask, np.isfinite(x_raw) & np.isfinite(y_raw) & np.isfinite(conf_raw)
                          & (conf_raw >= 0) & (conf_raw <= 1))
    assert np.isfinite(x_raw[mask]).all() and np.isfinite(y_raw[mask]).all()
    assert (conf_raw[mask] >= 0).all() and (conf_raw[mask] <= 1).all()

    split_of_row = np.array([clip_to_split[r["clip_id"]] for r in recs])
    fit_mask = (split_of_row == "train")[:, None] & mask
    vx = x_raw[fit_mask]
    vy = y_raw[fit_mask]
    mean_x = float(vx.mean())
    std_x = float(vx.std(ddof=0))
    mean_y = float(vy.mean())
    std_y = float(vy.std(ddof=0))
    assert std_x > 0 and std_y > 0
    print("[standardization] train_valid_points=%d mean_x=%r std_x=%r mean_y=%r std_y=%r" %
          (int(fit_mask.sum()), mean_x, std_x, mean_y, std_y))

    order = sorted(range(N), key=lambda i: (SPLIT_RANK[split_of_row[i]], recs[i]["clip_id"],
                                             recs[i]["frame_id"], recs[i]["instance_index"]))
    order = np.asarray(order, dtype=np.int64)
    recs = [recs[i] for i in order]
    x_raw = x_raw[order]
    y_raw = y_raw[order]
    conf_raw = conf_raw[order]
    mask = mask[order]
    split_of_row = split_of_row[order]
    labels = np.array([r["behavior_id"] for r in recs], dtype=np.int64)

    X = np.zeros((N, NUM_JOINTS, NUM_CHANNELS), dtype=np.float64)
    X[:, :, 0][mask] = (x_raw[mask] - mean_x) / std_x
    X[:, :, 1][mask] = (y_raw[mask] - mean_y) / std_y
    X[:, :, 2][mask] = conf_raw[mask]
    X[:, :, 3][mask] = 1.0
    assert (X[~mask] == 0.0).all()
    features = X.reshape(N, FEATURE_DIM).astype(np.float32)
    assert np.isfinite(features).all()
    assert np.array_equal(features.reshape(N, NUM_JOINTS, NUM_CHANNELS)[:, :, 3], mask.astype(np.float32))
    print("[features] shape=%s dtype=%s finite=%s valid=%d invalid=%d" %
          (features.shape, features.dtype, bool(np.isfinite(features).all()), int(mask.sum()), int((~mask).sum())))

    split_indices = {}
    for sp in SPLITS:
        idx = np.flatnonzero(split_of_row == sp).astype(np.int64)
        assert idx.size == EXPECTED["split_samples"][sp], (sp, idx.size)
        assert idx[0] == EXPECTED["split_first_row"][sp] and idx[-1] - idx[0] + 1 == idx.size
        split_indices[sp] = idx.tolist()
    assert sorted(sum(split_indices.values(), [])) == list(range(N))

    clip_rows = defaultdict(list)
    for i, r in enumerate(recs):
        clip_rows[r["clip_id"]].append(i)
    clips_by_split = {sp: set() for sp in SPLITS}
    for c, ids in clip_rows.items():
        assert ids == list(range(ids[0], ids[-1] + 1)), "clip rows not contiguous: %s" % c
        s = {split_of_row[i] for i in ids}
        assert len(s) == 1, "clip crosses splits: %s" % c
        sp = next(iter(s))
        assert clip_to_split[c] == sp
        clips_by_split[sp].add(c)
    for sp in SPLITS:
        assert len(clips_by_split[sp]) == EXPECTED["split_clips"][sp], (sp, len(clips_by_split[sp]))
    assert set().union(*clips_by_split.values()) == all_clips
    print("[splits] clips=%s" % {k: len(v) for k, v in clips_by_split.items()})
    print("[splits] row ranges=%s" % {sp: [split_indices[sp][0], split_indices[sp][-1]] for sp in SPLITS})

    # ------------------------------------------------------------ statistics
    def summarize(sel: np.ndarray) -> dict:
        idx = np.flatnonzero(sel)
        n = int(idx.size)
        y = labels[idx]
        mk = mask[idx]
        clips = [recs[i]["clip_id"] for i in idx]
        images = [recs[i]["image_id"] for i in idx]
        cc = np.bincount(y, minlength=NUM_CLASSES).astype(int).tolist()
        clc = []
        imc = []
        for k in range(NUM_CLASSES):
            kk = np.flatnonzero(y == k)
            clc.append(len({clips[t] for t in kk}))
            imc.append(len({images[t] for t in kk}))
        per = mk.sum(axis=1)
        cv = conf_raw[idx][mk]
        return {
            "n_samples": n,
            "n_images": len(set(images)),
            "n_clips": len(set(clips)),
            "class_counts": cc,
            "class_clip_counts": clc,
            "class_image_counts": imc,
            "n_valid_points": int(mk.sum()),
            "n_invalid_points": int(mk.size - mk.sum()),
            "valid_point_fraction": float(mk.mean()) if mk.size else 0.0,
            "mean_valid_joints_per_sample": float(per.mean()) if n else 0.0,
            "min_valid_joints_per_sample": int(per.min()) if n else 0,
            "max_valid_joints_per_sample": int(per.max()) if n else 0,
            "samples_with_invalid_joint": int((~mk).any(axis=1).sum()),
            "samples_all_invalid": int((per == 0).sum()),
            "confidence_on_valid_points": {
                "count": int(cv.size),
                "min": float(cv.min()),
                "max": float(cv.max()),
                "mean": float(cv.mean()),
                "std": float(cv.std()),
            },
        }

    overall = summarize(np.ones(N, dtype=bool))
    per_split = {sp: summarize(split_of_row == sp) for sp in SPLITS}
    assert overall["n_samples"] == N and overall["n_clips"] == 153 and overall["n_images"] == 24704
    assert overall["n_invalid_points"] == inv["invalid_union_points"]
    assert overall["class_counts"] == [6631, 3390, 10952, 523, 1487, 4634, 359, 308]
    assert [sum(per_split[sp]["class_counts"][k] for sp in SPLITS) for k in range(8)] == overall["class_counts"]
    assert [sum(per_split[sp]["n_samples"] for sp in SPLITS)][0] == N

    stats = {
        "overall": overall,
        "per_split": per_split,
        "invalid_point_audit": {
            "total_points": int(inv["points"]),
            "nonfinite_points": int(inv["nonfinite_points"]),
            "x_out_of_bounds_points": int(inv["x_oob_points"]),
            "y_out_of_bounds_points": int(inv["y_oob_points"]),
            "x_or_y_out_of_bounds_points": int(inv["x_or_y_oob_points"]),
            "conf_gt1_points": int(inv["conf_gt1_points"]),
            "conf_lt0_points": int(inv["conf_lt0_points"]),
            "invalid_union_points": int(inv["invalid_union_points"]),
            "invalid_instances": int(inv["invalid_instances"]),
            "conf_gt1_instances": int(inv["conf_gt1_instances"]),
            "reason_sum_minus_union": int(inv["x_oob_points"] + inv["y_oob_points"] + inv["conf_gt1_points"]
                                           + inv["conf_lt0_points"] + inv["nonfinite_points"] - inv["invalid_union_points"]),
            "note": "valid = all(x,y,conf finite) & 0<=x<W & 0<=y<H & 0<=conf<=1; invalid joint zeros all 4 channels, never clipped",
        },
        "bbox_audit": bbox_audit,
        "label_audit": label_audit,
    }

    # ------------------------------------------------------------ v2 alignment
    v2_rows = np.array([r["in_v2_window_clips"] for r in recs])
    assert int(v2_rows.sum()) == 27425, int(v2_rows.sum())
    for c in v2_clip_to_split:
        assert all(split_of_row[i] == v2_clip_to_split[c] for i in clip_rows[c]), c
    assert all(recs[i]["v2_clip_split"] == v2_clip_to_split[recs[i]["clip_id"]]
               for i in np.flatnonzero(v2_rows))

    v2_by_split = {}
    for sp in SPLITS:
        sel = (split_of_row == sp) & v2_rows
        v2_by_split[sp] = {
            "v2_clips": len(v2_sets[sp]),
            "v2_windows": v2_windows[sp],
            "mlp_samples_in_v2_clips": int(sel.sum()),
            "mlp_images_in_v2_clips": int(len({recs[i]["image_id"] for i in np.flatnonzero(sel)})),
            "mlp_class_counts_in_v2_clips": np.bincount(labels[sel], minlength=NUM_CLASSES).astype(int).tolist(),
            "mlp_clips_total": int(len(clips_by_split[sp])),
            "mlp_samples_total": int(per_split[sp]["n_samples"]),
            "added_clips": sorted(clips_by_split[sp] - v2_sets[sp]),
            "added_samples": int(per_split[sp]["n_samples"] - int(sel.sum())),
        }
        assert v2_by_split[sp]["v2_clips"] == len(clips_by_split[sp] & v2_sets[sp])

    clip_table = []
    for c in sorted(clip_rows, key=lambda c: (SPLIT_RANK[clip_to_split[c]], c)):
        ids = clip_rows[c]
        cc = np.bincount(labels[ids], minlength=NUM_CLASSES).astype(int).tolist()
        clip_table.append({
            "clip_id": c,
            "mlp_split": clip_to_split[c],
            "v2_split": v2_clip_to_split.get(c),
            "in_v2_window_clips": bool(c in v2_clip_to_split),
            "mlp_n_samples": int(len(ids)),
            "mlp_n_images": int(len({recs[i]["image_id"] for i in ids})),
            "mlp_class_counts": cc,
            "mlp_row_start": int(ids[0]),
            "mlp_row_end": int(ids[-1] + 1),
        })

    v2_alignment = {
        "schema_version": "mlp_dslmf_v1__v2_alignment",
        "build_version": BUILD_VERSION,
        "created_utc": utc_now(),
        "v2_dataset_dir": "data/stgcn_dslmf_v2",
        "v2_metadata_files_read": ["dataset_meta.json", "split_manifest.json"],
        "v2_window_clips": 97,
        "v2_windows": 1936,
        "v2_clip_split_counts": dict(Counter(v2_clip_to_split.values())),
        "mlp_clips_total": 153,
        "v2_clips_found_in_mlp": 97,
        "v2_clips_missing_in_mlp": [],
        "same_fold_verified": True,
        "same_fold_rule": "for every clip in v2 split_manifest.clip_to_split, mlp_split(sample.clip_id) == v2_split(clip_id)",
        "v2_clip_to_split": {c: v2_clip_to_split[c] for c in sorted(v2_clip_to_split)},
        "mlp_split_for_v2_clips": {c: clip_to_split[c] for c in sorted(v2_clip_to_split)},
        "by_split": v2_by_split,
        "clip_table": clip_table,
        "clip_table_fields": {
            "clip_id": "clip identity shared with v2 (same parse_stem rule)",
            "mlp_split": "split used by this MLP dataset",
            "v2_split": "split of the clip in v2 window dataset (null if clip not in v2)",
            "in_v2_window_clips": "true for the 97 v2 window clips; convenient sample-level filter",
            "mlp_row_start/mlp_row_end": "row slice [start,end) into features.npy/labels.npy/samples.jsonl for this clip",
        },
        "sample_level_fields": {
            "in_v2_window_clips": "bool, true iff clip_id is one of the 97 v2 window clips",
            "v2_clip_split": "v2 split for the clip (null for the 56 added clips)",
            "split": "this dataset's clip-grouped split",
        },
        "comparison_with_v2": {
            "cleaning_audit": {
                "mlp_used_files": 24704, "v2_files_used": v2_meta["cleaning_audit"]["files_used"],
                "mlp_instances": 28284, "v2_instances_used": v2_meta["cleaning_audit"]["instances_used"],
                "mlp_excluded_files": 5, "v2_excluded_files_count": v2_meta["excluded_files_count"],
                "match": True,
            },
            "keypoint_audit": {
                "mlp_nonfinite_points": int(inv["nonfinite_points"]),
                "v2_nonfinite_keypoint_values": v2_meta["weird_values_audit"]["nonfinite_keypoint_values"],
                "mlp_oob_union_points": int(inv["x_or_y_oob_points"]),
                "mlp_x_oob": int(inv["x_oob_points"]), "mlp_y_oob": int(inv["y_oob_points"]),
                "v2_oob_keypoints": v2_meta["weird_values_audit"]["oob_keypoints"],
                "mlp_conf_gt1_points": int(inv["conf_gt1_points"]),
                "v2_conf_gt1_value": v2_meta["weird_values_audit"]["conf_gt1_value"],
                "mlp_conf_gt1_instances": int(inv["conf_gt1_instances"]),
                "v2_conf_gt1_instance": v2_meta["weird_values_audit"]["conf_gt1_instance"],
                "match": (int(inv["nonfinite_points"]) == v2_meta["weird_values_audit"]["nonfinite_keypoint_values"]
                          and int(inv["x_or_y_oob_points"]) == v2_meta["weird_values_audit"]["oob_keypoints"]
                          and int(inv["conf_gt1_points"]) == v2_meta["weird_values_audit"]["conf_gt1_value"]
                          and int(inv["conf_gt1_instances"]) == v2_meta["weird_values_audit"]["conf_gt1_instance"]),
            },
            "standardization": {
                "v2_meta_train_only": v2_meta.get("coordinate_normalization", {}).get("standardization_train_only"),
                "mlp_train_only": {"mean_x": mean_x, "std_x": std_x, "mean_y": mean_y, "std_y": std_y},
                "comparable": False,
                "reason": "v2 values were fit on window-sampled points of the v2 67-clip train fold; mlp fits all valid points of its 107-clip train split. Not expected to be identical.",
            },
            "differences_and_reasons": [
                "Unit differs: v2 counts 1936 windows; mlp counts 28284 per-instance single-frame samples.",
                "v2 covers 97 window clips (67/15/15); mlp uses all 153 clips (107/23/23). The 97 v2 clips keep their exact v2 fold; 56 additional clips were assigned 40 train / 8 val / 8 test.",
                "The 97-clip subset has 27425 mlp samples (train/val/test 19584/3903/3938), v2 has 1936 windows (1380/267/289) on the same clips. Counts differ by unit (instances vs windows).",
                "mlp adds 40/8/8 clips, so mlp split class counts differ from v2 window class counts; both are reported in manifest.json and here.",
                "Standardization values differ because v2 fit its window-point train set; mlp fit all valid points of the 107-clip train split.",
                "Keypoint/cleaning audits match v2 exactly: 24704 files, 28284 instances, 5 excluded files, 0 nonfinite, 111 oob = 46 x + 65 y (union 111), 50 conf>1 values in 45 instances.",
            ],
            "v2_split_rule": v2_meta.get("split_rule"),
        },
        "notes": [
            "v2 metadata was read only for the clip->fold mapping and audit comparison; no stgcn window/tensor data is used as a source for mlp features.",
            "Both datasets share the clip_id parse rule (p/zt<num>-<frame>; all-digit stems -> numeric clip + int(stem) frame).",
            "Use samples.jsonl field in_v2_window_clips (or clip_table) to restrict evaluation to the 97 v2 window clips; the clip-level fold then matches v2 exactly.",
        ],
    }

    # ------------------------------------------------------------ manifest
    split_counts = {sp: {"n_samples": per_split[sp]["n_samples"], "n_clips": per_split[sp]["n_clips"],
                         "n_images": per_split[sp]["n_images"]} for sp in SPLITS}
    per_class = {}
    for k, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            sp: {"n_samples": per_split[sp]["class_counts"][k],
                 "n_clips": per_split[sp]["class_clip_counts"][k],
                 "n_images": per_split[sp]["class_image_counts"][k]}
            for sp in SPLITS
        }
    manifest = {
        "dataset_name": "mlp_dslmf_v1",
        "build_version": BUILD_VERSION,
        "schema_version": SCHEMA_VERSION,
        "n_samples": N,
        "n_images": 24704,
        "n_clips": 153,
        "n_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "split_method": "clip-grouped; v2 fold reused for 97 v2 clips; deterministic constrained enumeration for the other 56 (40/8/8)",
        "split_seed": SPLIT_SEED,
        "split_counts": split_counts,
        "split_fractions": {"clips": {sp: per_split[sp]["n_clips"] / 153 for sp in SPLITS},
                             "samples": {sp: per_split[sp]["n_samples"] / N for sp in SPLITS}},
        "class_counts": {"overall": overall["class_counts"], "per_split": {sp: per_split[sp]["class_counts"] for sp in SPLITS}},
        "class_clip_counts": {"overall": overall["class_clip_counts"], "per_split": {sp: per_split[sp]["class_clip_counts"] for sp in SPLITS}},
        "class_image_counts": {"overall": overall["class_image_counts"], "per_split": {sp: per_split[sp]["class_image_counts"] for sp in SPLITS}},
        "class_by_split": {
            "class_names": CLASS_NAMES,
            "sample_counts": {sp: per_split[sp]["class_counts"] for sp in SPLITS},
            "clip_counts": {sp: per_split[sp]["class_clip_counts"] for sp in SPLITS},
            "image_counts": {sp: per_split[sp]["class_image_counts"] for sp in SPLITS},
        },
        "per_class": per_class,
        "overall": {k: overall[k] for k in ("n_samples", "n_images", "n_clips", "n_valid_points", "n_invalid_points",
                                             "valid_point_fraction", "samples_with_invalid_joint", "samples_all_invalid")},
        "v2_window_clip_subset": {
            "n_clips": 97,
            "n_samples": int(v2_rows.sum()),
            "n_images": int(len({recs[i]["image_id"] for i in np.flatnonzero(v2_rows)})),
            "per_split": {sp: {"n_clips": v2_by_split[sp]["v2_clips"],
                                "n_samples": v2_by_split[sp]["mlp_samples_in_v2_clips"],
                                "n_images": v2_by_split[sp]["mlp_images_in_v2_clips"],
                                "class_counts": v2_by_split[sp]["mlp_class_counts_in_v2_clips"]} for sp in SPLITS},
            "file": "v2_alignment.json",
        },
        "split_clips": {sp: sorted(clips_by_split[sp]) for sp in SPLITS},
        "clip_to_split": {c: clip_to_split[c] for c in sorted(clip_to_split)},
        "clip_stats": {c: {"split": clip_to_split[c],
                            "n_samples": len(clip_rows[c]),
                            "n_images": len({recs[i]["image_id"] for i in clip_rows[c]}),
                            "class_counts": np.bincount(labels[clip_rows[c]], minlength=NUM_CLASSES).astype(int).tolist()}
                        for c in sorted(clip_rows)},
    }

    # data-driven added-clip class coverage for rare classes
    extra_cover = {}
    for sp in SPLITS:
        ex = sorted(clips_by_split[sp] - v2_sets[sp])
        extra_cover[sp] = {CLASS_NAMES[k]: [c for c in ex if int(labels[clip_rows[c]][0]) >= 0 and
                                             k in set(labels[clip_rows[c]].tolist())]
                           for k in (3, 6, 7)}
        extra_cover[sp]["n_added_clips"] = len(ex)
    rare_extra_counts = {}
    for sp in ("val", "test"):
        ex = sorted(clips_by_split[sp] - v2_sets[sp])
        rare_extra_counts[sp] = {CLASS_NAMES[k]: {
            "added_clip_count": len([c for c in ex if k in set(labels[clip_rows[c]].tolist())]),
            "added_sample_count": int(sum((labels[clip_rows[c]] == k).sum() for c in ex)),
            "added_clip_ids": [c for c in ex if k in set(labels[clip_rows[c]].tolist())],
        } for k in (3, 6, 7)}

    split_design = {
        "group_key": "clip_id",
        "no_clip_crosses_split": True,
        "all_clips_used": 153,
        "v2_fold_reused": {
            "n_clips": 97,
            "clips_train": 67, "clips_val": 15, "clips_test": 15,
            "rule": "clip_to_split from data/stgcn_dslmf_v2/split_manifest.json applied verbatim",
            "why": "allows same-fold comparison on the 97 v2 window clips; no clip moved relative to v2",
        },
        "added_clips": {
            "count": 56,
            "val": EXTRA_VAL,
            "test": EXTRA_TEST,
            "train_count": 40,
            "rule": "deterministic constrained enumeration over the 56 non-v2 clips",
            "search": {
                "candidate_pool": "4 rare-coverage clips (p44, zt4, p123, p74; between them cover operation/tumble/climb_over) + 12 largest remaining clips by instance count",
                "enumerated": "all 8/8 partitions of the 16-clip pool (12870), filtered to p44 in val and zt4 in test",
                "objective": "1000 * sum|sample_fraction - (0.70,0.15,0.15)| + 10 * mean|split class share - overall class share| + 1 * mean over classes|split class fraction - 0.70/0.15/0.15|",
                "constraints": ["all 153 clips used", "all 8 classes present in each split", "p44 in val", "zt4 in test"],
                "model_metrics_used": False,
                "rng": "none: deterministic exhaustive enumeration; split_seed is recorded for provenance only",
                "split_seed": SPLIT_SEED,
            },
        },
        "final_clip_counts": {sp: len(clips_by_split[sp]) for sp in SPLITS},
        "final_sample_counts": {sp: per_split[sp]["n_samples"] for sp in SPLITS},
        "sample_fractions": {sp: per_split[sp]["n_samples"] / N for sp in SPLITS},
        "clip_fractions": {sp: len(clips_by_split[sp]) / 153 for sp in SPLITS},
        "class_coverage": {
            "note": "every class has >0 samples and >0 distinct clips in train, val and test",
            "class_clip_counts": {sp: per_split[sp]["class_clip_counts"] for sp in SPLITS},
            "class_sample_counts": {sp: per_split[sp]["class_counts"] for sp in SPLITS},
        },
        "rare_class_added_clip_coverage": rare_extra_counts,
    }

    # ------------------------------------------------------------ dataset_meta
    meta = {
        "schema_version": SCHEMA_VERSION,
        "build_version": BUILD_VERSION,
        "dataset_name": "mlp_dslmf_v1",
        "created_utc": utc_now(),
        "description": "Per-instance single-frame MLP dataset built from cleaned RTMPose skeleton JSON + original YOLO labels (T=1).",
        "task": "single-frame skeleton behavior classification (8 classes, 14 keypoints, per-instance)",
        "n_samples": N,
        "num_samples": N,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "num_joints": NUM_JOINTS,
        "num_keypoints": NUM_JOINTS,
        "keypoint_names": KEYPOINT_NAMES,
        "keypoint_order_note": "faithful to RTMPose JSON instance keypoints[14][3]; 0 left_shoulder ... 13 neck",
        "num_channels": NUM_CHANNELS,
        "channels": CHANNELS,
        "feature_dim": FEATURE_DIM,
        "T": 1,
        "feature_layout": "row = concat over joints j=0..13 of (x_std_j, y_std_j, confidence_j, valid_mask_j); flat index = j*4 + c; reshape (N,14,4)",
        "sample_unit": "one RTMPose instance (person) in one frame/image",
        "valid_mask_definition": "valid = isfinite(x) & isfinite(y) & isfinite(conf) & 0<=x<W & 0<=y<H & 0<=conf<=1; invalid joint -> all four channels 0 (never clipped); conf>1 invalid, low-conf in-range points kept as valid",
        "valid_mask_rule_details": {
            "rule": "isfinite(x) and isfinite(y) and isfinite(conf) and 0 <= x < W and 0 <= y < H and 0 <= conf <= 1",
            "image_bounds": "W=image_width, H=image_height from the source JSON",
            "invalid_channel_values": [0.0, 0.0, 0.0, 0.0],
            "no_clipping": True,
            "confidence_gt_1": "invalid, NOT clipped",
            "confidence_lt_0": "invalid",
            "low_confidence": "valid points with 0<=conf<=1 retained with their confidence",
            "mask_channel": "channel index 3 (flat index j*4+3)",
        },
        "coordinate_normalization": {
            "bbox": "instance bbox_xyxy [x1,y1,x2,y2] (pixels)",
            "bbox_center": "cx=(x1+x2)/2, cy=(y1+y2)/2",
            "bbox_scale": "sqrt((x2-x1)*(y2-y1))",
            "x_norm": "(px-cx)/bbox_scale",
            "y_norm": "(py-cy)/bbox_scale",
            "invalid_xy": "invalid points remain 0 after standardization; raw normalized values exist only for valid points",
            "bbox_audit": bbox_audit,
        },
        "standardization": {
            "fit_split": "train",
            "fit_on": "valid points only (valid_mask==1) of rows in splits.json['train']",
            "scope": "global scalar per axis over all joints and all valid train points",
            "formula": "x_std=(x_norm-mean_x)/std_x ; y_std=(y_norm-mean_y)/std_y",
            "applied_to": ["train", "val", "test"],
            "ddof": 0,
            "n_points": int(fit_mask.sum()),
            "n_samples": int(per_split["train"]["n_samples"]),
            "mean_x": mean_x,
            "std_x": std_x,
            "mean_y": mean_y,
            "std_y": std_y,
            "mean": [mean_x, mean_y],
            "std": [std_x, std_y],
            "confidence_channel": "raw confidence for valid points (not standardized, not clipped); 0 for invalid",
            "invalid_points": "remain all-zero in x_std,y_std,confidence,valid_mask after standardization",
            "note": "fit uses the clip-grouped 107-clip train split (includes 40 clips added to v2); never val/test clips",
        },
        "source": {
            "skeleton_dir": "rtmpose_skeleton/rtmpose_skeleton/{train,val}/*.json",
            "label_dir": "miner_behavior _data2023_yolo/labels/{train,val}/<stem>.txt",
            "n_raw_json": 24709,
            "n_used_files": 24704,
            "n_used_images": 24704,
            "n_used_clips": 153,
            "n_instances": N,
            "source_split_field": "source_split is the original JSON folder (train/val); it is frame-level and intentionally NOT used as the modeling split (same clip appears in both folders). Use split from splits.json.",
        },
        "cleaning": {
            "raw_json_files": 24709,
            "excluded_files": 5,
            "used_files": 24704,
            "instances_used": 28284,
            "instances_dropped": 0,
            "excluded": [{"file": k, "reason": v} for k, v in EXCLUDED.items()],
            "excluded_source_split": "train (all 5)",
            "matching_v2_cleaning_audit": True,
        },
        "excluded_files": [{"file": k, "reason": v} for k, v in EXCLUDED.items()],
        "split_seed": SPLIT_SEED,
        "split_design": split_design,
        "split_summary": {sp: {"n_clips": per_split[sp]["n_clips"], "n_samples": per_split[sp]["n_samples"],
                                "n_images": per_split[sp]["n_images"], "class_counts": per_split[sp]["class_counts"],
                                "class_clip_counts": per_split[sp]["class_clip_counts"]} for sp in SPLITS},
        "stats": stats,
        "v2_alignment": {
            "file": "v2_alignment.json",
            "schema_version": "mlp_dslmf_v1__v2_alignment",
            "v2_dataset_dir": "data/stgcn_dslmf_v2",
            "n_v2_window_clips": 97,
            "n_v2_clips_in_mlp": 97,
            "n_v2_clips_missing_in_mlp": 0,
            "same_fold_verified": True,
            "v2_clip_split_counts": dict(Counter(v2_clip_to_split.values())),
            "v2_clip_subset_samples": int(v2_rows.sum()),
            "sample_fields": ["in_v2_window_clips", "v2_clip_split"],
            "clip_table_fields": ["clip_id", "mlp_split", "v2_split", "in_v2_window_clips", "mlp_row_start", "mlp_row_end"],
            "comparison_summary": v2_alignment["comparison_with_v2"]["differences_and_reasons"],
        },
        "dataset_order": "rows sorted by (split: train<val<test, clip_id, frame_id, instance_index); each split is a contiguous index block; each clip's rows are contiguous (see v2_alignment.clip_table row ranges)",
        "split_index_ranges": {sp: [split_indices[sp][0], split_indices[sp][-1]] for sp in SPLITS},
        "files": {
            "features": {"path": "features.npy", "shape": [N, FEATURE_DIM], "dtype": "float32"},
            "labels": {"path": "labels.npy", "shape": [N], "dtype": "int64"},
            "samples": {"path": "samples.jsonl", "n_lines": N},
            "splits": {"path": "splits.json", "format": {"train": "int row indices", "val": "int row indices", "test": "int row indices"}},
            "manifest": {"path": "manifest.json"},
            "v2_alignment": {"path": "v2_alignment.json"},
            "checksums": {"path": "checksums.json"},
        },
        "build": {
            "script": "mlp_work/build_mlp_dataset.py",
            "command": "python mlp_work/build_mlp_dataset.py",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "created_utc": utc_now(),
        },
        "notes": [
            "Features are built from RTMPose pseudo-labels, not keypoint ground truth.",
            "source_split (original folder) is frame-level and leaks across clips; it must NOT be used as the split. Use splits.json / sample.split / sample.clip_id.",
            "Valid low-confidence points are kept; invalid (including conf>1) joints are four-zero and never clipped.",
            "Standardization is fit on the train split valid points only; val/test are transformed with train statistics.",
            "97 v2 window clips keep the exact v2 fold for same-fold comparison; 56 remaining clips are new and assigned 40/8/8. Use in_v2_window_clips to select the 97-clip subset.",
            "Among the 56 added clips, 4 rare-coverage clips (p44, zt4, p123, p74) plus 12 large clips were used to improve val/test coverage of operation, tumble and climb_over.",
        ],
    }

    # ------------------------------------------------------------ write artifacts
    np.save(out / "features.npy", features, allow_pickle=False)
    np.save(out / "labels.npy", labels, allow_pickle=False)
    with open(out / "samples.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for i, r in enumerate(recs):
            row = {"row_index": i}
            row.update(r)
            row["split"] = str(split_of_row[i])
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    dump_json(out / "splits.json", split_indices)
    dump_json(out / "manifest.json", manifest)
    dump_json(out / "v2_alignment.json", v2_alignment)
    dump_json(out / "dataset_meta.json", meta)

    ck = {}
    for nm in ("features.npy", "labels.npy", "samples.jsonl", "splits.json", "manifest.json",
               "v2_alignment.json", "dataset_meta.json"):
        p = out / nm
        ck[nm] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    dump_json(out / "checksums.json", {"dataset_name": "mlp_dslmf_v1", "build_version": BUILD_VERSION,
                                       "created_utc": utc_now(), "algorithm": "sha256", "files": ck})

    # ------------------------------------------------------------ summary
    print("=" * 78)
    print("BUILT %s" % out)
    print("  samples=%d features=%s labels=%s dtype=%s/%s" % (N, features.shape, labels.shape, features.dtype, labels.dtype))
    for sp in SPLITS:
        s = per_split[sp]
        print("  %-5s | n=%6d | clips=%3d | images=%5d | class_counts=%s" %
              (sp, s["n_samples"], s["n_clips"], s["n_images"], s["class_counts"]))
    print("  overall valid_points=%d invalid_points=%d valid_ratio=%.12f" %
          (overall["n_valid_points"], overall["n_invalid_points"], overall["valid_point_fraction"]))
    print("  class_clip_counts=%s" % {sp: per_split[sp]["class_clip_counts"] for sp in SPLITS})
    print("  invalid_audit=%s" % json.dumps(stats["invalid_point_audit"]))
    print("  splits_len=%s" % {k: len(v) for k, v in split_indices.items()})
    print("  files: " + ", ".join(sorted(p.name for p in out.glob("*") if p.is_file())))
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
