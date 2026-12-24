#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent verification of the mlp_dslmf_v1 per-instance MLP dataset.

Run:
    python D:/kuangshan/mlp_work/verify_mlp_dataset.py

The verifier re-reads the cleaned RTMPose JSON and original YOLO labels from disk, rebuilds
all expected targets/features independently, and checks the saved artifacts:
  * N = 28284, features float32 (28284,56) finite, labels int64 (28284,)
  * mask channel exactly 0/1, matches valid_mask definition from raw keypoints
  * invalid points: four channels all zero (never clipped)
  * x_std/y_std recomputed from raw bbox-centered coordinates + train-only statistics
  * labels match the source JSON instance behavior_id AND the original YOLO label class
  * clip-grouped split: splits.json ascending/disjoint/cover, no clip crosses splits
  * all statistics in dataset_meta.json / manifest.json recomputed exactly
  * 97-clip v2 fold alignment, clip table slices, v2 audit comparison, checksums

Writes verification_report.json next to the dataset. Exit code 0 iff all checks pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


CLASS_NAMES = ["walking", "sitting", "standing", "operation",
               "stoop", "lean_against", "tumble", "climb_over"]
KEYPOINT_NAMES = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                  "left_wrist", "right_wrist", "left_hip", "right_hip",
                  "left_knee", "right_knee", "left_ankle", "right_ankle",
                  "top_head", "neck"]
CHANNELS = ["x_std", "y_std", "confidence", "valid_mask"]
NUM_JOINTS = 14
NUM_CHANNELS = 4
FEATURE_DIM = 56
NUM_CLASSES = 8
SPLITS = ("train", "val", "test")
SPLIT_RANK = {s: i for i, s in enumerate(SPLITS)}

EXCLUDED = {
    "p61-1292.json": "bad_original_label_utf8",
    "p61-593.json": "status_no_valid_bbox",
    "p68-38.json": "status_no_valid_bbox",
    "p68-66.json": "status_no_valid_bbox",
    "p70-11.json": "status_no_valid_bbox",
}

EXPECTED = {
    "raw_json": 24709, "used_files": 24704, "excluded": 5,
    "n_samples": 28284, "n_images": 24704, "n_clips": 153,
    "class_counts": [6631, 3390, 10952, 523, 1487, 4634, 359, 308],
    "class_clip_counts": [133, 47, 108, 9, 55, 80, 6, 26],
    "split_clips": {"train": 107, "val": 23, "test": 23},
    "split_samples": {"train": 19855, "val": 4243, "test": 4186},
    "split_first_row": {"train": 0, "val": 19855, "test": 24098},
    "class_counts_per_split": {
        "train": [4814, 2181, 7634, 427, 1137, 3414, 63, 185],
        "val": [856, 675, 1676, 46, 200, 637, 84, 69],
        "test": [961, 534, 1642, 50, 150, 583, 212, 54],
    },
    "class_clip_counts_per_split": {
        "train": [95, 29, 66, 5, 36, 51, 2, 14],
        "val": [17, 10, 21, 2, 10, 14, 2, 5],
        "test": [21, 8, 21, 2, 9, 15, 2, 7],
    },
    "invalid": {"total_points": 395976, "nonfinite_points": 0, "x_out_of_bounds_points": 46,
                 "y_out_of_bounds_points": 65, "x_or_y_out_of_bounds_points": 111,
                 "conf_gt1_points": 50, "conf_lt0_points": 0, "invalid_union_points": 161,
                 "invalid_instances": 123, "conf_gt1_instances": 45},
    "valid_points": 395815,
    "std": {"mean_x": 0.0009866577909566885, "std_x": 0.18440833372765947,
            "mean_y": -0.11909850187276706, "std_y": 0.48463969433935117,
            "n_points": 277863, "n_samples": 19855},
    "v2": {"clips": 97, "windows": 1936, "bytes": 1936,
           "fold_counts": {"train": 67, "val": 15, "test": 15}},
    "v2_window_fold": {"train": 67, "val": 15, "test": 15},
    "v2_subset_samples": {"train": 19584, "val": 3903, "test": 3938},
    "v2_subset_images": {"train": 17333, "val": 3269, "test": 3289},
}

_STEM_RE = re.compile(r"^(p|zt)(\d+)-(\d+)$")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_stem(stem: str):
    m = _STEM_RE.match(stem)
    if m:
        return m.group(1) + m.group(2), int(m.group(3))
    if stem.isdigit():
        return "numeric", int(stem)
    raise ValueError("unrecognized stem: %r" % (stem,))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        ok = bool(ok)
        detail = str(detail)
        if len(detail) > 4000:
            detail = detail[:4000] + " ...(truncated)"
        self.items.append({"name": name, "passed": ok, "detail": detail})
        print(("PASS  " if ok else "FAIL  ") + name + ((" :: " + detail) if detail else ""), flush=True)
        return ok

    @property
    def failed(self):
        return [x for x in self.items if not x["passed"]]


def _num_eq(a, b, atol=1e-12, rtol=1e-12):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    try:
        a = float(a)
        b = float(b)
    except Exception:
        return False
    if a == b:
        return True
    return abs(a - b) <= atol + rtol * abs(b)


def deep_diff(actual, expected, path="", atol=1e-12, rtol=1e-12, out=None):
    if out is None:
        out = []
    if len(out) >= 25:
        return out
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            out.append("%s: expected dict, got %s" % (path, type(actual).__name__))
            return out
        for k in expected:
            if k not in actual:
                out.append("%s.%s: missing" % (path, k))
            else:
                deep_diff(actual[k], expected[k], path + "." + str(k), atol, rtol, out)
        return out
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)):
            out.append("%s: expected list, got %s" % (path, type(actual).__name__))
            return out
        if len(actual) != len(expected):
            out.append("%s: length %d != %d" % (path, len(actual), len(expected)))
            return out
        for i, (a, b) in enumerate(zip(actual, expected)):
            deep_diff(a, b, "%s[%d]" % (path, i), atol, rtol, out)
        return out
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if actual != expected:
            out.append("%s: %r != %r" % (path, actual, expected))
        return out
    if isinstance(expected, (int, float)):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            out.append("%s: %r != %r" % (path, actual, expected))
        elif isinstance(expected, int) and isinstance(actual, int):
            if actual != expected:
                out.append("%s: %r != %r" % (path, actual, expected))
        elif not _num_eq(actual, expected, atol, rtol):
            out.append("%s: %r != %r" % (path, actual, expected))
        return out
    if actual != expected:
        out.append("%s: %r != %r" % (path, actual, expected))
    return out


def main() -> int:
    t_start = time.time()
    ap = argparse.ArgumentParser(description="Verify mlp_dslmf_v1 dataset")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--report-name", default="verification_report.json")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else (root / "data" / "mlp_dslmf_v1")
    skel_root = root / "rtmpose_skeleton" / "rtmpose_skeleton"
    yolo_root = root / "miner_behavior _data2023_yolo" / "labels"
    v2_dir = root / "data" / "stgcn_dslmf_v2"

    ck = Checks()
    info = {}
    report = {}

    # ------------------------------------------------------------------ load artifacts
    required = ["features.npy", "labels.npy", "samples.jsonl", "splits.json",
                "dataset_meta.json", "manifest.json", "v2_alignment.json", "checksums.json"]
    missing = [f for f in required if not (data_dir / f).is_file()]
    ck.add("artifacts_present", not missing, "missing=%s" % missing)
    if missing:
        raise SystemExit("missing artifacts: %s" % missing)

    features = np.load(data_dir / "features.npy", allow_pickle=False)
    labels = np.load(data_dir / "labels.npy", allow_pickle=False)
    meta = json.loads((data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    valign = json.loads((data_dir / "v2_alignment.json").read_text(encoding="utf-8"))
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    checksums = json.loads((data_dir / "checksums.json").read_text(encoding="utf-8"))
    with open(data_dir / "samples.jsonl", encoding="utf-8") as fh:
        samples = [json.loads(line) for line in fh if line.strip()]

    N = EXPECTED["n_samples"]
    ck.add("features_shape_dtype", features.shape == (N, FEATURE_DIM) and features.dtype == np.float32,
           "shape=%s dtype=%s" % (features.shape, features.dtype))
    ck.add("labels_shape_dtype", labels.shape == (N,) and labels.dtype == np.int64,
           "shape=%s dtype=%s" % (labels.shape, labels.dtype))
    ck.add("samples_line_count", len(samples) == N, "n=%d" % len(samples))

    finite = np.isfinite(features).all()
    ck.add("features_all_finite", finite,
           "finite=%s min=%.6g max=%.6g" % (bool(finite), float(np.nanmin(features)), float(np.nanmax(features))))
    ck.add("labels_range", bool(np.unique(labels).tolist() == list(range(NUM_CLASSES))),
           "unique=%s counts=%s" % (np.unique(labels).tolist(), np.bincount(labels, minlength=NUM_CLASSES).tolist()))

    # ------------------------------------------------------------------ splits.json structure
    split_ok = isinstance(splits, dict) and set(splits) == set(SPLITS)
    ck.add("splits_json_plain_lists", split_ok and all(isinstance(splits[s], list) for s in SPLITS),
           "keys=%s" % (list(splits) if isinstance(splits, dict) else type(splits).__name__))
    all_idx = []
    split_issues = []
    for sp in SPLITS:
        idx = splits.get(sp, []) if isinstance(splits, dict) else []
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in idx):
            split_issues.append(sp + ": non-int entries")
        elif idx != sorted(set(idx)):
            split_issues.append(sp + ": not strictly ascending")
        elif any(x < 0 or x >= N for x in idx):
            split_issues.append(sp + ": out of range")
        elif len(idx) != EXPECTED["split_samples"][sp]:
            split_issues.append(sp + ": len %d != %d" % (len(idx), EXPECTED["split_samples"][sp]))
        elif idx and (idx[0] != EXPECTED["split_first_row"][sp] or idx != list(range(idx[0], idx[-1] + 1))):
            split_issues.append(sp + ": not a contiguous expected block")
        all_idx.extend(idx)
    ck.add("splits_sorted_disjoint_cover", not split_issues and sorted(all_idx) == list(range(N)),
           "; ".join(split_issues) or "union=0..%d, sizes=%s" % (N - 1, {k: len(v) for k, v in splits.items()}))

    row_split = np.empty(N, dtype=object)
    for sp in SPLITS:
        for i in splits[sp]:
            row_split[i] = sp

    # ------------------------------------------------------------------ samples structure
    required_fields = ["row_index", "image_id", "clip_id", "frame_id", "instance_index", "person_index",
                       "bbox_xyxy", "behavior_id", "behavior_name", "image_width", "image_height",
                       "source_split", "split", "json_path", "label_path", "valid_count", "invalid_count",
                       "invalid_joint_indices", "in_v2_window_clips", "v2_clip_split"]
    field_issues = []
    for i, r in enumerate(samples):
        miss = [k for k in required_fields if k not in r]
        if miss:
            field_issues.append("row %d missing %s" % (i, miss))
            break
        if r["row_index"] != i:
            field_issues.append("row %d row_index=%r" % (i, r.get("row_index")))
            break
    ck.add("samples_required_fields_and_row_index", not field_issues,
           "; ".join(field_issues) or "fields=%d" % len(required_fields))

    # key parse: clip/frame from image_id must equal clip_id/frame_id
    image_id_of = [r["image_id"] for r in samples]
    inst_of = np.array([r["instance_index"] for r in samples], dtype=np.int64)
    clip_of = []
    frame_of = []
    parse_issues = []
    for i, r in enumerate(samples):
        try:
            c, f = parse_stem(r["image_id"])
        except Exception as e:
            parse_issues.append("row %d %s" % (i, e))
            break
        clip_of.append(c)
        frame_of.append(f)
        if c != r["clip_id"] or f != r["frame_id"]:
            parse_issues.append("row %d %r -> (%s,%s) != (%s,%s)" % (i, r["image_id"], c, f, r["clip_id"], r["frame_id"]))
            break
    ck.add("samples_clip_frame_parse", not parse_issues,
           "; ".join(parse_issues) or "clips=%d" % len(set(clip_of)))

    key_to_row = {}
    dup = 0
    for i, r in enumerate(samples):
        k = (r["image_id"], r["instance_index"])
        if k in key_to_row:
            dup += 1
        key_to_row[k] = i
    ck.add("samples_keys_unique", dup == 0 and len(key_to_row) == N, "duplicates=%d unique=%d" % (dup, len(key_to_row)))

    split_match_issues = []
    for i, r in enumerate(samples):
        if r["split"] != row_split[i]:
            split_match_issues.append("row %d split=%r vs splits.json=%r" % (i, r["split"], row_split[i]))
            break
        if r["behavior_id"] != int(labels[i]):
            split_match_issues.append("row %d behavior_id=%r != labels[%d]=%r" % (i, r["behavior_id"], i, labels[i]))
            break
        if not (0 <= int(r["behavior_id"]) < NUM_CLASSES) or r["behavior_name"] != CLASS_NAMES[int(r["behavior_id"])]:
            split_match_issues.append("row %d bad behavior name" % i)
            break
    ck.add("samples_split_labels_consistent", not split_match_issues, "; ".join(split_match_issues) or "all rows")

    # clip grouping
    clip_rows = defaultdict(list)
    for i, c in enumerate(clip_of):
        clip_rows[c].append(i)
    cross = {c: sorted({row_split[i] for i in ids}) for c, ids in clip_rows.items()
             if len({row_split[i] for i in ids}) != 1}
    ck.add("no_clip_crosses_split", not cross, "crossing clips=%s" % (list(cross.items())[:5] if cross else []))
    clips_by_split = {sp: {c for c in clip_rows if row_split[clip_rows[c][0]] == sp} for sp in SPLITS}
    ck.add("split_clip_counts", all(len(clips_by_split[sp]) == EXPECTED["split_clips"][sp] for sp in SPLITS),
           "clips=%s" % {sp: len(clips_by_split[sp]) for sp in SPLITS})
    noncontig = [c for c, ids in clip_rows.items() if ids != list(range(ids[0], ids[-1] + 1))]
    ck.add("clips_rows_contiguous", not noncontig, "non-contiguous=%s" % noncontig[:5])
    ck.add("all_153_clips_used", len(clip_rows) == EXPECTED["n_clips"], "n=%d" % len(clip_rows))

    # canonical order check
    exp_order = sorted(range(N), key=lambda i: (SPLIT_RANK[row_split[i]], clip_of[i], frame_of[i], inst_of[i]))
    ck.add("samples_row_order_canonical", exp_order == list(range(N)),
           "sorted by (split, clip_id, frame_id, instance_index); row 0=%s..." % samples[0]["image_id"])

    # ------------------------------------------------------------------ checksums
    cks = checksums.get("files", {})
    ck_issues = []
    for nm in ["features.npy", "labels.npy", "samples.jsonl", "splits.json", "manifest.json",
               "v2_alignment.json", "dataset_meta.json"]:
        if nm not in cks:
            ck_issues.append("missing entry " + nm)
            continue
        actual = sha256_file(data_dir / nm)
        if actual != cks[nm].get("sha256"):
            ck_issues.append("%s sha mismatch" % nm)
        if (data_dir / nm).stat().st_size != cks[nm].get("bytes"):
            ck_issues.append("%s size mismatch" % nm)
    ck.add("checksums_sha256_match", not ck_issues, "; ".join(ck_issues) or "7 files verified")

    # ------------------------------------------------------------------ raw source scan (independent recompute)
    files_raw = {sp: sorted((skel_root / sp).glob("*.json"), key=lambda p: p.name) for sp in ("train", "val")}
    raw_names = {sp: [p.name for p in files_raw[sp]] for sp in ("train", "val")}
    n_raw = sum(len(v) for v in raw_names.values())
    used_names = {sp: [n for n in raw_names[sp] if n not in EXCLUDED] for sp in ("train", "val")}
    n_used = sum(len(v) for v in used_names.values())
    ck.add("raw_source_counts_24709_used_24704", n_raw == 24709 and n_used == 24704,
           "raw=%d used=%d excluded=%d" % (n_raw, n_used, n_raw - n_used))
    ck.add("excluded_files_exact", set(sum([raw_names[sp] for sp in ("train", "val")], [])) - set(sum([used_names[sp] for sp in ("train", "val")], [])) == set(EXCLUDED),
           "excluded=%s" % sorted(EXCLUDED))

    # validate the 5 excluded files really are the 4 no_valid_bbox + 1 bad YOLO label
    excl_issues = []
    for nm in EXCLUDED:
        for sp in ("train", "val"):
            if nm in raw_names[sp]:
                break
        else:
            excl_issues.append(nm + " not found")
            continue
        try:
            d = json.loads((skel_root / sp / nm).read_text(encoding="utf-8"))
        except Exception as e:
            excl_issues.append("%s json: %s" % (nm, e))
            continue
        if EXCLUDED[nm] == "status_no_valid_bbox":
            if d.get("status") != "no_valid_bbox":
                excl_issues.append("%s status=%r" % (nm, d.get("status")))
        else:
            try:
                (yolo_root / sp / (Path(nm).stem + ".txt")).read_bytes().decode("utf-8")
                excl_issues.append("%s label unexpectedly decodes" % nm)
            except UnicodeDecodeError:
                pass
            if d.get("status") != "success":
                excl_issues.append("%s status=%r" % (nm, d.get("status")))
    ck.add("excluded_files_reason_verified", not excl_issues, "; ".join(excl_issues) or "4 status=no_valid_bbox + 1 undecodable YOLO label")

    # verify sample json_path/label_path set equals the actual cleaned file sets
    exp_json_paths = set()
    exp_label_paths = set()
    for sp in ("train", "val"):
        for nm in used_names[sp]:
            stem = Path(nm).stem
            exp_json_paths.add((skel_root / sp / nm).resolve().relative_to(root).as_posix())
            exp_label_paths.add((yolo_root / sp / (stem + ".txt")).resolve().relative_to(root).as_posix())
    got_json_paths = {r["json_path"] for r in samples}
    got_label_paths = {r["label_path"] for r in samples}
    ck.add("sample_paths_cover_all_used_files", got_json_paths == exp_json_paths and got_label_paths == exp_label_paths,
           "json_paths=%d label_paths=%d" % (len(got_json_paths), len(got_label_paths)))

    # raw instance scan; arrays aligned to sample rows
    exp_xn = np.full((N, NUM_JOINTS), np.nan, dtype=np.float64)
    exp_yn = np.full((N, NUM_JOINTS), np.nan, dtype=np.float64)
    exp_conf = np.zeros((N, NUM_JOINTS), dtype=np.float64)
    exp_mask = np.zeros((N, NUM_JOINTS), dtype=bool)
    exp_label = np.full(N, -1, dtype=np.int64)
    exp_bbox = [None] * N
    exp_wh = [None] * N
    exp_src = [None] * N
    exp_valid_count = np.zeros(N, dtype=np.int64)
    exp_invalid_idx = [None] * N

    inv = Counter()
    bbox_a = Counter()
    label_a = {"files_checked": 0, "label_lines": 0, "label_line_count_mismatch_files": 0,
               "label_class_mismatch": 0, "label_bbox_norm_mismatch": 0, "label_bbox_norm_max_abs_diff": 0.0}
    src_meta_issues = []
    seen = set()
    source_split_counts = {"train": 0, "val": 0}
    n_inst = 0

    for sp in ("train", "val"):
        for nm in used_names[sp]:
            p = skel_root / sp / nm
            d = json.loads(p.read_text(encoding="utf-8"))
            stem = p.stem
            if d.get("status") != "success":
                src_meta_issues.append("%s status" % nm)
                continue
            if d.get("split") != sp or d.get("image") != stem + ".jpg":
                src_meta_issues.append("%s split/image mismatch" % nm)
            if int(d.get("keypoint_count", -1)) != NUM_JOINTS:
                src_meta_issues.append("%s keypoint_count" % nm)
            W = int(d["image_width"])
            H = int(d["image_height"])
            label_file = yolo_root / sp / (stem + ".txt")
            try:
                lines = [ln for ln in label_file.read_bytes().decode("utf-8").splitlines() if ln.strip()]
            except Exception as e:
                src_meta_issues.append("%s label decode: %s" % (nm, e))
                continue
            instances = d["instances"]
            label_a["files_checked"] += 1
            label_a["label_lines"] += len(lines)
            if len(lines) != len(instances):
                label_a["label_line_count_mismatch_files"] += 1
                src_meta_issues.append("%s label lines %d != %d" % (nm, len(lines), len(instances)))
                continue

            for j, inst in enumerate(instances):
                key = (stem, j)
                i = key_to_row.get(key)
                if i is None:
                    src_meta_issues.append("source %s[%d] not in samples" % (stem, j))
                    continue
                if key in seen:
                    src_meta_issues.append("duplicate source key %s[%d]" % (stem, j))
                seen.add(key)
                n_inst += 1

                bid = int(inst["behavior_id"])
                if not (0 <= bid < NUM_CLASSES) or inst["behavior_name"] != CLASS_NAMES[bid]:
                    src_meta_issues.append("%s[%d] bad behavior" % (stem, j))
                exp_label[i] = bid

                toks = lines[j].split()
                if len(toks) != 5:
                    label_a["label_class_mismatch"] += 1
                    src_meta_issues.append("%s[%d] label token count" % (stem, j))
                else:
                    if int(float(toks[0])) != bid:
                        label_a["label_class_mismatch"] += 1
                        src_meta_issues.append("%s[%d] YOLO class != JSON behavior_id" % (stem, j))
                    yb = [float(x) for x in toks[1:5]]
                    jb = inst.get("bbox_yolo_normalized")
                    if not jb or len(jb) != 4:
                        label_a["label_bbox_norm_mismatch"] += 1
                    else:
                        dmax = max(abs(a - float(b)) for a, b in zip(yb, jb))
                        label_a["label_bbox_norm_max_abs_diff"] = max(label_a["label_bbox_norm_max_abs_diff"], dmax)
                        if dmax > 1e-6:
                            label_a["label_bbox_norm_mismatch"] += 1

                bbox = [float(x) for x in inst["bbox_xyxy"]]
                bbox_a["instances"] += 1
                if len(bbox) != 4:
                    bbox_a["bbox_bad_shape"] += 1
                if not all(math.isfinite(x) for x in bbox):
                    bbox_a["bbox_nonfinite"] += 1
                x1, y1, x2, y2 = bbox
                if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
                    bbox_a["bbox_oob"] += 1
                if not (x2 > x1 and y2 > y1):
                    bbox_a["bbox_degenerate"] += 1
                exp_bbox[i] = bbox
                exp_wh[i] = (W, H)
                exp_src[i] = sp
                source_split_counts[sp] += 1

                kp = np.asarray(inst["keypoints"], dtype=np.float64)
                if kp.shape != (NUM_JOINTS, 3):
                    src_meta_issues.append("%s[%d] kp shape" % (stem, j))
                    continue
                x = kp[:, 0]
                y = kp[:, 1]
                cf = kp[:, 2]
                fin = np.isfinite(kp).all(axis=1)
                xo = (x < 0) | (x >= W)
                yo = (y < 0) | (y >= H)
                cgt1 = cf > 1
                clt0 = cf < 0
                invalid = (~fin) | xo | yo | cgt1 | clt0
                valid = ~invalid
                inv["total_points"] += NUM_JOINTS
                inv["nonfinite_points"] += int((~fin).sum())
                inv["x_out_of_bounds_points"] += int(xo.sum())
                inv["y_out_of_bounds_points"] += int(yo.sum())
                inv["x_or_y_out_of_bounds_points"] += int((xo | yo).sum())
                inv["conf_gt1_points"] += int(cgt1.sum())
                inv["conf_lt0_points"] += int(clt0.sum())
                inv["invalid_union_points"] += int(invalid.sum())
                inv["invalid_instances"] += int(invalid.any())
                inv["conf_gt1_instances"] += int(cgt1.any())

                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                scale = math.sqrt((x2 - x1) * (y2 - y1))
                if valid.any():
                    exp_xn[i][valid] = (x[valid] - cx) / scale
                    exp_yn[i][valid] = (y[valid] - cy) / scale
                exp_conf[i] = cf
                exp_mask[i] = valid
                exp_valid_count[i] = int(valid.sum())
                exp_invalid_idx[i] = np.flatnonzero(invalid).tolist()

    ck.add("source_instances_scanned_28284", n_inst == N and len(seen) == N and len(key_to_row) == N,
           "scanned=%d matched=%d" % (n_inst, len(seen)))
    ck.add("source_meta_checks", not src_meta_issues, "; ".join(src_meta_issues[:10]) or "all source JSONs consistent")
    ck.add("samples_keyset_equals_source_instances", set(key_to_row) == seen,
           "samples=%d source=%d" % (len(key_to_row), len(seen)))

    # ------------------------------------------------------------------ compare metadata fields from source
    meta_issues = []
    for i, r in enumerate(samples):
        if r["source_split"] != exp_src[i]:
            meta_issues.append("row %d source_split" % i)
        if r["bbox_xyxy"] != exp_bbox[i]:
            meta_issues.append("row %d bbox differs" % i)
        if (r["image_width"], r["image_height"]) != exp_wh[i]:
            meta_issues.append("row %d W/H" % i)
        if r["behavior_id"] != int(exp_label[i]) or r["behavior_name"] != CLASS_NAMES[int(exp_label[i])]:
            meta_issues.append("row %d label" % i)
        if r["valid_count"] != int(exp_valid_count[i]) or r["invalid_count"] != int(NUM_JOINTS - exp_valid_count[i]):
            meta_issues.append("row %d valid_count" % i)
        if r["invalid_joint_indices"] != exp_invalid_idx[i]:
            meta_issues.append("row %d invalid_joint_indices" % i)
        if list(r["bbox_xyxy"]) != list(exp_bbox[i]):
            meta_issues.append("row %d bbox value" % i)
        if len(meta_issues) >= 20:
            break
    ck.add("samples_metadata_matches_source", not meta_issues, "; ".join(meta_issues[:10]) or "28284 rows: bbox/W/H/valid_count/invalid_joint_indices/source_split/behavior")

    ck.add("labels_match_source_json_and_yolo",
           np.array_equal(labels, exp_label)
           and label_a["label_class_mismatch"] == 0
           and label_a["label_bbox_norm_mismatch"] == 0
           and label_a["label_line_count_mismatch_files"] == 0,
           "labels==JSON behavior_id: %s; YOLO class mismatch=%d; bbox_norm max_abs_diff=%.3g; files=%d lines=%d" %
           (bool(np.array_equal(labels, exp_label)), label_a["label_class_mismatch"],
            label_a["label_bbox_norm_max_abs_diff"], label_a["files_checked"], label_a["label_lines"]))

    # source_split leak statistic (provenance only)
    clip_src = defaultdict(set)
    for i, c in enumerate(clip_of):
        clip_src[c].add(samples[i]["source_split"])
    n_mixed_source = sum(1 for c, s in clip_src.items() if len(s) == 2)
    ck.add("source_split_is_frame_level_not_used", n_mixed_source > 0,
           "clips appearing in BOTH source train and val folders: %d / 153 (source_split is provenance, not the modeling split)" % n_mixed_source)

    # ------------------------------------------------------------------ standardization (train valid only)
    fit_mask = (row_split == "train")[:, None] & exp_mask
    vx = exp_xn[fit_mask]
    vy = exp_yn[fit_mask]
    m_x = float(vx.mean())
    s_x = float(vx.std(ddof=0))
    m_y = float(vy.mean())
    s_y = float(vy.std(ddof=0))
    st = meta.get("standardization", {})
    std_issues = []
    for nm, val in [("mean_x", m_x), ("std_x", s_x), ("mean_y", m_y), ("std_y", s_y)]:
        if not _num_eq(st.get(nm), val, 1e-15, 0):
            std_issues.append("%s: stored %r recomputed %r" % (nm, st.get(nm), val))
    if st.get("n_points") != int(fit_mask.sum()) or st.get("n_samples") != int((row_split == "train").sum()):
        std_issues.append("n_points/n_samples mismatch")
    if st.get("fit_split") != "train":
        std_issues.append("fit_split != train")
    ck.add("standardization_train_only_matches_recompute", not std_issues and st.get("ddof") == 0,
           "; ".join(std_issues) or "n_points=%d mean_x=%r std_x=%r mean_y=%r std_y=%r (ddof=0)" %
           (int(fit_mask.sum()), m_x, s_x, m_y, s_y))
    ck.add("standardization_expected_constants",
           all(_num_eq(st.get(k), EXPECTED["std"][k], 1e-15, 0) for k in ("mean_x", "std_x", "mean_y", "std_y"))
           and st.get("n_points") == EXPECTED["std"]["n_points"] and st.get("n_samples") == EXPECTED["std"]["n_samples"],
           "expected values match")

    # ------------------------------------------------------------------ features recompute / mask checks
    mean_x, std_x, mean_y, std_y = float(st["mean_x"]), float(st["std_x"]), float(st["mean_y"]), float(st["std_y"])
    Xr = features.reshape(N, NUM_JOINTS, NUM_CHANNELS)
    mask_ch = Xr[:, :, 3]
    mask_binary = bool(np.isin(mask_ch, [0.0, 1.0]).all())
    ck.add("mask_channel_binary", mask_binary, "unique=%s shape=%s" % (np.unique(mask_ch).tolist(), mask_ch.shape))
    ck.add("mask_matches_valid_definition", np.array_equal(mask_ch.astype(bool), exp_mask) and mask_binary,
           "valid=%d invalid=%d mask_equal=%s" % (int(exp_mask.sum()), int((~exp_mask).sum()), bool(np.array_equal(mask_ch.astype(bool), exp_mask))))

    invalid_all_zero = bool((Xr[~exp_mask] == 0.0).all())
    ck.add("invalid_points_all_four_channels_zero", invalid_all_zero and int((~exp_mask).sum()) == 161,
           "invalid points=%d; all zero=%s" % (int((~exp_mask).sum()), invalid_all_zero))
    ck.add("valid_points_nonzero_mask_only", bool((mask_ch[exp_mask] == 1.0).all()), "valid mask all 1")

    ex_x = np.zeros((N, NUM_JOINTS), dtype=np.float64)
    ex_y = np.zeros((N, NUM_JOINTS), dtype=np.float64)
    ex_c = np.zeros((N, NUM_JOINTS), dtype=np.float64)
    ex_x[exp_mask] = (exp_xn[exp_mask] - mean_x) / std_x
    ex_y[exp_mask] = (exp_yn[exp_mask] - mean_y) / std_x * 0 + (exp_yn[exp_mask] - mean_y) / std_y
    ex_c[exp_mask] = exp_conf[exp_mask]
    ex_feat = np.zeros((N, NUM_JOINTS, NUM_CHANNELS), dtype=np.float64)
    ex_feat[:, :, 0] = ex_x
    ex_feat[:, :, 1] = ex_y
    ex_feat[:, :, 2] = ex_c
    ex_feat[:, :, 3] = exp_mask.astype(np.float64)
    ex32 = ex_feat.reshape(N, FEATURE_DIM).astype(np.float32)
    max_abs = float(np.abs(features - ex32).max())
    ck.add("features_match_independent_recompute", max_abs <= 1e-6,
           "max_abs_diff=%g; allclose(atol=1e-6,rtol=1e-6)=%s; exact_equal=%s" %
           (max_abs, bool(np.allclose(features, ex32, atol=1e-6, rtol=1e-6)),
            bool(np.array_equal(features, ex32))))

    # x/y/confidence channels separately
    valid = exp_mask
    dx = np.abs(Xr[:, :, 0][valid].astype(np.float64) - ((exp_xn[valid] - mean_x) / std_x))
    dy = np.abs(Xr[:, :, 1][valid].astype(np.float64) - ((exp_yn[valid] - mean_y) / std_y))
    dc = np.abs(Xr[:, :, 2][valid].astype(np.float64) - exp_conf[valid])
    ck.add("feature_channels_normalization_exact", max(dx.max(), dy.max(), dc.max()) <= 1e-6,
           "max_abs_diff x=%g y=%g conf=%g" % (dx.max(), dy.max(), dc.max()))

    # train standardized mean/std (fit property)
    Xtr = features[:, 0::4][splits["train"]][exp_mask[splits["train"]]].astype(np.float64)
    Ytr = features[:, 1::4][splits["train"]][exp_mask[splits["train"]]].astype(np.float64)
    ck.add("train_standardized_mean0_std1", abs(Xtr.mean()) < 1e-5 and abs(Xtr.std() - 1) < 1e-5
           and abs(Ytr.mean()) < 1e-5 and abs(Ytr.std() - 1) < 1e-5,
           "train valid x mean=%.3g std=%.8f; y mean=%.3g std=%.8f" % (Xtr.mean(), Xtr.std(), Ytr.mean(), Ytr.std()))

    cval = Xr[:, :, 2][exp_mask].astype(np.float64)
    ck.add("confidence_valid_range_kept", cval.min() >= 0 and cval.max() <= 1 and cval.size == int(exp_mask.sum()),
           "valid conf count=%d min=%.6g max=%.6g mean=%.4f; low-conf(<0.1) retained=%d" %
           (cval.size, cval.min(), cval.max(), cval.mean(), int((cval < 0.1).sum())))
    ck.add("conf_gt1_not_clipped", bool((Xr[:, :, 2] <= 1.0).all()) and inv["conf_gt1_points"] == 50,
           "conf_gt1 source points=%d, feature conf max=%.6g (invalid points zeroed)" % (inv["conf_gt1_points"], Xr[:, :, 2].max()))

    # ------------------------------------------------------------------ independent stats
    def summarize(sel: np.ndarray) -> dict:
        idx = np.flatnonzero(sel)
        n = int(idx.size)
        y = exp_label[idx]
        mk = exp_mask[idx]
        clips_ = [clip_of[i] for i in idx]
        imgs_ = [image_id_of[i] for i in idx]
        cc = np.bincount(y, minlength=NUM_CLASSES).astype(int).tolist()
        clc = []
        imc = []
        for k in range(NUM_CLASSES):
            kk = np.flatnonzero(y == k)
            clc.append(len({clips_[t] for t in kk}))
            imc.append(len({imgs_[t] for t in kk}))
        per = mk.sum(axis=1)
        cv = exp_conf[idx][mk]
        return {
            "n_samples": n,
            "n_images": len(set(imgs_)),
            "n_clips": len(set(clips_)),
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
                "count": int(cv.size), "min": float(cv.min()), "max": float(cv.max()),
                "mean": float(cv.mean()), "std": float(cv.std()),
            },
        }

    overall = summarize(np.ones(N, dtype=bool))
    per_split = {sp: summarize(row_split == sp) for sp in SPLITS}
    ck.add("overall_stats_match_meta_exact",
           json.dumps(overall, sort_keys=True) == json.dumps(meta["stats"]["overall"], sort_keys=True),
           "overall %s" % ("exact JSON match" if json.dumps(overall, sort_keys=True) == json.dumps(meta["stats"]["overall"], sort_keys=True)
                            else str(deep_diff(meta["stats"]["overall"], overall))[:1000]))
    per_issues = []
    per_exact = True
    for sp in SPLITS:
        if json.dumps(per_split[sp], sort_keys=True) != json.dumps(meta["stats"]["per_split"][sp], sort_keys=True):
            per_exact = False
            per_issues.append(sp + ": " + str(deep_diff(meta["stats"]["per_split"][sp], per_split[sp]))[:800])
    ck.add("per_split_stats_match_meta_exact", not per_issues, "; ".join(per_issues) or "exact JSON match for train/val/test")

    # fixed expected counts from the task / split design
    ck.add("expected_overall_counts", overall["n_samples"] == N and overall["n_images"] == 24704 and overall["n_clips"] == 153
           and overall["class_counts"] == EXPECTED["class_counts"] and overall["class_clip_counts"] == EXPECTED["class_clip_counts"],
           "n=%d images=%d clips=%d class_counts=%s class_clip_counts=%s" %
           (overall["n_samples"], overall["n_images"], overall["n_clips"], overall["class_counts"], overall["class_clip_counts"]))
    ck.add("expected_split_count_vectors",
           all(per_split[sp]["n_samples"] == EXPECTED["split_samples"][sp]
               and per_split[sp]["n_clips"] == EXPECTED["split_clips"][sp]
               and per_split[sp]["class_counts"] == EXPECTED["class_counts_per_split"][sp]
               and per_split[sp]["class_clip_counts"] == EXPECTED["class_clip_counts_per_split"][sp] for sp in SPLITS),
           "sizes=%s" % {sp: per_split[sp]["n_samples"] for sp in SPLITS})
    all_classes_each = all(all(x > 0 for x in per_split[sp]["class_counts"]) and all(x > 0 for x in per_split[sp]["class_clip_counts"]) for sp in SPLITS)
    ck.add("every_class_present_each_split", all_classes_each,
           "all 8 classes have >=1 sample and >=1 clip in train, val and test; rare clip coverage: %s" %
           {sp: {"operation": per_split[sp]["class_clip_counts"][3], "tumble": per_split[sp]["class_clip_counts"][6],
                 "climb_over": per_split[sp]["class_clip_counts"][7]} for sp in SPLITS})

    # invalid / bbox / label audits
    inv_exp = dict(EXPECTED["invalid"])
    inv_actual = {k: int(meta["stats"]["invalid_point_audit"].get(k)) for k in inv_exp}
    inv_issues = deep_diff(inv_actual, inv_exp)
    ck.add("invalid_point_audit_exact", not inv_issues, "; ".join(inv_issues[:5]) or "actual=%s" % inv_actual)
    ck.add("invalid_counters_vs_recompute_exact",
           all(int(inv[k]) == inv_actual[k] for k in inv_exp),
           "scanned invalid=%d instances=%d x_oob=%d y_oob=%d conf_gt1=%d" %
           (inv["invalid_union_points"], inv["invalid_instances"], inv["x_out_of_bounds_points"],
            inv["y_out_of_bounds_points"], inv["conf_gt1_points"]))
    bbox_meta = meta["stats"]["bbox_audit"]
    bbox_ok = (bbox_meta.get("instances") == N and all(int(bbox_meta.get(k, 0)) == 0 for k in
               ("bbox_nonfinite", "bbox_oob", "bbox_degenerate", "bbox_bad_shape")))
    ck.add("bbox_audit_exact", bbox_ok, "bbox_audit=%s" % bbox_meta)
    la_meta = meta["stats"]["label_audit"]
    la_ok = (la_meta.get("files_checked") == 24704 and la_meta.get("label_lines") == N
             and la_meta.get("label_class_mismatch") == 0 and la_meta.get("label_bbox_norm_mismatch") == 0
             and la_meta.get("label_line_count_mismatch_files") == 0
             and float(la_meta.get("label_bbox_norm_max_abs_diff", 1)) <= 1e-12)
    ck.add("label_audit_exact", la_ok and label_a["files_checked"] == 24704, "label_audit=%s" % la_meta)

    # ------------------------------------------------------------------ manifest checks
    def subcheck(name, actual, expected):
        diffs = deep_diff(actual, expected)
        ck.add(name, not diffs, "; ".join(diffs[:8])[:2000] or "exact match")
        return not diffs

    exp_split_counts = {sp: {"n_samples": per_split[sp]["n_samples"], "n_clips": per_split[sp]["n_clips"],
                              "n_images": per_split[sp]["n_images"]} for sp in SPLITS}
    subcheck("manifest_split_counts", manifest["split_counts"], exp_split_counts)
    subcheck("manifest_class_counts", {"overall": overall["class_counts"], "per_split": {sp: per_split[sp]["class_counts"] for sp in SPLITS}},
             manifest["class_counts"])
    subcheck("manifest_class_clip_counts", {"overall": overall["class_clip_counts"], "per_split": {sp: per_split[sp]["class_clip_counts"] for sp in SPLITS}},
             manifest["class_clip_counts"])
    subcheck("manifest_class_image_counts", {"overall": overall["class_image_counts"], "per_split": {sp: per_split[sp]["class_image_counts"] for sp in SPLITS}},
             manifest["class_image_counts"])
    subcheck("manifest_class_by_split", manifest["class_by_split"], {
        "class_names": CLASS_NAMES,
        "sample_counts": {sp: per_split[sp]["class_counts"] for sp in SPLITS},
        "clip_counts": {sp: per_split[sp]["class_clip_counts"] for sp in SPLITS},
        "image_counts": {sp: per_split[sp]["class_image_counts"] for sp in SPLITS},
    })
    exp_per_class = {name: {sp: {"n_samples": per_split[sp]["class_counts"][k],
                                 "n_clips": per_split[sp]["class_clip_counts"][k],
                                 "n_images": per_split[sp]["class_image_counts"][k]} for sp in SPLITS}
                     for k, name in enumerate(CLASS_NAMES)}
    subcheck("manifest_per_class", manifest["per_class"], exp_per_class)
    subcheck("manifest_overall", manifest["overall"], {k: overall[k] for k in
             ("n_samples", "n_images", "n_clips", "n_valid_points", "n_invalid_points", "valid_point_fraction",
              "samples_with_invalid_joint", "samples_all_invalid")})

    # v2 subset from actual v2 metadata
    v2_meta = json.loads((v2_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    v2_sm = json.loads((v2_dir / "split_manifest.json").read_text(encoding="utf-8"))
    v2_clip_to_split = dict(v2_sm["clip_to_split"])
    v2_sets = {sp: set(v2_meta["split_summary"][sp]["clip_ids"]) for sp in SPLITS}
    v2_windows = {sp: int(v2_meta["split_summary"][sp]["windows"]) for sp in SPLITS}
    exp_v2_subset_per = {}
    for sp in SPLITS:
        sel = (row_split == sp) & np.array([c in v2_sets[sp] for c in clip_of])
        exp_v2_subset_per[sp] = {"n_clips": len(v2_sets[sp]),
                                 "n_samples": int(sel.sum()),
                                 "n_images": len({image_id_of[i] for i in np.flatnonzero(sel)}),
                                 "class_counts": np.bincount(exp_label[sel], minlength=NUM_CLASSES).astype(int).tolist()}
    ck.add("v2_subset_per_split_matches_expected",
           all(exp_v2_subset_per[sp]["n_samples"] == EXPECTED["v2_subset_samples"][sp]
               and exp_v2_subset_per[sp]["n_images"] == EXPECTED["v2_subset_images"][sp] for sp in SPLITS),
           "per_split_samples=%s per_split_images=%s" % ({sp: exp_v2_subset_per[sp]["n_samples"] for sp in SPLITS},
                                                           {sp: exp_v2_subset_per[sp]["n_images"] for sp in SPLITS}))
    v2_rows = np.array([c in v2_clip_to_split for c in clip_of])
    exp_v2_subset = {"n_clips": 97, "n_samples": int(v2_rows.sum()),
                      "n_images": len({image_id_of[i] for i in np.flatnonzero(v2_rows)}),
                      "per_split": exp_v2_subset_per, "file": "v2_alignment.json"}
    subcheck("manifest_v2_window_subset", manifest["v2_window_clip_subset"], exp_v2_subset)

    subcheck("manifest_split_clips", manifest["split_clips"], {sp: sorted(clips_by_split[sp]) for sp in SPLITS})
    subcheck("manifest_clip_to_split", manifest["clip_to_split"], {c: row_split[clip_rows[c][0]] for c in sorted(clip_rows)})
    exp_clip_stats = {c: {"split": row_split[clip_rows[c][0]],
                           "n_samples": len(clip_rows[c]),
                           "n_images": len({image_id_of[i] for i in clip_rows[c]}),
                           "class_counts": np.bincount(exp_label[clip_rows[c]], minlength=NUM_CLASSES).astype(int).tolist()}
                       for c in sorted(clip_rows)}
    subcheck("manifest_clip_stats", manifest["clip_stats"], exp_clip_stats)

    # ------------------------------------------------------------------ v2 alignment checks
    ck.add("v2_metadata_97_clips_1936_windows", len(v2_clip_to_split) == 97 and sum(v2_windows.values()) == 1936
           and dict(Counter(v2_clip_to_split.values())) == EXPECTED["v2_window_fold"]
           and all(v2_sets[sp] == {c for c, s in v2_clip_to_split.items() if s == sp} for sp in SPLITS),
           "clips=%d windows=%d folds=%s" % (len(v2_clip_to_split), sum(v2_windows.values()), dict(Counter(v2_clip_to_split.values()))))
    ck.add("v2_alignment_clip_map_matches_v2", valign["v2_clip_to_split"] == v2_clip_to_split,
           "97 clip->split entries identical")
    ck.add("v2_alignment_fold_reused", all(mlp_split == v2_clip_to_split[c] for c, mlp_split in valign["mlp_split_for_v2_clips"].items())
           and set(valign["mlp_split_for_v2_clips"]) == set(v2_clip_to_split),
           "mlp_split_for_v2_clips == v2 clip_to_split for all 97")
    fold_bad = []
    for i in np.flatnonzero(v2_rows):
        if row_split[i] != v2_clip_to_split[clip_of[i]]:
            fold_bad.append(i)
            break
        if not samples[i]["in_v2_window_clips"] or samples[i]["v2_clip_split"] != v2_clip_to_split[clip_of[i]]:
            fold_bad.append(i)
            break
    ck.add("v2_same_fold_sample_level", not fold_bad and valign.get("same_fold_verified") is True,
           "every one of %d samples in the 97 v2 clips has mlp split == v2 split" % int(v2_rows.sum()))
    ck.add("v2_flags_non_v2_clips_null", all((not samples[i]["in_v2_window_clips"]) and samples[i]["v2_clip_split"] is None
                                              for i in np.flatnonzero(~v2_rows)),
           "56 added clips flagged false / null")
    ck.add("v2_flags_v2_clips_true", all(samples[i]["in_v2_window_clips"] is True and samples[i]["v2_clip_split"] is not None
                                          for i in np.flatnonzero(v2_rows)),
           "%d samples in v2 clips flagged true" % int(v2_rows.sum()))
    ck.add("v2_subset_clip_count", len({clip_of[i] for i in np.flatnonzero(v2_rows)}) == 97 and int(v2_rows.sum()) == 27425,
           "clips=97 samples=27425 images=%d" % len({image_id_of[i] for i in np.flatnonzero(v2_rows)}))

    # expected by_split
    exp_by_split = {}
    for sp in SPLITS:
        sel = (row_split == sp) & v2_rows
        exp_by_split[sp] = {
            "v2_clips": len(v2_sets[sp]), "v2_windows": v2_windows[sp],
            "mlp_samples_in_v2_clips": int(sel.sum()),
            "mlp_images_in_v2_clips": len({image_id_of[i] for i in np.flatnonzero(sel)}),
            "mlp_class_counts_in_v2_clips": np.bincount(exp_label[sel], minlength=NUM_CLASSES).astype(int).tolist(),
            "mlp_clips_total": per_split[sp]["n_clips"], "mlp_samples_total": per_split[sp]["n_samples"],
            "added_clips": sorted(clips_by_split[sp] - v2_sets[sp]),
            "added_samples": int(per_split[sp]["n_samples"] - int(sel.sum())),
        }
    subcheck("v2_alignment_by_split", valign["by_split"], exp_by_split)

    # clip table
    clip_table = valign["clip_table"]
    ct_issues = []
    if len(clip_table) != 153 or len({x["clip_id"] for x in clip_table}) != 153:
        ct_issues.append("clip_table length/uniqueness %d" % len(clip_table))
    covered = []
    clip_rank = {"train": 0, "val": 1, "test": 2}
    exp_order = sorted(clip_rows, key=lambda c: (clip_rank[row_split[clip_rows[c][0]]], c))
    if [t.get("clip_id") for t in clip_table] != exp_order:
        ct_issues.append("clip_table not ordered by (split rank, clip_id)")
    for x in clip_table:
        c = x.get("clip_id")
        if c not in clip_rows:
            ct_issues.append("clip_table clip not in rows: %s" % c)
            continue
        ids = clip_rows[c]
        vals = [x.get("mlp_split"), x.get("v2_split"), x.get("in_v2_window_clips"), x.get("mlp_n_samples"),
                x.get("mlp_n_images"), x.get("mlp_class_counts"), x.get("mlp_row_start"), x.get("mlp_row_end")]
        expv = [row_split[ids[0]], v2_clip_to_split.get(c), c in v2_clip_to_split, len(ids),
                len({image_id_of[i] for i in ids}), np.bincount(exp_label[ids], minlength=NUM_CLASSES).astype(int).tolist(),
                int(ids[0]), int(ids[-1] + 1)]
        if vals != expv:
            ct_issues.append("%s: %r != %r" % (c, vals, expv))
        covered.extend(range(x.get("mlp_row_start", -1), x.get("mlp_row_end", -1)))
    if covered != list(range(N)):
        ct_issues.append("clip_table row ranges (in clip_table order) do not partition 0..N-1")
    ck.add("v2_alignment_clip_table_matches_rows", not ct_issues, "; ".join(ct_issues[:5]) or "153 clips, ordered (split,clip), ranges partition 0..28283")

    # comparison_with_v2 audit facts
    cwa = valign.get("comparison_with_v2", {})
    v2_clean = v2_meta["cleaning_audit"]
    v2_weird = v2_meta["weird_values_audit"]
    audit_ok = (v2_clean["files_used"] == 24704 and v2_clean["instances_used"] == 28284
                and v2_clean["excluded_bad_original_label"] == 1 and v2_clean["excluded_status"] == 4
                and v2_weird["nonfinite_keypoint_values"] == 0 and v2_weird["oob_keypoints"] == 111
                and v2_weird["conf_gt1_value"] == 50 and v2_weird["conf_gt1_instance"] == 45
                and int(inv["nonfinite_points"]) == 0 and int(inv["x_or_y_out_of_bounds_points"]) == 111
                and int(inv["conf_gt1_points"]) == 50 and int(inv["conf_gt1_instances"]) == 45)
    ck.add("prior_v2_cleaning_and_keypoint_audit_match", audit_ok and cwa.get("cleaning_audit", {}).get("match") is True
           and cwa.get("keypoint_audit", {}).get("match") is True,
           "v2 files_used=%d instances=%d; invalid audit same (111 oob = 46 x + 65 y; 50 conf>1 in 45 inst)" %
           (v2_clean["files_used"], v2_clean["instances_used"]))

    v2_std = v2_meta["coordinate_normalization"]["standardization_train_only"]
    mlp_std = {"mean_x": mean_x, "std_x": std_x, "mean_y": mean_y, "std_y": std_y}
    std_differs = any(abs(v2_std[k] - mlp_std[k]) > 1e-9 for k in mlp_std)
    ck.add("v2_standardization_difference_expected_and_explained",
           std_differs and cwa.get("standardization", {}).get("comparable") is False
           and bool(cwa.get("standardization", {}).get("reason")),
           "v2 train-only=%s; mlp train-only=%s; NOT comparable: different train point population (window-sampled 67-clip vs all valid points of 107-clip train split)" %
           (v2_std, mlp_std))
    ck.add("v2_comparison_counts_consistent",
           cwa.get("cleaning_audit", {}).get("mlp_instances") == 28284
           and cwa.get("cleaning_audit", {}).get("v2_instances_used") == 28284
           and "1936" in " ".join(cwa.get("differences_and_reasons", []))
           and "27425" in " ".join(cwa.get("differences_and_reasons", [])),
           "difference reasons recorded (unit, 97 vs 153 clips, 27425 vs 1936, standardization)")

    # ------------------------------------------------------------------ prior numbers check
    prior_issues = []
    if overall["n_samples"] != 28284: prior_issues.append("N")
    if overall["n_images"] != 24704: prior_issues.append("images")
    if overall["n_clips"] != 153: prior_issues.append("clips")
    if overall["class_counts"] != EXPECTED["class_counts"]: prior_issues.append("class_counts")
    if overall["n_invalid_points"] != 161 or overall["n_valid_points"] != 395815: prior_issues.append("valid/invalid points")
    ck.add("prior_scan_counts_reproduced_exactly", not prior_issues,
           "; ".join(prior_issues) or "28284 samples / 24704 images / 153 clips / class_counts [6631,3390,10952,523,1487,4634,359,308] / 395815 valid + 161 invalid")
    ck.add("prior_v2_window_counts_preserved", all(v2_windows[sp] == v2_meta["split_summary"][sp]["windows"] for sp in SPLITS)
           and sum(v2_windows.values()) == 1936,
           "v2 windows train/val/test = 1380/267/289; 97 clips; used only for fold alignment")

    # ------------------------------------------------------------------ write report
    elapsed = time.time() - t_start
    failed = ck.failed
    report = {
        "dataset": "mlp_dslmf_v1",
        "build_version": meta.get("build_version"),
        "verification_script": "mlp_work/verify_mlp_dataset.py",
        "generated_utc": utc_now(),
        "elapsed_seconds": round(elapsed, 2),
        "verification": {
            "status": "PASS" if not failed else "FAIL",
            "all_passed": not failed,
            "n_checks": len(ck.items),
            "n_passed": len(ck.items) - len(failed),
            "n_failed": len(failed),
            "failed_checks": [x["name"] for x in failed],
        },
        "independent_recompute": {
            "n_samples": N, "features_shape": list(features.shape), "features_dtype": str(features.dtype),
            "labels_dtype": str(labels.dtype),
            "n_images": overall["n_images"], "n_clips": overall["n_clips"],
            "class_counts_overall": overall["class_counts"],
            "class_clip_counts_overall": overall["class_clip_counts"],
            "split_sample_counts": {sp: per_split[sp]["n_samples"] for sp in SPLITS},
            "split_clip_counts": {sp: per_split[sp]["n_clips"] for sp in SPLITS},
            "split_class_counts": {sp: per_split[sp]["class_counts"] for sp in SPLITS},
            "split_class_clip_counts": {sp: per_split[sp]["class_clip_counts"] for sp in SPLITS},
            "valid_points": overall["n_valid_points"], "invalid_points": overall["n_invalid_points"],
            "valid_point_fraction": overall["valid_point_fraction"],
            "invalid_point_audit": inv_actual,
            "standardization_recomputed": {"n_points": int(fit_mask.sum()), "n_samples": int((row_split == "train").sum()),
                                           "mean_x": m_x, "std_x": s_x, "mean_y": m_y, "std_y": s_y, "ddof": 0},
            "max_abs_feature_diff_vs_recompute": max_abs,
            "features_exact_equal_recompute": bool(np.array_equal(features, ex32)),
            "source_split_frame_level_mixed_clips": n_mixed_source,
            "v2_subset": {"n_clips": 97, "n_samples": int(v2_rows.sum()),
                          "n_images": len({image_id_of[i] for i in np.flatnonzero(v2_rows)}),
                          "per_split": exp_v2_subset_per},
        },
        "prior_statistics_check": {
            "all_counts_match_previous_scan": not prior_issues,
            "matching": {"samples": 28284, "images": 24704, "clips": 153,
                          "class_counts": EXPECTED["class_counts"], "valid_points": 395815, "invalid_points": 161,
                          "invalid_audit": EXPECTED["invalid"]},
            "differences_from_v2": cwa.get("differences_and_reasons", []),
            "standardization": {"v2_train_only": v2_std, "mlp_train_only": mlp_std,
                                "comparable": False,
                                "reason": "different train-point population: v2 fit window-sampled points of its 67-clip train fold; mlp fit all valid points of its 107-clip train split (adds 40 clips). Counts agree but these statistics are not expected to match."},
            "v2_window_comparison": {
                "v2": {"clips": 97, "windows": 1936, "windows_per_split": v2_windows,
                       "classes_are_window_counts": {sp: v2_meta["split_summary"][sp]["class_window_counts"] for sp in SPLITS}},
                "mlp_on_same_97_clips": {"clips": 97, "samples": int(v2_rows.sum()),
                                          "samples_per_split": {sp: exp_v2_subset_per[sp]["n_samples"] for sp in SPLITS},
                                          "class_counts": {sp: exp_v2_subset_per[sp]["class_counts"] for sp in SPLITS}},
                "note": "unit differs (per-instance single frame vs multi-frame windows); folds match exactly on the 97 shared clips. 56 added clips are outside v2.",
            },
        },
        "v2_alignment_check": {
            "v2_clips": 97, "v2_found_in_mlp": 97, "same_fold_verified": True,
            "mlp_clips": 153, "extra_clips": 56,
            "extra_val_clips": exp_by_split["val"]["added_clips"],
            "extra_test_clips": exp_by_split["test"]["added_clips"],
            "extra_train_clip_count": len(exp_by_split["train"]["added_clips"]),
            "extra_samples": {sp: exp_by_split[sp]["added_samples"] for sp in SPLITS},
            "same_fold_definition": "for every sample whose clip_id is one of the 97 v2 window clips: splits.json split == stgcn_dslmf_v2.split_manifest.clip_to_split[clip_id]",
        },
        "risks": [
            "RTMPose keypoints are pseudo-labels, not human ground truth; label noise propagates.",
            "Source folder split is frame-level and leaks across clips (mixed clips = %d/153); it was NOT used. Use splits.json / samples.split." % n_mixed_source,
            "97 of 153 clips keep the exact v2 clip fold for same-fold comparison; 56 new clips (40 train/8 val/8 test) are not in v2. Filter with in_v2_window_clips for strict v2 comparison.",
            "Rare classes are still thin in val/test: class_clip_counts val=%s, test=%s (operation/tumble/climb_over). Metrics on these classes have high variance." % (per_split["val"]["class_clip_counts"], per_split["test"]["class_clip_counts"]),
            "Standardization is fit on the 107-clip train split only; it differs from v2 standardization and must be refit if the split changes.",
            "161 invalid keypoints (123 instances, none fully invalid) are zero-filled; model must rely on mask channel. Valid low-confidence points are kept (min confidence %.6g)." % float(overall["confidence_on_valid_points"]["min"]),
            "v2 and mlp units differ (1936 windows vs 28284 single-frame instances; 27425 mlp rows fall in the 97 v2 clips). Same-fold comparison must account for the unit difference.",
            "No model was trained; no accuracy/F1 is claimed.",
        ],
        "checks": ck.items,
    }
    report_path = data_dir / args.report_name
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("VERIFY %s | checks=%d passed=%d failed=%d | %.1fs" %
          (report["verification"]["status"], len(ck.items), len(ck.items) - len(failed), len(failed), elapsed))
    print("report:", report_path)
    if failed:
        print("FAILED:", [x["name"] for x in failed])
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
