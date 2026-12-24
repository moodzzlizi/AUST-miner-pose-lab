#!/usr/bin/env python
"""v2-audit: replay the v2 tracker (prepare_data.py, T=8 STRIDE=4) for the 97 v2 clips.

Purpose: STGCN windows do not store which skeleton person they came from. Replaying the
deterministic tracker gives window_id -> (clip, frame, instance_index) for rendering the
skeleton overlay and for link-level geometry features. Read-only: no source files change.
"""
from __future__ import annotations
import json, math, re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(r"D:\kuangshan")
SK = ROOT / "rtmpose_skeleton" / "rtmpose_skeleton"
FOLDS = ROOT / "stgcn_work" / "tuning_v3" / "folds"
OUT = ROOT / "research_v2" / "error_audit"

V = 14; T = 8; STRIDE = 4
IOU_THRESHOLD = 0.3; AMBIGUITY_MARGIN = 0.05; POSE_WEIGHT = 0.10; TRACK_POSE_CONF = 0.3


def parse_stem(stem: str):
    m = re.fullmatch(r"(p|zt)(\d+)-(\d+)", stem)
    if m:
        return m.group(1) + m.group(2), int(m.group(3))
    if stem.isdigit():
        return "numeric", int(stem)
    raise ValueError("bad stem " + stem)


def iou_matrix(p, c):
    x1 = np.maximum(p[:, None, 0], c[None, :, 0]); y1 = np.maximum(p[:, None, 1], c[None, :, 1])
    x2 = np.minimum(p[:, None, 2], c[None, :, 2]); y2 = np.minimum(p[:, None, 3], c[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ap = np.clip(p[:, 2] - p[:, 0], 0, None) * np.clip(p[:, 3] - p[:, 1], 0, None)
    ac = np.clip(c[:, 2] - c[:, 0], 0, None) * np.clip(c[:, 3] - c[:, 1], 0, None)
    return inter / np.maximum(ap[:, None] + ac[None, :] - inter, 1e-9)


def pose_distance(a, b):
    both = ((a["mask"] > 0.5) & (b["mask"] > 0.5) & (a["conf"] >= TRACK_POSE_CONF) & (b["conf"] >= TRACK_POSE_CONF))
    if int(both.sum()) < 2:
        return 1.0
    delta = a["xy"][both] - b["xy"][both]
    return float(np.clip(np.linalg.norm(delta, axis=1).mean(), 0.0, 2.0))


def load_canonical_metadata():
    per_fold = []
    for f in range(3):
        mm = [json.loads(l) for l in (FOLDS / f"fold{f}" / "windows_metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        per_fold.append({m["window_id"]: m for m in mm})
    base = per_fold[0]
    for f in (1, 2):
        assert set(per_fold[f]) == set(base)
        for wid in base:
            a, b = base[wid], per_fold[f][wid]
            for k in ("clip_id", "track_id", "frame_ids", "center_frame_id", "start_index", "label"):
                assert a[k] == b[k], (wid, k)
    return base


def main():
    meta = load_canonical_metadata()
    clips_needed = sorted(set(m["clip_id"] for m in meta.values()))
    print("canonical windows", len(meta), "clips", len(clips_needed))
    print("clips sample", clips_needed[:8], clips_needed[-5:])
    clip_set = set(clips_needed)

    frames_by_clip = defaultdict(list)
    n_files = 0; n_used = 0; n_inst = 0
    for split in ("train", "val"):
        for jp in sorted((SK / split).glob("*.json")):
            n_files += 1
            try:
                clip, frame = parse_stem(jp.stem)
            except ValueError:
                continue
            if clip not in clip_set:
                continue
            d = json.loads(jp.read_text(encoding="utf-8"))
            if d.get("status") != "success" or d.get("invalid_label_lines"):
                continue
            if d.get("keypoint_count") != V:
                continue
            W = int(d.get("image_width") or 0); H = int(d.get("image_height") or 0)
            if W <= 0 or H <= 0:
                continue
            insts_raw = d.get("instances") or []
            recs = []
            for oi, inst in enumerate(insts_raw):
                raw = np.asarray(inst["bbox_xyxy"], dtype=np.float32)
                if raw.shape != (4,) or not np.isfinite(raw).all():
                    continue
                bx1, by1, bx2, by2 = raw.tolist()
                bx1 = float(np.clip(bx1, 0, W)); bx2 = float(np.clip(bx2, 0, W))
                by1 = float(np.clip(by1, 0, H)); by2 = float(np.clip(by2, 0, H))
                if bx2 <= bx1 or by2 <= by1:
                    continue
                kp = np.asarray(inst["keypoints"], dtype=np.float32)
                if kp.shape != (V, 3):
                    continue
                conf0 = kp[:, 2].copy()
                finite_kp = np.isfinite(kp).all(axis=1)
                finite_xy = np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1])
                finite_conf = np.isfinite(conf0)
                inb = finite_xy & (kp[:, 0] >= 0) & (kp[:, 0] < W) & (kp[:, 1] >= 0) & (kp[:, 1] < H)
                mask = inb & finite_conf & (conf0 >= 0.0) & (conf0 <= 1.0)
                conf = np.zeros((V,), dtype=np.float32); conf[mask] = conf0[mask]
                bw = bx2 - bx1; bh = by2 - by1
                cx = (bx1 + bx2) / 2.0; cy = (by1 + by2) / 2.0
                scale = math.sqrt(max(bw * bh, 1.0))
                xy = np.zeros((V, 2), dtype=np.float32)
                if mask.any():
                    xy[mask, 0] = (kp[mask, 0] - cx) / scale
                    xy[mask, 1] = (kp[mask, 1] - cy) / scale
                lab = inst.get("behavior_id")
                if lab is None:
                    raise RuntimeError("no behavior_id in json " + str(jp))
                recs.append({"xy": xy, "conf": conf, "mask": mask.astype(np.float32),
                             "bbox": np.array([bx1, by1, bx2, by2], dtype=np.float32),
                             "label": int(lab), "mean_conf": float(conf[mask].mean()) if mask.any() else 0.0,
                             "valid_count": int(mask.sum()), "orig_index": oi,
                             "person_index": inst.get("person_index"),
                             "image_w": W, "image_h": H})
            if not recs:
                continue
            frames_by_clip[clip].append({"frame": frame, "stem": jp.stem, "split": split, "instances": recs})
            n_used += 1; n_inst += len(recs)
    print(f"json files scanned={n_files} used={n_used} instances={n_inst} clips_with_frames={len(frames_by_clip)}")

    for c in frames_by_clip:
        frames_by_clip[c].sort(key=lambda r: r["frame"])
        fs = [r["frame"] for r in frames_by_clip[c]]
        assert len(fs) == len(set(fs))

    # --- replay tracker (same code path as prepare_data.py lines 253-302) ---
    tracks = []
    for clip_id in sorted(frames_by_clip):
        seq = frames_by_clip[clip_id]
        prev_rows = None
        next_tid = 0
        clip_tracks = []
        for rec in seq:
            cur = rec["instances"]
            cur_boxes = np.stack([x["bbox"] for x in cur])
            assigned = [None] * len(cur)
            if prev_rows is not None and len(prev_rows) > 0:
                prev_boxes = np.stack([p["inst"]["bbox"] for p in prev_rows])
                iou = iou_matrix(prev_boxes, cur_boxes)
                C = np.full(iou.shape, 1e6, dtype=np.float32)
                for i, p in enumerate(prev_rows):
                    for j, q in enumerate(cur):
                        if iou[i, j] >= IOU_THRESHOLD:
                            C[i, j] = 1.0 - float(iou[i, j]) + POSE_WEIGHT * pose_distance(p["inst"], q)
                if (C < 1e5).any():
                    ri, ci = linear_sum_assignment(C)
                    for i, j in zip(ri.tolist(), ci.tolist()):
                        if C[i, j] >= 1e5:
                            continue
                        row_alt = np.min(np.delete(C[i], j)) if C.shape[1] > 1 else 1e6
                        col_alt = np.min(np.delete(C[:, j], i)) if C.shape[0] > 1 else 1e6
                        if min(row_alt, col_alt) - C[i, j] < AMBIGUITY_MARGIN:
                            continue
                        assigned[j] = prev_rows[i]["id"]
            for j, inst in enumerate(cur):
                if assigned[j] is None:
                    tid = f"{clip_id}#t{next_tid:04d}"
                    next_tid += 1
                    assigned[j] = tid
                    clip_tracks.append({"track_id": tid, "clip_id": clip_id, "frames": [], "stems": [], "splits": [], "instances": []})
                t = next(x for x in reversed(clip_tracks) if x["track_id"] == assigned[j])
                t["frames"].append(rec["frame"]); t["stems"].append(rec["stem"]); t["splits"].append(rec["split"])
                t["instances"].append(inst)
            prev_rows = [{"id": assigned[j], "inst": cur[j]} for j in range(len(cur))]
        tracks.extend(clip_tracks)

    # --- windows ---
    wmap = {}
    for t in tracks:
        L = len(t["frames"])
        if L < T:
            continue
        for start in range(0, L - T + 1, STRIDE):
            sl = slice(start, start + T)
            frames = t["frames"][sl]
            gaps = np.diff(frames)
            if not (gaps == 1).all():
                continue
            labels = [x["label"] for x in t["instances"][sl]]
            if any(x != labels[0] for x in labels):
                continue
            lab = int(labels[0])
            conf = np.stack([x["conf"] for x in t["instances"][sl]])
            mask = np.stack([x["mask"] for x in t["instances"][sl]])
            valid_ratio = float(mask.mean())
            if valid_ratio <= 0:
                continue
            wid = f"{t['track_id']}__f{frames[0]}-{frames[-1]}"
            cidx = T // 2
            cin = t["instances"][sl][cidx]
            wmap[wid] = {
                "window_id": wid, "clip_id": t["clip_id"], "track_id": t["track_id"],
                "start_index": start, "frames": [int(x) for x in frames],
                "center_frame_id": int(frames[cidx]), "label": lab,
                "mean_conf": float(conf[mask > 0.5].mean()) if mask.any() else 0.0,
                "valid_ratio": valid_ratio, "track_len": L,
                "center_stem": t["stems"][sl][cidx], "center_split": t["splits"][sl][cidx],
                "center_orig_index": int(cin["orig_index"]), "center_person_index": cin["person_index"],
                "bbox_xyxy": [float(v) for v in cin["bbox"]], "image_w": int(cin["image_w"]), "image_h": int(cin["image_h"]),
                "center_mean_conf": cin["mean_conf"], "center_valid_count": cin["valid_count"],
            }
    print("replayed windows", len(wmap), "metadata windows", len(meta))
    assert set(wmap) == set(meta), ("window set mismatch", len(set(wmap) - set(meta)), len(set(meta) - set(wmap)))
    bad = 0
    for wid, w in wmap.items():
        m = meta[wid]
        ok = (w["clip_id"] == m["clip_id"] and w["track_id"] == m["track_id"] and w["frames"] == m["frame_ids"]
              and w["center_frame_id"] == m["center_frame_id"] and w["start_index"] == m["start_index"]
              and w["label"] == m["label"] and abs(w["mean_conf"] - m["mean_conf"]) < 1e-5
              and abs(w["valid_ratio"] - m["valid_ratio"]) < 1e-6)
        if not ok:
            bad += 1
            if bad <= 5: print("MISMATCH", wid, w["mean_conf"], m["mean_conf"], w["valid_ratio"], m["valid_ratio"])
    print("metadata mismatches:", bad)
    assert bad == 0, "replay does not reproduce metadata"

    # --- save mapping + geometry ---
    out_map = OUT / "window_instance_map.jsonl"
    with open(out_map, "w", encoding="utf-8") as f:
        for wid in sorted(wmap):
            f.write(json.dumps(wmap[wid], ensure_ascii=False) + "\n")
    import csv
    cols = ["window_id", "clip_id", "track_id", "center_frame_id", "center_stem", "center_split",
            "center_orig_index", "center_person_index", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
            "bbox_w", "bbox_h", "bbox_area", "bbox_area_frac", "bbox_aspect", "image_w", "image_h",
            "center_mean_conf", "center_valid_count", "track_len"]
    with open(OUT / "stgcn_window_geometry.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for wid in sorted(wmap):
            r = wmap[wid]; x1, y1, x2, y2 = r["bbox_xyxy"]
            bw = x2 - x1; bh = y2 - y1
            w.writerow({"window_id": wid, "clip_id": r["clip_id"], "track_id": r["track_id"],
                        "center_frame_id": r["center_frame_id"], "center_stem": r["center_stem"],
                        "center_split": r["center_split"], "center_orig_index": r["center_orig_index"],
                        "center_person_index": r["center_person_index"], "bbox_x1": round(x1, 2), "bbox_y1": round(y1, 2),
                        "bbox_x2": round(x2, 2), "bbox_y2": round(y2, 2), "bbox_w": round(bw, 2), "bbox_h": round(bh, 2),
                        "bbox_area": round(bw * bh, 1), "bbox_area_frac": round(bw * bh / (r["image_w"] * r["image_h"]), 6),
                        "bbox_aspect": round(bw / bh, 3), "image_w": r["image_w"], "image_h": r["image_h"],
                        "center_mean_conf": round(r["center_mean_conf"], 6), "center_valid_count": r["center_valid_count"],
                        "track_len": r["track_len"]})
    print("wrote", out_map, "and stgcn_window_geometry.csv")


if __name__ == "__main__":
    main()