#!/usr/bin/env python
"""v2-audit: enrich each STGCN OOF window with skeleton-quality, geometry and motion features.

Read-only over the frozen fold arrays and center-frame skeleton JSON. Output:
  stgcn_window_quality_features.csv   (window_id-keyed, independent of a seed)
"""
from __future__ import annotations
import csv, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\kuangshan")
FOLDS = ROOT / "stgcn_work" / "tuning_v3" / "folds"
SK = ROOT / "rtmpose_skeleton" / "rtmpose_skeleton"
OUT = ROOT / "research_v2" / "error_audit"

V = 14; T = 8


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def main():
    meta = [json.loads(l) for l in (FOLDS / "fold0" / "windows_metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_global = {m["global_index"]: m for m in meta}
    assert len(by_global) == 1936
    geom = {r["window_id"]: r for r in csv.DictReader(open(OUT / "stgcn_window_geometry.csv", encoding="utf-8"))}
    assert len(geom) == 1936
    pred = {}
    for r in csv.DictReader(open(OUT / "stgcn_oof_seed42_predictions.csv", encoding="utf-8")):
        pred[(int(r["fold"]), r["window_id"])] = r
    assert len(pred) == 1936

    # --- fold arrays: motion + center geometry from standardized 8-frame skeleton ---
    xfeat = {}
    align_err = 0.0
    for fold in range(3):
        fi = json.loads((FOLDS / f"fold{fold}" / "fold_info.json").read_text(encoding="utf-8"))
        x = np.load(FOLDS / f"fold{fold}" / "val_data.npy", mmap_mode="r")
        val_idx = list(fi["val_window_indices"])
        assert x.shape[0] == len(val_idx), (x.shape, len(val_idx))
        assert x.shape[1:] == (4, T, V, 1), x.shape
        for i, gi in enumerate(val_idx):
            w = by_global[gi]
            wid = w["window_id"]
            arr = np.asarray(x[i], dtype=np.float32)[:, :, :, 0]  # (4,T,V)
            xy = arr[:2].transpose(1, 2, 0)  # (T,V,2)
            conf = arr[2]; mask = arr[3] > 0.5
            assert abs(float(arr[2][4][mask[4]].mean()) - float(pred[(fold, wid)]["center_mean_conf"])) < 2e-5
            align_err = max(align_err, abs(float(arr[2][4][mask[4]].mean()) - float(pred[(fold, wid)]["center_mean_conf"])))

            # frame-to-frame joint displacement (only where valid in both frames)
            d = np.sqrt(((xy[1:] - xy[:-1]) ** 2).sum(-1))  # (7,V)
            both = mask[1:] & mask[:-1]
            dd = d[both]
            mean_disp = float(dd.mean()) if dd.size else float("nan")
            p95_disp = float(np.percentile(dd, 95)) if dd.size else float("nan")
            max_disp = float(dd.max()) if dd.size else float("nan")
            # body-centroid trajectory (mean of valid joints per frame)
            cs = []
            for t in range(T):
                if mask[t].any(): cs.append(xy[t][mask[t]].mean(0))
                else: cs.append(np.array([np.nan, np.nan], dtype=np.float32))
            cs = np.stack(cs)
            cdisp = np.sqrt(((cs[1:] - cs[:-1]) ** 2).sum(-1))
            mean_body_disp = float(np.nanmean(cdisp)) if np.isfinite(cdisp).any() else float("nan")
            body_span = float(np.linalg.norm(cs[-1] - cs[0])) if np.isfinite(cs[[0, -1]]).all() else float("nan")
            # torso angle at center frame: hip-mid -> shoulder-mid vector vs vertical
            need = [0, 1, 6, 7]
            if mask[4][need].all():
                sm = (xy[4, 0] + xy[4, 1]) / 2.0
                hm = (xy[4, 6] + xy[4, 7]) / 2.0
                tv = sm - hm
                torso_angle = float(np.degrees(np.arctan2(tv[0], -tv[1])))
                torso_len = float(np.linalg.norm(tv))
            else:
                torso_angle = float("nan"); torso_len = float("nan")
            # shoulder line tilt and arm extension cues
            if mask[4][[0, 1]].all():
                sh = xy[4, 0] - xy[4, 1]
                shoulder_tilt = float(np.degrees(np.arctan2(sh[1], sh[0])))
            else:
                shoulder_tilt = float("nan")
            # wrist-to-hip vertical relation: lower value = wrist near/under hip
            wr = []
            for j in (4, 5):
                if mask[4, j]: wr.append(float(xy[4, j, 1]))
            wr_mean_y = float(np.mean(wr)) if wr else float("nan")
            xfeat[wid] = dict(mean_disp=mean_disp, p95_disp=p95_disp, max_disp=max_disp,
                              mean_body_disp=mean_body_disp, body_span=body_span,
                              torso_angle_deg=torso_angle, torso_len=torso_len,
                              shoulder_tilt_deg=shoulder_tilt, wrist_mean_y=wr_mean_y,
                              center_conf_foldarr=float(arr[2][4][mask[4]].mean()),
                              center_valid_foldarr=int(mask[4].sum()))
    print("fold-array alignment max abs diff (center mean conf):", align_err)
    assert align_err < 2e-5

    # --- center-frame JSON: how many people / overlapping other instances ---
    for wid, g in geom.items():
        jp = SK / g["center_split"] / (g["center_stem"] + ".json")
        d = json.loads(jp.read_text(encoding="utf-8"))
        insts = d.get("instances") or []
        oi = int(g["center_orig_index"])
        tb = [float(g["bbox_x1"]), float(g["bbox_y1"]), float(g["bbox_x2"]), float(g["bbox_y2"])]
        ious = []
        for j, inst in enumerate(insts):
            if j == oi: continue
            bb = inst.get("bbox_xyxy")
            if bb is None: continue
            ious.append(iou(tb, [float(v) for v in bb]))
        ious.sort(reverse=True)
        xfeat[wid]["n_instances_center"] = len(insts)
        xfeat[wid]["max_iou_other"] = round(ious[0], 4) if ious else 0.0
        xfeat[wid]["n_other_iou_gt_01"] = int(sum(1 for v in ious if v > 0.1))
        xfeat[wid]["n_other_iou_gt_03"] = int(sum(1 for v in ious if v > 0.3))

    for wid in xfeat:
        xfeat[wid]["window_id"] = wid
    cols = ["window_id", "n_instances_center", "max_iou_other", "n_other_iou_gt_01", "n_other_iou_gt_03",
            "mean_disp", "p95_disp", "max_disp", "mean_body_disp", "body_span",
            "torso_angle_deg", "torso_len", "shoulder_tilt_deg", "wrist_mean_y",
            "center_conf_foldarr", "center_valid_foldarr"]
    with open(OUT / "stgcn_window_quality_features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for wid in sorted(xfeat):
            r = xfeat[wid]
            w.writerow({k: (round(float(r[k]), 6) if isinstance(r[k], (float, np.floating)) else r[k]) for k in cols})
    print("wrote stgcn_window_quality_features.csv", len(xfeat))
    print("n_instances_center hist:", defaultdict(int, {}))


if __name__ == "__main__":
    main()