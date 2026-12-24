#!/usr/bin/env python
"""Build an audited, clip-level leak-free ST-GCN window dataset from RTMPose JSON.

Outputs to data/stgcn_dslmf_v2 by default. Source data are read-only.

v2 follows the teammate RTMPose-M-Skeleton-v1.0 document: T=8, stride=4,
strict consecutive frames, all frames of a window share one label, and valid_mask
is based on finite/in-bounds/confidence-range validity (not a confidence cutoff).
"""
from __future__ import annotations
import argparse, json, pickle, re, math, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(r'D:\kuangshan')
SKELETON_ROOT = ROOT / 'rtmpose_skeleton' / 'rtmpose_skeleton'
YOLO_ROOT = ROOT / 'miner_behavior _data2023_yolo'
DEFAULT_OUT = ROOT / 'data' / 'stgcn_dslmf_v2'
REC_DIR = ROOT / 'research_v2' / 'data_recovery'
CAND_DIR = REC_DIR / 'candidate_windows'

CLASS_NAMES = ['walking','sitting','standing','operation','stoop','lean_against','tumble','climb_over']
KEYPOINT_NAMES = ['left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist',
                  'left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle','top_head','neck']
# Teammate document RTMPose-M-Skeleton-v1.0: 14 recommended links (neck=13 root).
# This is deliberately different from the official CrowdPose dataset's 15-link list.
SKELETON_EDGES = [(13,12),(13,0),(0,2),(2,4),(13,1),(1,3),(3,5),(0,6),(6,7),(7,1),(6,8),(8,10),(7,9),(9,11)]
V = 14
T = 8
STRIDE = 4
# Confidence is NOT thresholded for valid_mask. 0.3 is only used to choose reliable points
# for the non-authoritative track-matching pose distance; it is never a training mask.
TRACK_POSE_CONF = 0.3
IOU_THRESHOLD = 0.3
AMBIGUITY_MARGIN = 0.05
POSE_WEIGHT = 0.10


def parse_stem(stem: str) -> tuple[str, int]:
    m = re.fullmatch(r'(p|zt)(\d+)-(\d+)', stem)
    if m:
        return m.group(1) + m.group(2), int(m.group(3))
    if stem.isdigit():
        return 'numeric', int(stem)
    raise ValueError('Unrecognized filename pattern: ' + stem)


def iou_matrix(prev_boxes: np.ndarray, cur_boxes: np.ndarray) -> np.ndarray:
    if len(prev_boxes) == 0 or len(cur_boxes) == 0:
        return np.zeros((len(prev_boxes), len(cur_boxes)), dtype=np.float32)
    p, c = prev_boxes, cur_boxes
    x1 = np.maximum(p[:, None, 0], c[None, :, 0])
    y1 = np.maximum(p[:, None, 1], c[None, :, 1])
    x2 = np.minimum(p[:, None, 2], c[None, :, 2])
    y2 = np.minimum(p[:, None, 3], c[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ap = np.clip(p[:, 2] - p[:, 0], 0, None) * np.clip(p[:, 3] - p[:, 1], 0, None)
    ac = np.clip(c[:, 2] - c[:, 0], 0, None) * np.clip(c[:, 3] - c[:, 1], 0, None)
    return inter / np.maximum(ap[:, None] + ac[None, :] - inter, 1e-9)


def pose_distance(inst_a: dict, inst_b: dict) -> float:
    both = ((inst_a['mask'] > 0.5) & (inst_b['mask'] > 0.5) &
            (inst_a['conf'] >= TRACK_POSE_CONF) & (inst_b['conf'] >= TRACK_POSE_CONF))
    if int(both.sum()) < 2:
        return 1.0
    delta = inst_a['xy'][both] - inst_b['xy'][both]
    # xy is already centred by the bbox and divided by sqrt(area); this is in bbox units.
    return float(np.clip(np.linalg.norm(delta, axis=1).mean(), 0.0, 2.0))


def choose_split(clip_window_counts: dict[str, np.ndarray], val_frac: float = 0.15, test_frac: float = 0.15,
                 search_tries: int = 200000) -> tuple[dict[str, str], dict]:
    """Search a deterministic clip/sequence-grouped split using label composition/size only.

    All windows from one clip stay in one split. Require every one of the 8 window
    classes in each of train/val/test; this matters because operation/tumble/climb_over
    occur in very few clips. Model outcomes are never consulted.
    """
    clips = sorted(clip_window_counts)
    C = np.stack([clip_window_counts[k] for k in clips], axis=0).astype(float)
    total = C.sum(axis=0)
    n = len(clips)
    target_fracs = np.array([0.70, 0.15, 0.15])
    n_val = max(1, int(round(n * val_frac)))
    n_test = max(1, int(round(n * test_frac)))
    rng = random.Random(0)
    all_idx = np.arange(n)
    best = None
    for attempt in range(search_tries):
        perm = all_idx.copy()
        rng.shuffle(perm)
        va = perm[:n_val]; te = perm[n_val:n_val+n_test]; tr = perm[n_val+n_test:]
        cnt = np.stack([C[tr].sum(0), C[va].sum(0), C[te].sum(0)], axis=0)
        missing_val_test = int((cnt[1:] == 0).sum())
        missing_train = int((cnt[0] == 0).sum())
        sizes = cnt.sum(1)
        size_err = float(np.sum((sizes / max(sizes.sum(), 1) - target_fracs) ** 2))
        share = cnt / np.maximum(sizes[:, None], 1)
        target = total / total.sum()
        comp_err = float(np.mean((share - target[None, :]) ** 2))
        # One-clip classes are acceptable (cannot always avoid them), but prefer more.
        thin = int((cnt < 2).sum())
        score = (missing_val_test * 1e6 + missing_train * 1e5 + thin * 500 +
                 size_err * 10000 + comp_err * 10000)
        if best is None or score < best[0]:
            best = (score, attempt, tr.copy(), va.copy(), te.copy(), cnt,
                    missing_val_test, missing_train, thin)
    if best is None:
        raise RuntimeError('split search failed')
    score, attempt, tr, va, te, cnt, missing_val_test, missing_train, thin = best
    if missing_val_test or missing_train:
        raise RuntimeError(f'split search did not cover all classes: val/test missing={missing_val_test}, train missing={missing_train}')
    assign = {clips[i]: ('train' if i in set(tr.tolist()) else 'val' if i in set(va.tolist()) else 'test') for i in all_idx}
    info = {'method': 'deterministic randomized clip-grouped split search', 'seed_of_rng': 0,
            'attempt': attempt, 'attempts': search_tries, 'n_val_clips': n_val, 'n_test_clips': n_test,
            'missing_val_test_class_slots': missing_val_test, 'missing_train_class_slots': missing_train,
            'thin_class_slots_including_train': thin,
            'split_window_counts_by_class_train_val_test': cnt.astype(int).tolist(),
            'target_fractions': [0.70, 0.15, 0.15],
            'clip_grouping': 'all windows of a clip share one split'}
    return assign, info


def reconstruct(out_dir: Path) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = Counter()
    excluded = []
    weird = Counter()
    frames_by_clip = defaultdict(list)

    for split_folder in ['train', 'val']:
        folder = SKELETON_ROOT / split_folder
        jfiles = sorted(folder.glob('*.json'))
        audit['json_files_seen'] += len(jfiles)
        for jp in jfiles:
            stem = jp.stem
            try:
                d = json.loads(jp.read_text(encoding='utf-8'))
            except Exception as e:
                audit['json_parse_error'] += 1
                excluded.append({'file': str(jp), 'reason': 'json_parse_error: ' + str(e)})
                continue
            status = d.get('status')
            if status != 'success':
                audit['excluded_status'] += 1
                excluded.append({'file': jp.name, 'reason': 'status=' + str(status), 'invalid_label_lines': d.get('invalid_label_lines')})
                continue
            if d.get('invalid_label_lines'):
                audit['excluded_invalid_label_lines'] += 1
                excluded.append({'file': jp.name, 'reason': 'invalid_label_lines', 'invalid_label_lines': d['invalid_label_lines']})
                continue
            # Decode the original YOLO label strictly. A corrupt original label invalidates the pseudo-label record.
            lab_path = YOLO_ROOT / 'labels' / split_folder / (stem + '.txt')
            try:
                raw = lab_path.read_bytes().decode('utf-8')
                rows = [ln.split() for ln in raw.splitlines() if ln.strip()]
                ids = []
                for r in rows:
                    if len(r) != 5:
                        raise ValueError('row length ' + str(len(r)))
                    cid = int(float(r[0])); vals = [float(x) for x in r[1:]]
                    if cid < 0 or cid > 7 or not all(math.isfinite(v) for v in vals):
                        raise ValueError('class/value invalid')
                    ids.append(cid)
            except Exception as e:
                audit['excluded_bad_original_label'] += 1
                excluded.append({'file': jp.name, 'reason': 'bad_original_label: ' + str(e)[:150]})
                continue
            insts_raw = d.get('instances') or []
            if len(ids) != len(insts_raw):
                audit['excluded_instance_label_mismatch'] += 1
                excluded.append({'file': jp.name, 'reason': f'instance_count_mismatch json={len(insts_raw)} labels={len(ids)}'})
                continue
            if d.get('keypoint_count') != V:
                audit['excluded_wrong_keypoint_count'] += 1
                excluded.append({'file': jp.name, 'reason': 'keypoint_count=' + str(d.get('keypoint_count'))})
                continue
            clip_id, frame_id = parse_stem(stem)
            W = int(d.get('image_width') or 0); H = int(d.get('image_height') or 0)
            if W <= 0 or H <= 0:
                audit['excluded_bad_image_size'] += 1
                excluded.append({'file': jp.name, 'reason': 'bad_image_size'})
                continue
            rec_instances = []
            for i, inst in enumerate(insts_raw):
                raw_bbox = np.asarray(inst['bbox_xyxy'], dtype=np.float32)
                if raw_bbox.shape != (4,) or not np.isfinite(raw_bbox).all():
                    weird['invalid_bbox'] += 1; continue
                bx1, by1, bx2, by2 = raw_bbox.tolist()
                if bx1 < 0 or by1 < 0 or bx2 > W or by2 > H:
                    weird['bbox_out_of_bounds_clipped'] += 1
                bx1 = float(np.clip(bx1, 0, W)); bx2 = float(np.clip(bx2, 0, W))
                by1 = float(np.clip(by1, 0, H)); by2 = float(np.clip(by2, 0, H))
                if bx2 <= bx1 or by2 <= by1:
                    weird['invalid_bbox_area_zero'] += 1; continue
                kp = np.asarray(inst['keypoints'], dtype=np.float32)
                if kp.shape != (V, 3):
                    weird['invalid_keypoints_shape'] += 1; continue
                conf0 = kp[:, 2].copy()
                finite_kp = np.isfinite(kp).all(axis=1)
                finite_xy = np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1])
                finite_conf = np.isfinite(conf0)
                # Spec v1.0: confidence outside [0,1] is invalid but NOT clipped; out-of-image
                # and non-finite points are invalid. Low but in-range confidence stays valid.
                conf_gt1 = finite_conf & (conf0 > 1.0)
                if conf_gt1.any():
                    weird['conf_gt1_value'] += int(conf_gt1.sum())
                    weird['conf_gt1_instance'] += 1
                conf_lt0 = finite_conf & (conf0 < 0.0)
                if conf_lt0.any():
                    weird['conf_lt0_value'] += int(conf_lt0.sum())
                    weird['conf_lt0_instance'] += 1
                weird['nonfinite_keypoint_values'] += int((~finite_kp).sum())
                inb = finite_xy & (kp[:, 0] >= 0) & (kp[:, 0] < W) & (kp[:, 1] >= 0) & (kp[:, 1] < H)
                weird['oob_keypoints'] += int((finite_xy & ~inb).sum())
                mask = inb & finite_conf & (conf0 >= 0.0) & (conf0 <= 1.0)
                if not mask.any():
                    weird['instances_with_zero_valid_points'] += 1
                conf = np.zeros((V,), dtype=np.float32)
                conf[mask] = conf0[mask]
                bw = bx2 - bx1; bh = by2 - by1
                cx = (bx1 + bx2) / 2.0; cy = (by1 + by2) / 2.0
                scale = math.sqrt(max(bw * bh, 1.0))
                xy = np.zeros((V, 2), dtype=np.float32)
                if mask.any():
                    xy[mask, 0] = (kp[mask, 0] - cx) / scale
                    xy[mask, 1] = (kp[mask, 1] - cy) / scale
                label = ids[i]
                if int(inst.get('behavior_id', label)) != label:
                    audit['name_id_mismatch_rows'] += 1
                if inst.get('behavior_name') is not None and inst['behavior_name'].replace(' ', '_') != CLASS_NAMES[label]:
                    audit['behavior_name_mismatch_rows'] += 1
                rec_instances.append({'xy': xy, 'conf': conf, 'mask': mask.astype(np.float32),
                                      'bbox': np.array([bx1, by1, bx2, by2], dtype=np.float32),
                                      'label': int(label), 'image_w': W, 'image_h': H,
                                      'mean_conf': float(conf[mask > 0.5].mean()) if mask.any() else 0.0,
                                      'valid_count': int(mask.sum())})
            if not rec_instances:
                audit['excluded_no_usable_instance'] += 1
                excluded.append({'file': jp.name, 'reason': 'no usable instance after filtering'})
                continue
            frames_by_clip[clip_id].append({'frame': frame_id, 'file': stem, 'instances': rec_instances})
            audit['files_used'] += 1
            audit['instances_used'] += len(rec_instances)
            audit['instances_dropped'] += len(insts_raw) - len(rec_instances)
    # deterministic ordering / duplicate frame assertions
    for c in frames_by_clip:
        frames_by_clip[c].sort(key=lambda r: r['frame'])
        fs = [r['frame'] for r in frames_by_clip[c]]
        assert len(fs) == len(set(fs)), f'duplicate frame ids in {c}'
    # Tracking
    tracks = []
    track_links = 0
    ambiguous_broken = 0
    track_no_links = 0
    prev_rows = None
    for clip_id in sorted(frames_by_clip):
        seq = frames_by_clip[clip_id]
        prev_rows = None
        next_tid = 0
        all_track_frames = []
        for rec in seq:
            cur = rec['instances']
            cur_boxes = np.stack([x['bbox'] for x in cur])
            assigned = [None] * len(cur)
            if prev_rows is not None and len(prev_rows) > 0:
                prev_boxes = np.stack([p['inst']['bbox'] for p in prev_rows])
                iou = iou_matrix(prev_boxes, cur_boxes)
                # pose distance is secondary: it breaks IoU ties in crowds.
                C = np.full(iou.shape, 1e6, dtype=np.float32)
                for i, p in enumerate(prev_rows):
                    for j, q in enumerate(cur):
                        if iou[i, j] >= IOU_THRESHOLD:
                            C[i, j] = 1.0 - float(iou[i, j]) + POSE_WEIGHT * pose_distance(p['inst'], q)
                if (C < 1e5).any():
                    ri, ci = linear_sum_assignment(C)
                    for i, j in zip(ri.tolist(), ci.tolist()):
                        if C[i, j] >= 1e5:
                            continue
                        # conservative: a near tie for either endpoint means the identity is ambiguous.
                        row_alt = np.min(np.delete(C[i], j)) if C.shape[1] > 1 else 1e6
                        col_alt = np.min(np.delete(C[:, j], i)) if C.shape[0] > 1 else 1e6
                        if min(row_alt, col_alt) - C[i, j] < AMBIGUITY_MARGIN:
                            ambiguous_broken += 1
                            continue
                        assigned[j] = prev_rows[i]['id']
                        track_links += 1
            for j, inst in enumerate(cur):
                if assigned[j] is None:
                    tid = f'{clip_id}#t{next_tid:04d}'
                    next_tid += 1
                    assigned[j] = tid
                    all_track_frames.append({'track_id': tid, 'clip_id': clip_id, 'frames': [], 'instances': []})
                # append to the track object corresponding to this assigned ID
                if not all_track_frames:
                    raise RuntimeError('track object missing')
                t = all_track_frames[-1] if all_track_frames[-1]['track_id'] == assigned[j] else next(x for x in reversed(all_track_frames) if x['track_id'] == assigned[j])
                t['frames'].append(rec['frame'])
                t['instances'].append(inst)
            prev_rows = [{'id': assigned[j], 'inst': cur[j]} for j in range(len(cur))]
        tracks.extend(all_track_frames)
    # persistent compact inventory for auditing candidate window policies without reparsing all JSON files
    inv_path = out_dir / 'track_inventory_reconstructed.jsonl'
    with open(inv_path, 'w', encoding='utf-8') as f:
        for t in tracks:
            rec = {'track_id': t['track_id'], 'clip_id': t['clip_id'],
                   'frames': [int(x) for x in t['frames']],
                   'labels': [int(x['label']) for x in t['instances']],
                   'valid_ratio': [float(x['valid_count']) / V for x in t['instances']],
                   'mean_conf': [float(x['mean_conf']) for x in t['instances']]}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return tracks

def main():
    import time, hashlib
    t0 = time.time()
    INTERNAL = CAND_DIR / "_internal"
    INTERNAL.mkdir(parents=True, exist_ok=True)
    (CAND_DIR / "dense_allstart").mkdir(parents=True, exist_ok=True)
    (CAND_DIR / "gap_pad_missing1").mkdir(parents=True, exist_ok=True)
    (CAND_DIR / "dense_allstart_plus_gap_pad_missing1").mkdir(parents=True, exist_ok=True)
    tracks = reconstruct(INTERNAL)
    print("reconstructed tracks:", len(tracks), "elapsed", round(time.time()-t0, 1), flush=True)

    V2 = ROOT / "data" / "stgcn_dslmf_v2"
    meta = json.loads((V2 / "dataset_meta.json").read_text(encoding="utf-8"))
    std = meta["coordinate_normalization"]["standardization_train_only"]
    mx, sx, my, sy = float(std["mean_x"]), float(std["std_x"]), float(std["mean_y"]), float(std["std_y"])
    orig_meta = [json.loads(l) for l in (V2 / "windows_metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_ids = [w["window_id"] for w in orig_meta]
    orig_set = set(orig_ids)
    split_manifest = json.loads((V2 / "split_manifest.json").read_text(encoding="utf-8"))
    clip_to_split = split_manifest["clip_to_split"]
    cv = json.loads((ROOT / "stgcn_work" / "tuning_v3" / "cv_folds.json").read_text(encoding="utf-8"))
    clip_to_fold = {k: int(v) for k, v in cv["clip_to_fold"].items()}
    new_clips = sorted(set(t["clip_id"] for t in tracks) - set(clip_to_split))
    print("new clips vs baseline:", new_clips, flush=True)

    def std_arr(arr):
        m = arr[..., 3] > 0.5
        x = arr[..., 0].copy(); y = arr[..., 1].copy()
        x[m] = (x[m] - mx) / sx; y[m] = (y[m] - my) / sy
        x[~m] = 0.0; y[~m] = 0.0
        out = arr.copy(); out[..., 0] = x; out[..., 1] = y
        return out

    def inst_arr(inst):
        return np.concatenate([inst["xy"].astype(np.float32), inst["conf"][:, None].astype(np.float32),
                               inst["mask"][:, None].astype(np.float32)], axis=1)  # V,4

    dense_meta = []; dense_arrays = []; dense_ys = []
    for t in tracks:
        fr = t["frames"]; L = len(fr); tid = t["track_id"]; clip = t["clip_id"]
        for s in range(0, L - 7):
            f = fr[s:s+8]
            if any(int(f[i+1] - f[i]) != 1 for i in range(7)):
                continue
            ins = t["instances"][s:s+8]
            labs = [int(x["label"]) for x in ins]
            if len(set(labs)) != 1:
                continue
            vr = float(np.mean([x["valid_count"] for x in ins]) / V)
            if vr <= 0:
                continue
            arr = std_arr(np.stack([inst_arr(x) for x in ins]).astype(np.float32))  # T,V,4
            m = arr[..., 3] > 0.5
            wid = f"{tid}__f{f[0]}-{f[-1]}"
            rec = {"window_id": wid, "view": "dense_allstart", "clip_id": clip, "track_id": tid,
                   "frame_ids": [int(x) for x in f], "grid_frame_ids": [int(x) for x in f],
                   "observed_track_indices": list(range(s, s+8)), "start_index": int(s),
                   "center_frame_id": int(f[4]), "center_frame_observed": True,
                   "label": int(labs[0]), "label_name": CLASS_NAMES[int(labs[0])], "label_consistent": True,
                   "n_missing": 0, "missing_positions": [], "missing_frame_ids": [],
                   "n_observed_gaps": 0, "max_observed_gap": 1, "span": 7,
                   "valid_ratio": vr, "observed_valid_ratio": vr,
                   "mean_conf": float(arr[..., 2][m].mean()) if m.any() else 0.0,
                   "fold": int(clip_to_fold.get(clip, -1)),
                   "old_split": clip_to_split.get(clip, None),
                   "is_baseline_window": bool(wid in orig_set)}
            dense_meta.append(rec); dense_arrays.append(arr.transpose(2, 0, 1)[..., None]); dense_ys.append(int(labs[0]))
    print("dense windows:", len(dense_meta), "clips:", len(set(r["clip_id"] for r in dense_meta)), flush=True)

    pad_meta = []; pad_arrays = []; pad_ys = []
    for t in tracks:
        fr = t["frames"]; L = len(fr); tid = t["track_id"]; clip = t["clip_id"]
        if L < 8:
            continue
        fmap = {int(f): i for i, f in enumerate(fr)}
        for a in range(fr[0], fr[-1] - 7 + 1):
            grid = list(range(a, a + 8))
            obs = [fmap.get(x) for x in grid]
            miss_pos = [i for i, o in enumerate(obs) if o is None]
            if len(miss_pos) != 1:
                continue
            inset = [t["instances"][o] for o in obs if o is not None]
            labs = set(int(x["label"]) for x in inset)
            if len(labs) != 1:
                continue
            vr_obs = float(np.mean([x["valid_count"] for x in inset]) / V)
            if vr_obs <= 0:
                continue
            arr = np.zeros((T, V, 4), dtype=np.float32)
            obs_track_idx = []
            for k, o in enumerate(obs):
                if o is not None:
                    arr[k] = inst_arr(t["instances"][o]); obs_track_idx.append(int(o))
            arr = std_arr(arr)
            m = arr[..., 3] > 0.5
            actual = [int(fr[o]) for o in obs if o is not None]
            dd = np.diff(actual)
            wid = f"{tid}__f{a}-{a+7}__pad1"
            lab = int(next(iter(labs)))
            rec = {"window_id": wid, "view": "gap_pad_missing1", "clip_id": clip, "track_id": tid,
                   "frame_ids": actual, "grid_frame_ids": grid,
                   "observed_track_indices": obs_track_idx, "start_index": int(obs_track_idx[0]),
                   "center_frame_id": int(a + 4), "center_frame_observed": bool(obs[4] is not None),
                   "label": lab, "label_name": CLASS_NAMES[lab], "label_consistent": True,
                   "n_missing": 1, "missing_positions": miss_pos, "missing_frame_ids": [grid[i] for i in miss_pos],
                   "n_observed_gaps": int((dd != 1).sum()), "max_observed_gap": int(dd.max()) if len(dd) else 0, "span": 7,
                   "valid_ratio": float(arr[..., 3].mean()), "observed_valid_ratio": vr_obs,
                   "mean_conf": float(arr[..., 2][m].mean()) if m.any() else 0.0,
                   "fold": int(clip_to_fold.get(clip, -1)),
                   "old_split": clip_to_split.get(clip, None),
                   "is_baseline_window": False}
            pad_meta.append(rec); pad_arrays.append(arr.transpose(2, 0, 1)[..., None]); pad_ys.append(lab)
    print("pad1 windows:", len(pad_meta), "clips:", len(set(r["clip_id"] for r in pad_meta)), flush=True)

    dense_X = np.stack(dense_arrays).astype(np.float32) if dense_arrays else np.zeros((0, 4, T, V, 1), np.float32)
    pad_X = np.stack(pad_arrays).astype(np.float32) if pad_arrays else np.zeros((0, 4, T, V, 1), np.float32)
    dense_y = np.asarray(dense_ys, dtype=np.int64); pad_y = np.asarray(pad_ys, dtype=np.int64)

    def write_view(path, X, y, recs):
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "X.npy", X)
        np.save(path / "y.npy", y)
        np.save(path / "fold.npy", np.asarray([r["fold"] for r in recs], dtype=np.int64))
        with open(path / "metadata.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        cc = np.bincount(y, minlength=8).tolist()
        clips = sorted(set(r["clip_id"] for r in recs))
        return {"path": str(path.relative_to(REC_DIR)).replace("\\", "/"), "n_windows": len(recs), "n_clips": len(clips),
                "class_counts": cc, "new_clips": [c for c in clips if c in new_clips],
                "fold_counts": {str(k): int((np.asarray([r["fold"] for r in recs]) == k).sum()) for k in sorted(set(r["fold"] for r in recs))},
                "n_baseline_windows": int(sum(1 for r in recs if r["is_baseline_window"])),
                "n_missing_windows": int(sum(1 for r in recs if r["n_missing"] > 0))}

    manifest = {"schema_version": "stgcn-dslmf-v2-recovery-candidate-v1", "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source_v2_dir": str(V2), "source_files": {},
                "note": "Read-only derived candidate views. Original data/stgcn_dslmf_v2 is NOT modified.",
                "channel_order": ["x_std", "y_std", "confidence", "valid_mask"], "input_shape": ["N", 4, 8, 14, 1],
                "standardization": std, "views": {},
                "fold_source": str(ROOT / "stgcn_work" / "tuning_v3" / "cv_folds.json"),
                "fold_rule": "fold = cv_folds.json clip_to_fold for the 97 baseline clips; -1 (unassigned) for clips absent from cv_folds.json",
                "new_clips_without_fold": new_clips,
                "baseline_window_ids": len(orig_ids)}
    for fn in ["dataset_meta.json", "split_manifest.json", "windows_metadata.jsonl", "train_data.npy", "val_data.npy", "test_data.npy"]:
        if (V2 / fn).exists():
            manifest["source_files"][fn] = hashlib.sha256((V2 / fn).read_bytes()).hexdigest()
    manifest["views"]["dense_allstart"] = write_view(CAND_DIR / "dense_allstart", dense_X, dense_y, dense_meta)
    manifest["views"]["gap_pad_missing1"] = write_view(CAND_DIR / "gap_pad_missing1", pad_X, pad_y, pad_meta)
    comb_recs = dense_meta + pad_meta; comb_X = np.concatenate([dense_X, pad_X], axis=0); comb_y = np.concatenate([dense_y, pad_y], axis=0)
    manifest["views"]["dense_allstart_plus_gap_pad_missing1"] = write_view(CAND_DIR / "dense_allstart_plus_gap_pad_missing1", comb_X, comb_y, comb_recs)
    (CAND_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest["views"], ensure_ascii=False, indent=1)[:6000], flush=True)

    # ---- validation against original v2 (reconstructed baseline windows must be bitwise identical) ----
    id2i = {r["window_id"]: i for i, r in enumerate(dense_meta)}
    assert len(id2i) == len(dense_meta), "duplicate dense window ids"
    missing_ids = [w for w in orig_ids if w not in id2i]
    orig_all = {w["window_id"]: w for w in orig_meta}
    arrays = {}
    for sp in ["train", "val", "test"]:
        Xsp = np.load(V2 / (sp + "_data.npy"), mmap_mode="r")
        for i, w in enumerate([w for w in orig_meta if w["split"] == sp]):
            arrays[w["window_id"]] = np.asarray(Xsp[i])
    assert len(arrays) == len(orig_meta) == 1936
    maxdiff = 0.0; neq = 0; checked = 0; ybad = 0; fidbad = 0
    for wid, w in orig_all.items():
        if wid not in id2i: continue
        i = id2i[wid]
        a = dense_X[i]
        if a.shape != arrays[wid].shape or not np.array_equal(a, arrays[wid]):
            neq += 1; maxdiff = max(maxdiff, float(np.abs(a - arrays[wid]).max()))
        if int(dense_y[i]) != int(w["label"]): ybad += 1
        if dense_meta[i]["frame_ids"] != w["frame_ids"]: fidbad += 1
        checked += 1
    checks = {"orig_windows": len(orig_ids), "dense_windows": len(dense_meta), "orig_ids_missing_from_dense": len(missing_ids),
              "baseline_windows_checked": checked, "baseline_arrays_bitwise_equal": checked - neq, "baseline_array_mismatch": neq,
              "baseline_max_abs_diff": maxdiff, "baseline_label_mismatch": ybad, "baseline_frame_ids_mismatch": fidbad,
              "dense_nonbaseline": int(sum(1 for r in dense_meta if not r["is_baseline_window"])),
              "pad1_windows": len(pad_meta), "pad1_new_clips": sorted(set(r["clip_id"] for r in pad_meta) - set(clip_to_split)),
              "dense_new_clips": sorted(set(r["clip_id"] for r in dense_meta) - set(clip_to_split))}
    (INTERNAL / "reconstruction_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VALIDATION:", json.dumps(checks, ensure_ascii=False), flush=True)
    assert neq == 0 and ybad == 0 and fidbad == 0 and not missing_ids, "reconstruction mismatch"
    assert len(dense_meta) == 7205 and len(pad_meta) == 1376, (len(dense_meta), len(pad_meta))
    print("ALL CHECKS PASSED", flush=True)

if __name__ == "__main__":
    main()
