#!/usr/bin/env python
"""Build an audited, clip-level leak-free ST-GCN window dataset from RTMPose JSON.

Outputs to data/stgcn_dslmf_v1 by default. Source data are read-only.
"""
from __future__ import annotations
import argparse, json, pickle, re, math, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
SKELETON_ROOT = ROOT / 'rtmpose_skeleton' / 'rtmpose_skeleton'
YOLO_ROOT = ROOT / 'miner_behavior _data2023_yolo'
DEFAULT_OUT = ROOT / 'data' / 'stgcn_dslmf_v1'

CLASS_NAMES = ['walking','sitting','standing','operation','stoop','lean_against','tumble','climb_over']
KEYPOINT_NAMES = ['left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist',
                  'left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle','top_head','neck']
# From mmpose-main/configs/_base_/datasets/crowdpose.py (15 links, ids in this dataset's keypoint order).
SKELETON_EDGES = [(10,8),(8,6),(11,9),(9,7),(6,7),(0,6),(1,7),(0,1),(0,2),(1,3),(2,4),(3,5),(12,13),(1,13),(0,13)]
V = 14
T = 16
STRIDE = 8
CONF_THRESHOLD = 0.3
PURITY_THRESHOLD = 0.75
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
    both = (inst_a['mask'] > 0.5) & (inst_b['mask'] > 0.5)
    if int(both.sum()) < 2:
        return 1.0
    delta = inst_a['xy'][both] - inst_b['xy'][both]
    # xy is already centred by the bbox and divided by sqrt(area); this is in bbox units.
    return float(np.clip(np.linalg.norm(delta, axis=1).mean(), 0.0, 2.0))


def choose_split(clip_window_counts: dict[str, np.ndarray], val_frac: float = 0.15, test_frac: float = 0.15,
                 search_tries: int = 20000) -> tuple[dict[str, str], dict]:
    """Search a deterministic sequence-level split using only label composition/size.
    Never uses model outcomes. Require all 8 window classes represented in val and test if possible.
    """
    clips = sorted(clip_window_counts)
    C = np.stack([clip_window_counts[k] for k in clips], axis=0).astype(float)
    total = C.sum(axis=0)
    n = len(clips)
    n_val = max(1, int(round(n * val_frac)))
    n_test = max(1, int(round(n * test_frac)))
    rng = random.Random(0)
    best = None
    for attempt in range(search_tries):
        perm = clips[:]
        rng.shuffle(perm)
        val = set(perm[:n_val]); test = set(perm[n_val:n_val+n_test]); train = set(perm[n_val+n_test:])
        m = {k: np.array([k in train, k in val, k in test]) for k in clips}  # noqa: F841
        cnt = np.stack([C[[i for i,k in enumerate(clips) if k in train]].sum(0),
                        C[[i for i,k in enumerate(clips) if k in val]].sum(0),
                        C[[i for i,k in enumerate(clips) if k in test]].sum(0)], axis=0)
        # top priority: no missing class in val/test; then size balance and class composition.
        missing = int((cnt[1:] == 0).sum())
        sizes = cnt.sum(1)
        size_err = float(np.sum((sizes / max(sizes.sum(), 1) - np.array([0.70, 0.15, 0.15])) ** 2))
        # class relative-share error vs global class distribution across all splits
        share = cnt / np.maximum(sizes[:, None], 1)
        target = total / total.sum()
        comp_err = float(np.mean((share - target[None, :]) ** 2))
        # strongly discourage zero or very thin classes in val/test
        thin = int((cnt[1:] < 2).sum())
        score = missing * 1000 + thin * 5 + size_err * 100 + comp_err * 100
        if best is None or score < best[0]:
            best = (score, attempt, train, val, test, cnt, missing, thin)
    if best is None:
        raise RuntimeError('split search failed')
    _, attempt, train, val, test, cnt, missing, thin = best
    assign = {k: ('train' if k in train else 'val' if k in val else 'test') for k in clips}
    info = {'method': 'deterministic randomized sequence-level split search', 'seed_of_rng': 0,
            'attempt': attempt, 'attempts': search_tries, 'n_val_clips': n_val, 'n_test_clips': n_test,
            'missing_val_test_class_slots': missing, 'thin_val_test_class_slots': thin,
            'split_window_counts_by_class': cnt.astype(int).tolist(),
            'target_fractions': [0.70, 0.15, 0.15]}
    return assign, info


def build_dataset(out_dir: Path, write: bool = True) -> dict:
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
                if kp.shape != (V, 3) or not np.isfinite(kp).all():
                    weird['invalid_keypoints'] += 1; continue
                conf0 = kp[:, 2].copy()
                if float(conf0.max()) > 1.0:
                    weird['conf_gt1_value'] += int((conf0 > 1.0).sum()); weird['conf_gt1_instance'] += 1
                if float(conf0.min()) < 0.0:
                    weird['conf_lt0_value'] += int((conf0 < 0.0).sum())
                conf = np.clip(conf0, 0.0, 1.0)
                inb = (kp[:, 0] >= 0) & (kp[:, 0] < W) & (kp[:, 1] >= 0) & (kp[:, 1] < H) & np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1])
                weird['oob_keypoints'] += int((~inb).sum())
                mask = inb & (conf >= CONF_THRESHOLD)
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
                                      'mean_conf_raw': float(conf.mean()), 'valid_count': int(mask.sum())})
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
    inv_path = Path(__file__).resolve().parent / 'track_inventory.jsonl'
    with open(inv_path, 'w', encoding='utf-8') as f:
        for t in tracks:
            rec = {'track_id': t['track_id'], 'clip_id': t['clip_id'],
                   'frames': [int(x) for x in t['frames']],
                   'labels': [int(x['label']) for x in t['instances']],
                   'valid_ratio': [float(x['valid_count']) / V for x in t['instances']],
                   'mean_conf': [float(x['mean_conf_raw']) for x in t['instances']]}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    # generate windows
    window_records = []
    window_arrays = []
    purity_rejected = 0
    lowvalid_rejected = 0
    for t in tracks:
        L = len(t['frames'])
        if L < T:
            continue
        for start in range(0, L - T + 1, STRIDE):
            sl = slice(start, start + T)
            labels = [x['label'] for x in t['instances'][sl]]
            counts = Counter(labels)
            top = max(counts.values())
            cands = [c for c, n in counts.items() if n == top]
            center_lab = labels[T // 2]
            lab = center_lab if center_lab in cands else min(cands)
            purity = top / T
            if purity < PURITY_THRESHOLD:
                purity_rejected += 1
                continue
            conf = np.stack([x['conf'] for x in t['instances'][sl]])
            mask = np.stack([x['mask'] for x in t['instances'][sl]])
            xy = np.stack([x['xy'] for x in t['instances'][sl]])
            valid_ratio = float(mask.mean())
            # reject only completely unusable windows; retain other low-quality data and record it.
            if valid_ratio <= 0:
                lowvalid_rejected += 1
                continue
            frames = t['frames'][sl]
            gaps = np.diff(frames)
            wid = f"{t['track_id']}__f{frames[0]}-{frames[-1]}"
            rec = {'window_id': wid, 'clip_id': t['clip_id'], 'track_id': t['track_id'],
                   'frame_ids': [int(x) for x in frames], 'start_index': start,
                   'label': int(lab), 'label_name': CLASS_NAMES[lab], 'center_label': int(center_lab),
                   'purity': float(purity), 'n_labels': len(counts),
                   'mean_conf': float(conf.mean()), 'valid_ratio': valid_ratio,
                   'n_gaps': int((gaps > 1).sum()), 'max_gap': int(gaps.max()) if len(gaps) else 0,
                   'span': int(frames[-1] - frames[0])}
            window_records.append(rec)
            window_arrays.append(np.concatenate([xy, conf[:, :, None], mask[:, :, None]], axis=2))  # T,V,4
    if not window_records:
        raise RuntimeError('no windows generated')
    # Split by clip, using window label counts only.
    per_clip_counts = {}
    for c in sorted(set(r['clip_id'] for r in window_records)):
        rr = [r for r in window_records if r['clip_id'] == c]
        per_clip_counts[c] = np.bincount([r['label'] for r in rr], minlength=8)
    assign, split_info = choose_split(per_clip_counts)
    for r in window_records:
        r['split'] = assign[r['clip_id']]
    X_raw = np.stack(window_arrays).astype(np.float32)  # N,T,V,4
    ys = np.asarray([r['label'] for r in window_records], dtype=np.int64)
    # standardize x/y using TRAIN valid points only, then zero out invalid positions again.
    tr_mask = (np.asarray([r['split'] for r in window_records]) == 'train')
    mtr = X_raw[tr_mask, :, :, 3] > 0.5
    xv = X_raw[tr_mask, :, :, 0][mtr]; yv = X_raw[tr_mask, :, :, 1][mtr]
    mx, sx = float(xv.mean()), float(xv.std())
    my, sy = float(yv.mean()), float(yv.std())
    if not np.isfinite([mx, sx, my, sy]).all() or sx < 1e-8 or sy < 1e-8:
        raise RuntimeError('invalid normalization statistics')
    for i in range(X_raw.shape[0]):
        m = X_raw[i, :, :, 3] > 0.5
        X_raw[i, :, :, 0][m] = (X_raw[i, :, :, 0][m] - mx) / sx
        X_raw[i, :, :, 1][m] = (X_raw[i, :, :, 1][m] - my) / sy
        X_raw[i, :, :, 0][~m] = 0.0
        X_raw[i, :, :, 1][~m] = 0.0
    # model shape (N,C,T,V,M)
    X_out = X_raw.transpose(0, 3, 1, 2)[..., None].astype(np.float32)
    for sp in ['train','val','test']:
        idx = np.where(np.asarray([r['split'] for r in window_records]) == sp)[0]
        if len(idx) == 0:
            raise RuntimeError('empty split ' + sp)
        np.save(out_dir / (sp + '_data.npy'), X_out[idx])
        names = [window_records[i]['window_id'] for i in idx]
        labs = [int(ys[i]) for i in idx]
        with open(out_dir / (sp + '_label.pkl'), 'wb') as f:
            pickle.dump((names, labs), f)
        for i in idx:
            window_records[i]['index_in_split'] = int(np.where(idx == i)[0][0])
    # metadata jsonl ordered by split then index
    order = sorted(range(len(window_records)), key=lambda i: (['train','val','test'].index(window_records[i]['split']), window_records[i]['index_in_split']))
    with open(out_dir / 'windows_metadata.jsonl', 'w', encoding='utf-8') as f:
        for i in order:
            f.write(json.dumps(window_records[i], ensure_ascii=False) + '\n')
    manifest = {'schema_version': 'stgcn-dslmf-v1', 'clip_to_split': assign,
                'clip_window_class_counts': {k: v.tolist() for k,v in sorted(per_clip_counts.items())},
                'selection': split_info,
                'rule': 'all windows of a clip are in exactly one split; split chosen only by class/window composition'}
    (out_dir / 'split_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    # summaries
    split_summary = {}
    for sp in ['train','val','test']:
        idx = [i for i,r in enumerate(window_records) if r['split'] == sp]
        cnt = np.bincount([window_records[i]['label'] for i in idx], minlength=8).tolist()
        clips = sorted(set(window_records[i]['clip_id'] for i in idx))
        split_summary[sp] = {'windows': len(idx), 'clips': len(clips), 'clip_ids': clips,
                             'class_window_counts': cnt,
                             'mean_valid_ratio': float(np.mean([window_records[i]['valid_ratio'] for i in idx])),
                             'mean_purity': float(np.mean([window_records[i]['purity'] for i in idx]))}
    all_used_insts = audit['instances_used']
    conf_vals = X_raw[:, :, :, 2]; mask_vals = X_raw[:, :, :, 3]
    meta = {
        'schema_version': 'stgcn-dslmf-v1',
        'source_skeleton_dir': str(SKELETON_ROOT), 'source_labels_dir': str(YOLO_ROOT / 'labels'),
        'class_names': CLASS_NAMES, 'keypoint_names': KEYPOINT_NAMES, 'skeleton_edges': SKELETON_EDGES,
        'num_classes': 8, 'num_keypoints': V, 'T': T, 'stride': STRIDE, 'M': 1, 'channels': ['x_std','y_std','confidence','reliability_mask'],
        'input_shape_NCTVM': [None, 4, T, V, 1], 'confidence_threshold': CONF_THRESHOLD,
        'purity_threshold': PURITY_THRESHOLD, 'iou_threshold': IOU_THRESHOLD, 'ambiguity_margin': AMBIGUITY_MARGIN,
        'pose_weight_in_tracking_cost': POSE_WEIGHT,
        'coordinate_normalization': {'bbox_center':'cx,cy=(x1+x2)/2,(y1+y2)/2','scale':'sqrt((x2-x1)*(y2-y1))',
            'after_bbox':'x=(px-cx)/scale; y=(py-cy)/scale','standardization_train_only': {'mean_x':mx,'std_x':sx,'mean_y':my,'std_y':sy},
            'invalid_xy':'set to 0 AFTER standardization; not used by gating'},
        'mask_definition': 'confidence>=0.3 after clipping to [0,1] AND coordinate inside image; other xy/conf inputs zeroed for mask=0',
        'label_rule': 'majority label in window; tie broken toward centre-frame label; purity=max_count/T must be >=0.75',
        'gap_policy': 'clips sorted by frame number; gaps are not interpolated or discarded; gaps recorded per window (n_gaps,max_gap); tracking only between adjacent available frames in the sorted clip',
        'split_rule': split_info,
        'split_summary': split_summary,
        'n_windows': len(window_records), 'n_tracks': len(tracks), 'n_track_links': track_links,
        'ambiguous_track_links_broken': ambiguous_broken,
        'cleaning_audit': dict(audit), 'weird_values_audit': dict(weird), 'excluded_files_count': len(excluded),
        'excluded_files': excluded,
        'windows_rejected_purity': purity_rejected, 'windows_rejected_zero_valid': lowvalid_rejected,
        'confidence_observed_range': [float(conf_vals.min()), float(conf_vals.max())],
        'valid_ratio_range': [float(mask_vals.mean()), float(mask_vals.max())],
        'notes': ['Pseudo-labels from RTMPose have no keypoint ground truth; this is training data for ST-GCN, not keypoint accuracy evidence.',
                  'track_id is derived from bbox/pose matching, not ground-truth identity; ambiguous assignments are conservatively not linked.',
                  'old train/val split is retained only as source reference and is NOT used for this split.'],
    }
    (out_dir / 'dataset_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    # a flat summary for report use
    tiny = {'audit': dict(audit), 'weird': dict(weird), 'excluded': excluded, 'tracks': len(tracks), 'track_links': track_links,
            'ambig_links': ambiguous_broken, 'purity_rejected': purity_rejected, 'zero_valid_rejected': lowvalid_rejected,
            'n_windows': len(window_records), 'split_summary': split_summary, 'split_selection': split_info,
            'standardization': {'mean_x':mx,'std_x':sx,'mean_y':my,'std_y':sy}}
    (Path(__file__).resolve().parent / 'prepare_summary.json').write_text(json.dumps(tiny, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(tiny, ensure_ascii=False, indent=2)[:12000])
    return tiny


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    args = ap.parse_args()
    build_dataset(Path(args.out), write=True)
