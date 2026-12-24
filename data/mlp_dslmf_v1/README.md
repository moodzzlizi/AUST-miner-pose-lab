# mlp_dslmf_v1 — per-instance single-frame MLP dataset

Built 2026-12-24 (build_version `mlp_dslmf_v1.0.0`, split_seed 20261224).
This dataset is data preparation only: **no model was trained**, and no accuracy metric is claimed.

## At a glance

- 28,284 samples = one RTMPose person instance in one frame (T = 1).
- 24,704 source images, 153 clips, 8 classes, 14 CrowdPose-order keypoints.
- Features: `features.npy` float32 `(28284, 56)`; labels: `labels.npy` int64 `(28284,)`.
- Built from the cleaned RTMPose skeleton JSON (`rtmpose_skeleton/rtmpose_skeleton/{train,val}`)
  and the original YOLO labels (`miner_behavior _data2023_yolo/labels/{train,val}`).
  The source JSONs were not modified. ST-GCN data was read only for the 97-clip v2 fold/alignment.
- Excluded 5 of the 24,709 raw JSONs: `p61-593`, `p68-38`, `p68-66`, `p70-11`
  (`status=no_valid_bbox`) and `p61-1292` (original YOLO label not valid UTF-8).
  All 28,284 instances in the remaining 24,704 files are kept (0 further drops).

## Files

| file | content |
|---|---|
| `features.npy` | float32 `(28284, 56)`; row order matches labels and samples.jsonl |
| `labels.npy` | int64 `(28284,)`; behavior_id 0..7 |
| `samples.jsonl` | 28,284 JSON lines, one per row: image_id, clip_id, frame_id, instance_index, bbox_xyxy, behavior_id/name, source_split, json_path, label_path, image_width/height, valid_count, invalid_joint_indices, split, in_v2_window_clips, v2_clip_split, ... |
| `splits.json` | plain `{train:[int...], val:[...], test:[...]}` row indices, ascending, disjoint, covering 0..28283 |
| `dataset_meta.json` | class_names, channels, valid-mask rule, normalization, standardization constants, statistics, build version |
| `manifest.json` | sample/clip/image counts per class and per split; clip_to_split; clip_stats; v2 subset counts |
| `v2_alignment.json` | fold reuse and 153-row clip_table with `mlp_row_start`/`mlp_row_end` |
| `checksums.json` | SHA-256 for the 7 payload files (not for this README or the verification report) |
| `verification_report.json` | last independent verification: PASS, 74/74 checks |

Row order is `(split rank train<val<test, clip_id, frame_id, instance_index)`; every clip and every split is a contiguous row block.
Load arrays with `np.load(..., allow_pickle=False)`.

## Feature contract (56 = 14 joints x 4 channels)

Flat index `j*4 + c`; equivalently `features.reshape(N, 14, 4)`:

| c | channel | valid point | invalid point |
|---|---|---|---|
| 0 | x_std | normalized x, standardized with train-only mean/std | 0 |
| 1 | y_std | normalized y, standardized with train-only mean/std | 0 |
| 2 | confidence | raw RTMPose confidence, NOT standardized or clipped | 0 |
| 3 | valid_mask | 1.0 | 0.0 |

Joint order (faithful to JSON): 0 left_shoulder, 1 right_shoulder, 2 left_elbow, 3 right_elbow,
4 left_wrist, 5 right_wrist, 6 left_hip, 7 right_hip, 8 left_knee, 9 right_knee,
10 left_ankle, 11 right_ankle, 12 top_head, 13 neck.

`valid_mask = isfinite(x) and isfinite(y) and isfinite(conf) and 0 <= x < W and 0 <= y < H and 0 <= conf <= 1`.
- Invalid points are ALL FOUR channels zero — never clipped to the image border and never standardized.
- `conf > 1` is invalid (50 values in 45 instances were zeroed), not clipped.
- Valid low-confidence points are kept (10,564 valid points have conf < 0.1; min 0.00882832).
- Bounding box from the same instance: `cx=(x1+x2)/2`, `cy=(y1+y2)/2`, `scale=sqrt((x2-x1)*(y2-y1))`;
  `x_norm=(px-cx)/scale`, `y_norm=(py-cy)/scale`. All 28,284 boxes are finite, in-bounds and positive area.

Standardization (fit ONLY on valid points of the train split; ddof=0; same scalar for all joints; applied to all splits):
`x_std=(x_norm-mean_x)/std_x`, `y_std=(y_norm-mean_y)/std_y`

| parameter | value |
|---|---|
| n_points (train valid) | 277,863 |
| n_samples (train) | 19,855 |
| mean_x | 0.0009866577909566885 |
| std_x | 0.18440833372765947 |
| mean_y | -0.11909850187276706 |
| std_y | 0.48463969433935117 |

Post-standardization train means are ~0 and stds 1.0. Feature range is [-5.56447, 5.79916].

### Valid-point audit over 395,976 keypoint slots

- valid 395,815; invalid 161 in 123 instances; no instance is fully invalid (valid_count min 9, mean 13.9943).
- invalid reasons (overlap possible): x out of `[0,W)` 46, y out of `[0,H)` 65 (union 111), conf>1 50 in 45 instances, conf<0 0, non-finite 0.

## Class names (fixed)

`0 walking, 1 sitting, 2 standing, 3 operation, 4 stoop, 5 lean_against, 6 tumble, 7 climb_over`

## Splits (clip-grouped; no clip crosses splits; all 153 clips used)

| split | clips | samples | images | class counts (order 0..7) | class clip counts (order 0..7) |
|---|---:|---:|---:|---|---|
| train | 107 | 19,855 | 17,591 | [4814, 2181, 7634, 427, 1137, 3414, 63, 185] | [95, 29, 66, 5, 36, 51, 2, 14] |
| val | 23 | 4,243 | 3,592 | [856, 675, 1676, 46, 200, 637, 84, 69] | [17, 10, 21, 2, 10, 14, 2, 5] |
| test | 23 | 4,186 | 3,521 | [961, 534, 1642, 50, 150, 583, 212, 54] | [21, 8, 21, 2, 9, 15, 2, 7] |
| all | 153 | 28,284 | 24,704 | [6631, 3390, 10952, 523, 1487, 4634, 359, 308] | [133, 47, 108, 9, 55, 80, 6, 26] |

All 8 classes are present in every split by sample and by clip. Rare-class clip coverage is thin:
operation train/val/test = 5/2/2, tumble = 2/2/2, climb_over = 14/5/7.

Split construction: the **97 clips present in `data/stgcn_dslmf_v2` keep their exact v2 fold**
(67 train / 15 val / 15 test) so same-clip/same-fold comparison is possible.
The 56 remaining clips were assigned 40 train / 8 val / 8 test by deterministic constrained enumeration
(no model metric involved; split_seed 20261224 recorded for provenance).
- extra val clips: p10, p100, p191, p220, p44, p52, p67, p83
- extra test clips: p123, p153, p167, p21, p33, p74, p9, zt4
- p44 in val contributes operation + climb_over; zt4 in test contributes tumble; p123/p74 in test contribute climb_over.

**Do not use `source_split` as the modeling split.** It is the original JSON folder label; source folders are frame-level and 139/153 clips occur in both train and val folders. Use `splits.json` (or `samples[].split`).

## Alignment with stgcn_dslmf_v2 (97 window clips)

- v2 is window-level: 97 clips, 1,936 windows (train/val/test = 1,380/267/289).
- The 97 v2 clips contain **27,425 MLP samples** here: train 19,584, val 3,903, test 3,938; images 23,891.
  Class counts in those clips: train [4622,2181,7585,427,1126,3396,63,184], val [792,647,1483,44,187,600,84,66], test [873,512,1591,50,130,527,205,50].
- 56 added clips contribute 271/340/248 extra samples to train/val/test.
- Every sample in the 97 clips has `mlp split == v2 clip_to_split[clip_id]`.
- Restrict to the v2 comparison subset with `samples.jsonl` field `in_v2_window_clips == true`
  (or `v2_alignment.json.clip_table[].in_v2_window_clips`); `v2_clip_split` gives the v2 fold.
- Units differ (single-frame instances vs multi-frame windows); do not compare raw counts or the standardization constants one-to-one.
  v2 standardization was fit on its own window-point train set; these constants are NOT expected to match.

## Verification

Run:

```
python mlp_work/verify_mlp_dataset.py
```

Latest run: **PASS, 74/74 checks, 0 failed, 141.76 s** (report: `verification_report.json`).
It independently re-reads all 24,704 source JSONs and 24,704 YOLO label files, and checks:
row/label/meta counts, uniqueness/coverage of splits, no clip crosses splits, canonical row order,
label match to JSON behavior_id and YOLO class/bbox, valid-mask definition and all-zero invalid rows,
exact feature recomputation, train-only standardization, confidence handling, invalid audit, all manifest
counts, v2 fold alignment at clip and sample level, and SHA-256 of the 7 payload files.
The first verification run reported 2 failures caused by verifier-side bugs (wrong counter key; clip-table
range check compared in clip_id order instead of row order). Both were fixed in `verify_mlp_dataset.py`;
no data was changed. The PASS report above is from the patched rerun.

Re-build (writes the same files; deterministic):

```
python mlp_work/build_mlp_dataset.py
python mlp_work/verify_mlp_dataset.py
```

## Known risks / notes

- Keypoints are RTMPose pseudo-labels, not human ground truth; label noise propagates.
- Source folder split is frame-level and leaks across clips; it was not used.
- operation (523 samples, 9 clips overall) and tumble (359 samples, 6 clips) remain rare; val/test metrics have high variance (2 clips each).
- 161 invalid keypoints were zero-filled, not clipped; consume the mask channel (and confidence channel) in the model.
- 56 added clips mean any strict v2 comparison must filter by `in_v2_window_clips`.
- No model was trained here; run only a readiness smoke (real-data one-batch) before any formal training decision.
