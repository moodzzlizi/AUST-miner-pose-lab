#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a multi-page STGCN seed42 OOF error contact sheet (48 stratified cases).

Left panel: full frame with predicted bbox (red) and RTMPose-14 keypoints.
Right panel: bbox crop padded by 20%, same skeleton.
Selection is stratified (not random); see error_contact_sheet_index.csv.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
IMG_DIR = Path("D:/kuangshan/miner_behavior _data2023_yolo/images")
SK_DIR = Path("D:/kuangshan/rtmpose_skeleton/rtmpose_skeleton")
FONT_BD = "C:/Windows/Fonts/msyhbd.ttc"
FONT_RG = "C:/Windows/Fonts/msyh.ttc"

PAGE_W, PAGE_H = 1800, 1630
MARGIN = 18
HEADER_H = 68
GAP_X, GAP_Y = 14, 10
COLS, ROWS = 2, 3
PER_PAGE = COLS * ROWS
TILE_W = (PAGE_W - 2 * MARGIN - GAP_X) // COLS
TILE_H = (PAGE_H - 2 * MARGIN - HEADER_H - (ROWS - 1) * GAP_Y) // ROWS
SIDE_PAD = 4
FULL_W = 482
CROP_W = TILE_W - 2 * SIDE_PAD - FULL_W - 10
PANEL_H = 340

EDGES = [(13, 12), (13, 0), (0, 2), (2, 4), (13, 1), (1, 3), (3, 5),
         (0, 6), (6, 7), (7, 1), (6, 8), (8, 10), (7, 9), (9, 11)]

CAT_LABEL = {
    "A_major_highconf": "[A] major-class confusion: high confidence (conf >= 0.90)",
    "B_major_midconf": "[B] major-class confusion: mid confidence (0.50-0.90)",
    "C_rare_top": "[C] rare-class error: top-confidence within class",
    "C_rare_median": "[C] rare-class error: median confidence within class",
    "C_rare_low": "[C] rare-class error: lowest confidence within class",
    "D_lowconf_other": "[D] low-confidence error (< 0.50), common class",
    "E_allseeds_wrong": "[E] all three seeds wrong (robust error)",
    "F_seed_unstable": "[F] seed-unstable error (1-2 seeds correct)",
}

_fonts = {}

def F(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_BD if bold else FONT_RG, size)
    return _fonts[key]


# ----------------------------------------------------------------------------
# 1. stratified selection of 48 error cases (not a random sample)
# ----------------------------------------------------------------------------
e = pd.read_csv(OUT / "error_cases_stgcn_seed42_all758.csv").sort_values("priority_rank").reset_index(drop=True)
assert len(e) == 758

selected = []
used = set()
cat_counts = {}

def add(row, cat):
    wid = row.window_id
    if wid in used:
        return False
    used.add(wid)
    selected.append((row.copy(), cat))
    cat_counts[cat] = cat_counts.get(cat, 0) + 1
    return True

MAIN_PAIRS = [
    ("lean_against", "standing"), ("standing", "lean_against"),
    ("walking", "standing"), ("sitting", "lean_against"),
    ("standing", "walking"), ("lean_against", "sitting"),
]

# A. major pairs, high confidence: 2 highest-priority (conf>=.90) errors per pair
for a, b in MAIN_PAIRS:
    pool = e[(e.label_name == a) & (e.pred_name == b) & (e.model_conf >= 0.90)].sort_values("priority_rank")
    k = 0
    for _, r in pool.iterrows():
        if k >= 2:
            break
        if add(r, "A_major_highconf"):
            k += 1
    assert k == 2, (a, b, k)

# B. major pairs, mid confidence: per pair, highest-priority and median-priority
#    errors in 0.50 <= conf < 0.90.  Medians give a typical rather than extreme case.
for a, b in MAIN_PAIRS:
    pool = e[(e.label_name == a) & (e.pred_name == b) & (e.model_conf >= 0.50) & (e.model_conf < 0.90)].sort_values("priority_rank").reset_index(drop=True)
    picks = [pool.iloc[0], pool.iloc[len(pool) // 2]]
    k = 0
    for r in picks:
        if add(r, "B_major_midconf"):
            k += 1
    assert k == 2, (a, b, k)

# C. rare class: 3 per class (highest-priority, median-priority, lowest-priority)
for cls in ["operation", "stoop", "tumble", "climb_over"]:
    pool = e[e.label_name == cls].sort_values("priority_rank").reset_index(drop=True)
    for ix, cat in [(0, "C_rare_top"), (len(pool) // 2, "C_rare_median"), (len(pool) - 1, "C_rare_low")]:
        assert add(pool.iloc[ix], cat), (cls, ix)

# D. low-confidence errors (conf < .50) from common classes, distinct classes
pool = e[(e.model_conf < 0.5) & ~e.window_id.isin(used)].sort_values("priority_rank")
seen_cls = set()
for _, r in pool.iterrows():
    if cat_counts.get("D_lowconf_other", 0) >= 4:
        break
    if r.label_name in seen_cls:
        continue
    if add(r, "D_lowconf_other"):
        seen_cls.add(r.label_name)
assert cat_counts.get("D_lowconf_other", 0) == 4, cat_counts

# E. all-three-seeds-wrong (robust) errors at mid confidence, distinct confusion pairs
pool = e[e.all_seeds_wrong & (e.model_conf >= 0.5) & (e.model_conf < 0.9) & ~e.window_id.isin(used)].sort_values("priority_rank")
seen_pairs = set()
for _, r in pool.iterrows():
    if cat_counts.get("E_allseeds_wrong", 0) >= 4:
        break
    pair = (r.label_name, r.pred_name)
    if pair in seen_pairs:
        continue
    if add(r, "E_allseeds_wrong"):
        seen_pairs.add(pair)
assert cat_counts.get("E_allseeds_wrong", 0) == 4, cat_counts

# F. seed-unstable errors (1-2 seeds correct), alternating seed_n_correct 1 and 2
for snc in [1, 2, 1, 2]:
    pool = e[(e.seed_n_correct == snc) & ~e.window_id.isin(used)].sort_values("priority_rank")
    got = False
    for _, r in pool.iterrows():
        if add(r, "F_seed_unstable"):
            got = True
            break
    assert got, snc
assert cat_counts.get("F_seed_unstable", 0) == 4

assert len(selected) == 48, len(selected)
assert len({r.window_id for r, _ in selected}) == 48


# ----------------------------------------------------------------------------
# 2. render helpers
# ----------------------------------------------------------------------------
def fit_image(im, w, h):
    scale = min(w / im.width, h / im.height)
    nw = max(1, int(round(im.width * scale)))
    nh = max(1, int(round(im.height * scale)))
    r = im.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), (12, 12, 12))
    ox, oy = (w - nw) // 2, (h - nh) // 2
    canvas.paste(r, (ox, oy))
    return canvas, scale, ox, oy


def draw_skel(od, kp, scale, ox, oy, radius=4, line_w=3):
    pts = [(ox + float(kp[i, 0]) * scale, oy + float(kp[i, 1]) * scale) for i in range(14)]
    for a, b in EDGES:
        od.line([pts[a], pts[b]], fill=(0, 0, 0, 220), width=line_w + 3)
    for a, b in EDGES:
        od.line([pts[a], pts[b]], fill=(0, 255, 90, 255), width=line_w)
    for i, (x, y) in enumerate(pts):
        c = (255, 225, 0, 255) if float(kp[i, 2]) >= 0.5 else (255, 70, 70, 255)
        od.ellipse([x - radius - 1, y - radius - 1, x + radius + 1, y + radius + 1], fill=(0, 0, 0, 230))
        od.ellipse([x - radius, y - radius, x + radius, y + radius], fill=c)


def draw_tag(im, text):
    d = ImageDraw.Draw(im, "RGBA")
    f = F(14, True)
    tw = d.textlength(text, font=f)
    d.rectangle([5, 5, 5 + tw + 12, 5 + 22], fill=(0, 0, 0, 165))
    d.text((11, 6), text, font=f, fill=(255, 255, 255))


def pos_label(row):
    n = int(row.track_n_windows)
    p = int(row.window_pos_in_track)
    if n == 1:
        return "only"
    if p == 0:
        return "first"
    if p == n - 1:
        return "last"
    return "interior"


def render_tile(row, cat):
    tile = Image.new("RGB", (TILE_W, TILE_H), (248, 248, 245))
    d = ImageDraw.Draw(tile)
    d.rectangle([0, 0, TILE_W - 1, TILE_H - 1], outline=(206, 211, 216), width=1)

    # --- title line: TRUE xxx -> PRED yyy ... right-aligned confidence etc.
    x = SIDE_PAD + 2
    ty = 3
    segs = [
        (str(row.label_name), F(26, True), (0, 112, 60)),
        ("  →  ", F(24), (110, 110, 110)),
        (str(row.pred_name), F(26, True), (200, 45, 45)),
    ]
    for text, font, color in segs:
        d.text((x, ty), text, font=font, fill=color)
        x += d.textlength(text, font=font)
    right = "conf %.3f  ·  seeds %d/3  ·  tier %s  ·  rank %d" % (
        row.model_conf, int(row.seed_n_correct), str(row.priority_tier)[0], int(row.priority_rank))
    rw = d.textlength(right, font=F(21, True))
    d.text((TILE_W - SIDE_PAD - rw, ty + 3), right, font=F(21, True), fill=(25, 25, 25))

    # --- load image + skeleton instance
    img_path = IMG_DIR / str(row.center_split) / (str(row.center_stem) + ".jpg")
    sk_path = SK_DIR / str(row.center_split) / (str(row.center_stem) + ".json")
    im = Image.open(img_path).convert("RGB")
    with open(sk_path, encoding="utf-8") as f:
        skj = json.load(f)
    inst = skj["instances"][int(row.center_orig_index)]
    kp = np.asarray(inst["keypoints"], dtype=float)
    assert kp.shape == (14, 3), kp.shape
    bx1, by1, bx2, by2 = [float(v) for v in inst["bbox_xyxy"]]
    # sanity: bbox/mean-conf must agree with the audit table row
    assert abs((bx2 - bx1) - row.bbox_w) < 3.0 and abs((by2 - by1) - row.bbox_h) < 3.0, (row.window_id, bx2 - bx1, row.bbox_w)
    assert abs(float(kp[:, 2].mean()) - row.center_mean_conf) < 1e-3, (row.window_id, kp[:, 2].mean(), row.center_mean_conf)

    panel_y = 38

    # --- full frame panel
    full, sc, ox, oy = fit_image(im, FULL_W, PANEL_H)
    ov = Image.new("RGBA", (FULL_W, PANEL_H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rectangle([ox + bx1 * sc, oy + by1 * sc, ox + bx2 * sc, oy + by2 * sc], outline=(255, 45, 45, 255), width=3)
    draw_skel(od, kp, sc, ox, oy)
    full = Image.alpha_composite(full.convert("RGBA"), ov).convert("RGB")
    draw_tag(full, "full frame  %dx%d" % (im.width, im.height))

    # --- bbox crop panel (20% padding around the centre bbox)
    bw, bh = bx2 - bx1, by2 - by1
    cxi = max(0, int(math.floor(bx1 - 0.2 * bw)))
    cyi = max(0, int(math.floor(by1 - 0.2 * bh)))
    cxe = min(im.width, int(math.ceil(bx2 + 0.2 * bw)))
    cye = min(im.height, int(math.ceil(by2 + 0.2 * bh)))
    crop = im.crop((cxi, cyi, cxe, cye))
    cp, sc2, ox2, oy2 = fit_image(crop, CROP_W, PANEL_H)
    ov2 = Image.new("RGBA", (CROP_W, PANEL_H), (0, 0, 0, 0))
    od2 = ImageDraw.Draw(ov2)
    od2.rectangle([ox2 + (bx1 - cxi) * sc2, oy2 + (by1 - cyi) * sc2,
                   ox2 + (bx2 - cxi) * sc2, oy2 + (by2 - cyi) * sc2], outline=(255, 45, 45, 150), width=2)
    kp2 = kp.copy()
    kp2[:, 0] -= cxi
    kp2[:, 1] -= cyi
    r = 5 if sc2 > 0.5 else 4
    draw_skel(od2, kp2, sc2, ox2, oy2, radius=r, line_w=3)
    cp = Image.alpha_composite(cp.convert("RGBA"), ov2).convert("RGB")
    draw_tag(cp, "bbox crop (20%% pad)  x%.1f" % sc2)

    tile.paste(full, (SIDE_PAD, panel_y))
    tile.paste(cp, (SIDE_PAD + FULL_W + 10, panel_y))

    # --- metadata lines
    y = panel_y + PANEL_H + 5
    d.text((SIDE_PAD + 2, y), "clip %s · fold %s · %s · frame %s · track_len %df · track_windows %d · pos %s" % (
        row.clip_id, row.fold, row.window_id, int(row.center_frame_id), int(row.track_len),
        int(row.track_n_windows), pos_label(row)), font=F(15), fill=(30, 30, 30))
    y += 21
    d.text((SIDE_PAD + 2, y), "kp_conf mean %.2f / center %.2f · n_inst %d · iou %.2f · mean_disp %.2f / body_disp %.2f · lean %.1f°" % (
        row.mean_conf, row.center_mean_conf, int(row.n_instances_center), row.max_iou_other,
        row.mean_disp, row.mean_body_disp, row.torso_lean_deg), font=F(15), fill=(30, 30, 30))
    y += 21
    d.text((SIDE_PAD + 2, y), "area %.3f · aspect %.2f · seed_preds %s · all_seeds_wrong %s · near_switch %s" % (
        row.bbox_area_frac, row.bbox_aspect, row.seed_preds, bool(row.all_seeds_wrong), bool(row.near_label_switch)),
        font=F(15), fill=(30, 30, 30))
    y += 23
    d.text((SIDE_PAD + 2, y), CAT_LABEL.get(cat, cat), font=F(15, True), fill=(70, 70, 140))
    return tile


# ----------------------------------------------------------------------------
# 3. assemble pages
# ----------------------------------------------------------------------------
N_PAGES = int(math.ceil(len(selected) / PER_PAGE))
index_rows = []
page_files = []
for p in range(N_PAGES):
    page = Image.new("RGB", (PAGE_W, PAGE_H), (252, 252, 250))
    d = ImageDraw.Draw(page)
    ttl = "v2-audit · STGCN seed42 OOF error contact sheet — page %d/%d · 48 stratified cases from 758 errors (97 clips, 1936 windows)" % (p + 1, N_PAGES)
    d.text((MARGIN, 8), ttl, font=F(28, True), fill=(15, 15, 15))
    legend = "Left: full frame with red bbox + RTMPose-14 skeleton. Right: bbox crop, 20% pad. Green class = TRUE, red = PRED. Joints yellow if keypoint conf >= 0.5 else red. 'seeds' = seeds predicting the true class."
    d.text((MARGIN, 46), legend, font=F(15), fill=(85, 85, 85))
    d.text((MARGIN, PAGE_H - 20),
           "Stratified, not random: A major-pair high-conf · B major-pair mid-conf · C rare-class (top/median/low) · D low-conf common class · E all-seeds-wrong · F seed-unstable. Per-case data: error_contact_sheet_index.csv",
           font=F(13), fill=(110, 110, 110))

    for k in range(PER_PAGE):
        i = p * PER_PAGE + k
        if i >= len(selected):
            break
        row, cat = selected[i]
        slot = k + 1
        r_i, c_i = divmod(k, COLS)
        x = MARGIN + c_i * (TILE_W + GAP_X)
        y = MARGIN + HEADER_H + r_i * (TILE_H + GAP_Y)
        tile = render_tile(row, cat)
        page.paste(tile, (x, y))

        index_rows.append({
            "page": p + 1,
            "slot": slot,
            "row": r_i + 1,
            "col": c_i + 1,
            "selection_category": cat,
            "priority_rank": int(row.priority_rank),
            "priority_tier": row.priority_tier,
            "window_id": row.window_id,
            "clip_id": row.clip_id,
            "fold": int(row.fold),
            "true_label": row.label_name,
            "pred_label": row.pred_name,
            "model_conf": round(float(row.model_conf), 6),
            "seed_n_correct": int(row.seed_n_correct),
            "all_seeds_wrong": bool(row.all_seeds_wrong),
            "center_stem": row.center_stem,
            "center_split": row.center_split,
            "center_frame_id": int(row.center_frame_id),
            "center_orig_index": int(row.center_orig_index),
            "center_mean_conf": round(float(row.center_mean_conf), 4),
            "mean_conf": round(float(row.mean_conf), 4),
            "n_instances_center": int(row.n_instances_center),
            "mean_body_disp": round(float(row.mean_body_disp), 4),
            "torso_lean_deg": round(float(row.torso_lean_deg), 2),
            "near_label_switch": bool(row.near_label_switch),
            "image_relpath": "miner_behavior _data2023_yolo/images/%s/%s.jpg" % (row.center_split, row.center_stem),
            "skeleton_relpath": "rtmpose_skeleton/rtmpose_skeleton/%s/%s.json" % (row.center_split, row.center_stem),
        })

    fn = "error_contact_sheet_page%02d_of%02d.jpg" % (p + 1, N_PAGES)
    page.save(OUT / fn, quality=90, subsampling=0, optimize=True)
    page_files.append(fn)
    print("wrote", fn, page.size)

idx = pd.DataFrame(index_rows)
idx.to_csv(OUT / "error_contact_sheet_index.csv", index=False, encoding="utf-8-sig")

manifest = {
    "title": "STGCN seed42 OOF error contact sheet (v2 test, 97 clips, 1936 windows, 758 errors)",
    "model": "stgcn official 3-fold seed42 OOF predictions on v2 test (the 1936 canonical windows)",
    "cases_rendered": len(selected),
    "pages": N_PAGES,
    "per_page": PER_PAGE,
    "total_errors": 758,
    "selection_is_random": False,
    "selection_strategy": {
        "A_major_highconf": "2 highest-priority errors (conf>=0.90) for each of 6 major confusion pairs",
        "B_major_midconf": "per major pair: highest-priority and median-priority error with 0.50<=conf<0.90 (2 per pair)",
        "C_rare_class": "per rare class (operation, stoop, tumble, climb_over): highest-priority, median-priority and lowest-priority error (3 each)",
        "D_lowconf_other": "4 errors with model_conf<0.50 from common classes, distinct true classes",
        "E_allseeds_wrong": "4 all-three-seeds-wrong errors with 0.50<=conf<0.90, distinct confusion pairs",
        "F_seed_unstable": "4 errors where 1 or 2 of 3 seeds are correct, alternating",
    },
    "category_counts": {k: int(v) for k, v in cat_counts.items()},
    "page_files": page_files,
    "index_file": "error_contact_sheet_index.csv",
    "render_notes": {
        "left_panel": "full frame + red predicted bbox (from RTMPose JSON instance bbox_xyxy) + skeleton",
        "right_panel": "bbox crop padded 20% on each side (clamped to image), same skeleton",
        "joint_colors": "yellow if keypoint score>=0.5; red if lower",
        "skeleton_edges_neck13": EDGES,
        "skeleton_keypoints": "14 keypoints from rtmpose_skeleton JSON instances[center_orig_index].keypoints",
        "verification": "per-tile assertions: bbox_w/h match audit table (<3px), kp score mean == center_mean_conf (<1e-3)",
    },
}
with open(OUT / "error_contact_sheet_manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print("selection by category:", cat_counts)
print("tier counts:", idx.priority_tier.value_counts().to_dict())
print("true-class counts:", idx.true_label.value_counts().to_dict())
print("pair counts:", idx.groupby(["true_label", "pred_label"]).size().sort_values(ascending=False).to_dict())
print("conf range:", idx.model_conf.min(), idx.model_conf.max())
print("seed_n_correct:", idx.seed_n_correct.value_counts().to_dict())
print("conf quantiles:", idx.model_conf.quantile([0, .25, .5, .75, 1]).round(3).to_dict())
