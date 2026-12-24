# -*- coding: utf-8 -*-
"""Assemble summary.json for v2 data-recovery (task-15) from source JSONs + view metadata.
Asserts every headline number used in report.md.  Run: python -X utf8 assemble_summary.py
"""
import json, collections, datetime
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\kuangshan")
REC = ROOT / "research_v2" / "data_recovery"
CW = REC / "candidate_windows"
DATA = ROOT / "data" / "stgcn_dslmf_v2"
CLASSES = ["walking", "sitting", "standing", "operation", "stoop", "lean_against", "tumble", "climb_over"]


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def clsvec(recs):
    return np.bincount([r["label"] for r in recs], minlength=8).tolist()


def coverage(recs):
    return [len(set(r["clip_id"] for r in recs if r["label"] == i)) for i in range(8)]


def summarize(name, recs):
    return {
        "name": name,
        "windows": len(recs),
        "clips": len(set(r["clip_id"] for r in recs)),
        "class_window_counts": clsvec(recs),
        "class_clip_coverage": coverage(recs),
        "ratio_vs_C0": round(len(recs) / 1936, 3),
    }


rs = json.loads((REC / "recovery_stats.json").read_text(encoding="utf-8"))
ver = json.loads((CW / "_internal" / "verification.json").read_text(encoding="utf-8"))
ts = json.loads((REC / "tracking_sensitivity.json").read_text(encoding="utf-8"))
man = json.loads((CW / "manifest.json").read_text(encoding="utf-8"))
cv = json.loads((ROOT / "stgcn_work" / "tuning_v3" / "cv_folds.json").read_text(encoding="utf-8"))["clip_to_fold"]
pf = json.loads((ROOT / "research_v2" / "protocol" / "mlp_folds.json").read_text(encoding="utf-8"))
pcf = pf.get("clip_to_fold", pf)

c0 = load_jsonl(DATA / "windows_metadata.jsonl")
dense = load_jsonl(CW / "dense_allstart" / "metadata.jsonl")
pad = load_jsonl(CW / "gap_pad_missing1" / "metadata.jsonl")
comb = load_jsonl(CW / "dense_allstart_plus_gap_pad_missing1" / "metadata.jsonl")

# ---- baseline verdict checks ------------------------------------------------
assert len(c0) == 1936 and len(set(r["clip_id"] for r in c0)) == 97
assert all(r["clip_id"] in cv for r in c0)
f0 = [cv[r["clip_id"]] for r in c0]
assert collections.Counter(f0) == {0: 650, 1: 639, 2: 647}
assert collections.Counter(r["split"] for r in c0) == {"train": 1380, "val": 267, "test": 289}
assert ver["all_ok"] is True and ver["original_v2_unchanged"] is True
assert ver["baseline_1936_equal_to_original"] == 1936 and ver["baseline_array_neq"] == 0 and ver["baseline_missing_from_dense"] == 0

D97 = [r for r in dense if r["fold"] >= 0]
P97 = [r for r in pad if r["fold"] >= 0]
AP97 = [r for r in comb if r["fold"] >= 0]
GAPINT = [r for r in pad if r["fold"] >= 0 and r["n_observed_gaps"] == 1]
D97GAP = D97 + GAPINT

assert len(D97) == 7195 and len(P97) == 1351 and len(AP97) == 8546 and len(GAPINT) == 519 and len(D97GAP) == 7714
assert clsvec(D97) == [730, 1363, 3457, 122, 207, 1090, 190, 36]
assert clsvec(AP97) == [908, 1584, 4050, 139, 274, 1342, 206, 43]
assert coverage(D97) == [54, 31, 66, 5, 17, 47, 3, 5]
assert coverage(AP97) == [59, 33, 68, 6, 20, 49, 3, 6]
assert clsvec(D97GAP) == [798, 1434, 3710, 129, 234, 1171, 199, 39]
assert coverage(D97GAP) == [57, 32, 67, 6, 18, 48, 3, 5]
assert clsvec(P97) == [178, 221, 593, 17, 67, 252, 16, 7]

existing97_subsets = []
for nm, recs in [("C0_baseline_strict_stride4", c0), ("D97_dense_allstart_fold_ge0", D97),
                 ("P1-97_gap_pad_missing1_fold_ge0", P97), ("AP1-97_combined_fold_ge0", AP97),
                 ("D97_plus_gap_int_519", D97GAP)]:
    s = summarize(nm, recs)
    s["fold_windows"] = {str(f): sum(1 for r in recs if (cv[r["clip_id"]] if nm.startswith("C0") else r["fold"]) == f) for f in (0, 1, 2)}
    s["fold_clips"] = {str(f): len(set(r["clip_id"] for r in recs if (cv[r["clip_id"]] if nm.startswith("C0") else r["fold"]) == f)) for f in (0, 1, 2)}
    existing97_subsets.append(s)

# ---- fold table including protocol-fold 103-clip extension -----------------
fold_table = []
fold_table.append({"set": "C0_baseline", "fold_windows": [650, 639, 647], "fold_clips": [33, 32, 32], "total": 1936})
for nm, recs in [("D97", D97), ("P1-97", P97), ("AP1-97", AP97)]:
    fw = [sum(1 for r in recs if r["fold"] == f) for f in (0, 1, 2)]
    fc = [len(set(r["clip_id"] for r in recs if r["fold"] == f)) for f in (0, 1, 2)]
    fold_table.append({"set": nm, "fold_windows": fw, "fold_clips": fc, "total": sum(fw)})
proc = [r for r in dense]
assert all(r["clip_id"] in pcf for r in proc)
pfw = [sum(1 for r in proc if pcf[r["clip_id"]] == f) for f in (0, 1, 2)]
pfc = [len(set(r["clip_id"] for r in proc if pcf[r["clip_id"]] == f)) for f in (0, 1, 2)]
assert pfw == [2421, 2313, 2471] and pfc == [39, 32, 32]
fold_table.append({"set": "103clip_protocol_fold_dense", "fold_windows": pfw, "fold_clips": pfc, "total": sum(pfw)})

# ---- gap pad composition ---------------------------------------------------
pos = collections.Counter(tuple(r["missing_positions"]) for r in pad)
interior = [r for r in pad if r["n_observed_gaps"] == 1]
boundary = [r for r in pad if r["n_observed_gaps"] == 0]
vrs = [r["valid_ratio"] for r in pad]
unique_gap_facts = set((r["track_id"], r["missing_frame_ids"][0]) for r in pad)
assert len(pad) == 1376 and len(interior) == 527 and len(boundary) == 849 and len(unique_gap_facts) == 868
assert pos[(0,)] == 359 and pos[(7,)] == 490 and len(pos) == 8
gap_pad_composition = {
    "total_windows": 1376, "total_clips": len(set(r["clip_id"] for r in pad)),
    "missing_slots_hist": {"1": 1376},
    "interior_single_gap": {"windows": 527, "clips": len(set(r["clip_id"] for r in interior)),
                             "unique_gap_facts": len(set((r["track_id"], r["missing_frame_ids"][0]) for r in interior)),
                             "class_window_counts": clsvec(interior),
                             "class_clip_coverage": coverage(interior)},
    "boundary_pad": {"windows": 849, "clips": len(set(r["clip_id"] for r in boundary)),
                      "missing_first": 359, "missing_last": 490,
                      "unique_boundary_facts": len(set((r["track_id"], r["missing_frame_ids"][0]) for r in boundary)),
                      "class_window_counts": clsvec(boundary), "class_clip_coverage": coverage(boundary)},
    "missing_position_counts": {str(k[0]): v for k, v in sorted(pos.items())},
    "center_frame_observed": sum(1 for r in pad if r["center_frame_observed"]),
    "center_frame_missing": sum(1 for r in pad if not r["center_frame_observed"]),
    "valid_ratio_mean": round(float(np.mean(vrs)), 4),
    "valid_ratio_quantiles_0_25_50_75_100": [float(x) for x in np.percentile(vrs, [0, 25, 50, 75, 100])],
    "unique_missing_frame_facts": len(unique_gap_facts),
    "windows_per_missing_fact": round(len(pad) / len(unique_gap_facts), 2),
    "97clip_subset_windows": len(P97),
    "note": "P1 slots: missing positions 0/7 are boundary; one missing slot each; 4 channels zero, valid_mask=0; no interpolation.",
}

# ---- candidate matrix from recovery_stats ----------------------------------
cand = []
for k, v in rs["candidate_summary"].items():
    cand.append({"candidate": k, "windows": v["windows"], "clips": v["clips"],
                 "new_clips": v["new_clips_vs_baseline"], "n_new_clips": v["n_new_clips_vs_baseline"],
                 "windows_in_baseline_97clips": v["windows_in_baseline_97clips"],
                 "windows_in_new_clips": v["windows_in_new_clips"],
                 "class_window_counts": v["class_window_counts"],
                 "class_clip_coverage": v.get("class_clip_coverage")})
assert len(cand) >= 24
by_name = {c["candidate"]: c for c in cand}
assert by_name["C0_baseline_strict_stride4"]["windows"] == 1936
assert by_name["A1_strict_dense_allstart"]["windows"] == 7205
assert by_name["P1_gap_pad_missing1"]["windows"] == 1376
assert by_name["PKG_AP1_strict_dense+gap_pad_missing1"]["windows"] == 8581

# ---- tracking sensitivity rows ---------------------------------------------
def ts_row(label, r):
    return {"label": label, "config": r.get("config", {"IOU_THRESHOLD": 0.30, "AMBIGUITY_MARGIN": 0.05}),
            "tracks": r["tracks"], "track_links": r["track_links"], "ambiguous_broken": r["ambiguous_broken"],
            "gap_rejected": r["gap_rejected"], "mixed_label_rejected": r["mixed_label_rejected"],
            "short_tracks_skipped": r["short_tracks_skipped"], "stride4_windows": r["n_windows_stride4"],
            "allstart_strict_windows": r["allstart_strict_windows"], "allstart_strict_clips": r["allstart_strict_clips"],
            "allstart_class_counts": r["allstart_strict_class_counts"], "new_clips": r["new_clips_vs_baseline"],
            "ratio_allstart_over_stride4": round(r["allstart_strict_windows"] / r["n_windows_stride4"], 3),
            "stride4_split_windows": r.get("stride4_split_windows"),
            "tracks_ge8": r.get("tracks_ge8"), "tracks_with_strict_window": r.get("tracks_with_strict_window")}
ts_rows = [ts_row("baseline_iou0.30_amb0.05", ts["baseline"])] + [ts_row(k, v) for k, v in ts["results"].items()]
assert ts_rows[0]["allstart_strict_windows"] == 7205 and ts_rows[0]["stride4_windows"] == 1936
assert min(r["allstart_strict_windows"] for r in ts_rows[1:]) == 7205
assert max(r["allstart_strict_windows"] for r in ts_rows[1:]) == 7247

views_summary = {}
for k, v in man["views"].items():
    views_summary[k] = dict(v)
    views_summary[k]["X_shape"] = ver["views"][k]["X_shape"]
    views_summary[k]["path"] = str(CW / k)
views_summary["dense_allstart"]["fold_ge0_windows"] = len(D97)
views_summary["gap_pad_missing1"]["fold_ge0_windows"] = len(P97)
views_summary["dense_allstart_plus_gap_pad_missing1"]["fold_ge0_windows"] = len(AP97)

out = {
    "schema": "v2-data-recovery-summary-v1",
    "task_id": "task-15", "owner": "v2-data",
    "generated_local": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "headline": "D97 (dense_allstart fold>=0: 7195 windows / 97 clips / 3.72x) is the primary controlled add-on candidate; AP1-97 (8546 / 97 / 4.41x) second, mask-aware only. Not trained.",
    "recommendation": {
        "primary": "D97: candidate_windows/dense_allstart filtered fold>=0",
        "secondary": "AP1-97: candidate_windows/dense_allstart_plus_gap_pad_missing1 filtered fold>=0",
        "tier3": "AP12-97 (9726 windows, 5.02x; not materialized)",
        "optional": "D97 + interior gap pad (n_observed_gaps==1) = 7714 windows (3.98x)",
        "extension_103clip": "dense_allstart all 7205/103 with protocol fold (fold0 2421, fold1 2313, fold2 2471); report separately; new 6 clips all in fold0",
        "not_recommended_as_primary": ["G1-G4 gap_obs (compresses time axis)", "M1-M6 mixed label rules (tumble clip coverage 0)", "P3 all-gap pad (2015 windows missing 7 slots)", "tracking retune", "A4/new-clip-only (10 windows)"],
        "caveat": "B0 has no mask gating: pad zeros would be read as mean pose; use T1 for B0 and T2 only with mask-aware C1/C2.",
        "fairness_check": "also report OOF Macro-F1 on the C0 1936-window intersection in addition to all D97 windows, because D97 val composition changes",
    },
    "baseline": {"frozen_stgcn_aug_oof": {"acc_mean": 61.36, "acc_std": 1.46, "macro_f1_mean": 37.98, "macro_f1_std": 1.29},
                  "windows": 1936, "clips": 97, "fold_windows": [650, 639, 647], "fold_clips": [33, 32, 32],
                  "split_windows": {"train": 1380, "val": 267, "test": 289}},
    "loss_accounting_core": {k: rs["loss_accounting"][k] for k in
        ["raw_clips", "raw_files_seen", "clips_with_baseline_windows", "clips_without_baseline_windows",
         "no_window_causes", "tracks_total", "tracks_lt8", "tracks_ge8", "tracks_with_baseline_window",
         "baseline_slice_attempts", "rejected_stride4_slices_gap", "rejected_stride4_slices_mixed"]},
    "existing97_subsets": existing97_subsets,
    "fold_table": fold_table,
    "fold_effects_existing97": rs["fold_effects_existing97"],
    "gap_pad_composition": gap_pad_composition,
    "candidate_matrix": cand,
    "tracking_sensitivity": {"rows": ts_rows, "robustness": ts["robustness"], "baseline_unchanged": ts["baseline_unchanged"]},
    "dense_dominance": rs["dense_dominance"],
    "views": views_summary,
    "verification": {"all_ok": ver["all_ok"], "original_v2_unchanged": ver["original_v2_unchanged"],
                     "baseline_1936_equal_to_original": ver["baseline_1936_equal_to_original"],
                     "baseline_missing_from_dense": ver["baseline_missing_from_dense"],
                     "baseline_array_neq": ver["baseline_array_neq"],
                     "original_v2_hashes_now": ver["original_v2_hashes_now"]},
    "decisions_needed": [
        "Confirm 97-clip universe for primary comparison; 103-clip extension must use protocol fold and be reported separately.",
        "Training owner runs D97 seed42 3-fold with frozen STGCN AUG config; then AP1-97 only with mask-aware C1/C2.",
        "Confirm PAD semantics (valid_mask=0; 4 channels zero) with model owner before AP1-97.",
        "Confirm metric reporting: full D97 OOF Macro-F1 plus C0-1936-intersection paired check; old test never used for selection.",
    ],
    "limitations": [
        "No training was run; all gate claims remain untested.",
        "D97 val composition differs from C0 (3.72x windows; rare-class support grows, e.g. fold0 tumble 36->137); report intersection metric too.",
        "Stride-1 windows overlap; not independent samples; use clip-level bootstrap for CI.",
        "33 short-track clips cannot be recovered without changing T; new 6 clips give only 10 windows.",
        "P1 is 849 boundary-pad + 527 interior-gap windows; valid_ratio mean 0.8746; zero-filled missing slots equal train-mean pose in standardized space.",
        "G/M candidates change temporal semantics or label rules and are not directly comparable to C0.",
        "Tracking sensitivity is count-only (no retraining) and changes baseline stride4 splits when thresholds move.",
    ],
    "files": ["report.md", "summary.json", "recovery_stats.json", "clip_recovery_table.csv",
              "candidate_windows/", "analyze_recovery.py", "build_candidate_views.py",
              "verify_recovery.py", "tracking_sensitivity.py", "finalize_tracking_sensitivity.py", "assemble_summary.py"],
}

(REC / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote summary.json", len(json.dumps(out)), "chars")
for s in existing97_subsets:
    print(s["name"], s["windows"], s["clips"], s["class_window_counts"], s["class_clip_coverage"], s["fold_windows"])
print(fold_table)
print("gap", gap_pad_composition["interior_single_gap"], gap_pad_composition["boundary_pad"])
print("ts rows", [(r["label"], r["allstart_strict_windows"]) for r in ts_rows])
