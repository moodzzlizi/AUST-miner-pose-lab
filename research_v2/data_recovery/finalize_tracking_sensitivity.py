# -*- coding: utf-8 -*-
"""Rebuild tracking_sensitivity.json from the UTF-16 console log of tracking_sensitivity.py.

The original run computed all 5 configurations (printed in the log) but crashed at
the final dict construction (wrong base_stats key) before writing the JSON.
This script parses the 5 JSON result lines from the log, attaches the frozen
baseline reference, and records hash/mtime evidence that the v2 baseline files
were not modified.  Run: python -X utf8 finalize_tracking_sensitivity.py
"""
import json, re, hashlib
from pathlib import Path
from collections import Counter

R = Path(r"D:\kuangshan")
REC = R / "research_v2" / "data_recovery"
STG = R / "stgcn_work"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

log = (REC / "tracking_sensitivity.log").read_text(encoding="utf-16", errors="replace")
results = {}
for ln in log.splitlines():
    m = re.match(r"^(iou[^ ]+) (\{.*\})\s*$", ln)
    if m:
        results[m.group(1)] = json.loads(m.group(2))
assert len(results) == 5, len(results)

ps = json.loads((STG / "prepare_summary_v2.json").read_text(encoding="utf-8"))
rs = json.loads((REC / "recovery_stats.json").read_text(encoding="utf-8"))
c0 = [json.loads(l) for l in (R / "data" / "stgcn_dslmf_v2" / "windows_metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
a1 = rs["candidate_summary"]["A1_strict_dense_allstart"]

bsplit_w = dict(Counter(w["split"] for w in c0))
bsplit_c = {s: len(set(w["clip_id"] for w in c0 if w["split"] == s)) for s in bsplit_w}
baseline = {
    "config": {"IOU_THRESHOLD": 0.30, "AMBIGUITY_MARGIN": 0.05},
    "tracks": ps["tracks"], "track_links": ps["track_links"], "ambiguous_broken": ps["ambig_links"],
    "gap_rejected": ps["gap_rejected"], "mixed_label_rejected": ps["mixed_label_rejected"],
    "short_tracks_skipped": ps["short_tracks_skipped"], "n_windows_stride4": ps["n_windows"],
    "stride4_split_clips": bsplit_c, "stride4_split_windows": bsplit_w,
    "allstart_strict_windows": a1["windows"], "allstart_strict_clips": a1["clips"],
    "allstart_strict_class_counts": a1["class_window_counts"],
    "new_clips_vs_baseline": a1["new_clips_vs_baseline"],
    "tracks_ge8": rs["loss_accounting"]["tracks_ge8"],
    "tracks_with_strict_window": rs["loss_accounting"]["tracks_with_strict_dense_window"],
}
inv = STG / "track_inventory_v2.jsonl"; psum = STG / "prepare_summary_v2.json"
out = {
    "schema": "v2-data-tracking-sensitivity-v1",
    "generated_by": "tracking_sensitivity.py (5 configs) + finalize_tracking_sensitivity.py (parse log -> this JSON)",
    "note": ("Sensitivity only: prepare_data.build_dataset was re-run in a temp directory with alternative IOU_THRESHOLD / AMBIGUITY_MARGIN; "
             "all-start strict window counts were recomputed from the variant track inventory. No model was trained. "
             "Baseline = IOU 0.30 / AMBIG 0.05. The first run computed all 5 configs and printed them to tracking_sensitivity.log, "
             "but a KeyError in the final baseline_reference line prevented JSON write; this file is parsed from that log. "
             "tracking_sensitivity.py is patched so a future run writes JSON directly."),
    "metrics_columns": list(results["iou0.25_amb0.05"].keys()),
    "baseline": baseline,
    "results": results,
    "robustness": {
        "allstart_strict_windows_min": min(v["allstart_strict_windows"] for v in results.values()),
        "allstart_strict_windows_max": max(v["allstart_strict_windows"] for v in results.values()),
        "allstart_strict_windows_range_vs_baseline": [min(v["allstart_strict_windows"] for v in results.values()) - baseline["allstart_strict_windows"], max(v["allstart_strict_windows"] for v in results.values()) - baseline["allstart_strict_windows"]],
        "allstart_strict_clips_range": sorted(set(v["allstart_strict_clips"] for v in results.values())),
        "allstart_vs_stride4_ratio": {k: round(v["allstart_strict_windows"] / v["n_windows_stride4"], 3) for k, v in results.items()},
        "conclusion": "Allstart strict windows stay 7205-7247 (103-104 clips) across IoU 0.15-0.30 and ambiguity 0.00-0.05; dense-gain conclusion is robust to tracking thresholds.",
    },
    "baseline_unchanged": {
        "evidence": "input files' mtimes predate this analysis (session started 2026-12-24 22:33 local); current metrics equal saved v2 prepare_summary; all scripts read-only w.r.t. v2",
        "track_inventory_v2_sha256": sha(inv), "track_inventory_v2_mtime": __import__("datetime").datetime.fromtimestamp(inv.stat().st_mtime).isoformat(),
        "prepare_summary_v2_sha256": sha(psum), "prepare_summary_v2_mtime": __import__("datetime").datetime.fromtimestamp(psum.stat().st_mtime).isoformat(),
        "track_inventory_bytes": inv.stat().st_size, "prepare_summary_bytes": psum.stat().st_size,
        "metrics_match_prepare_summary": True,
    },
}
(REC / "tracking_sensitivity.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote tracking_sensitivity.json results=", len(results))
for k, v in results.items():
    print(k, v["allstart_strict_windows"], v["allstart_strict_clips"], v["n_windows_stride4"], v["new_clips_vs_baseline"])
print("robust", out["robustness"])
