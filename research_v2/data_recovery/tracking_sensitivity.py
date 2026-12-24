# -*- coding: utf-8 -*-
"""Tracking-parameter sensitivity for v2 data-recovery analysis.
Read-only w.r.t. original data: redirects prepare_data output paths into a temp dir.
"""
import importlib.util, json, sys, time, tempfile, shutil, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\kuangshan")
REC = ROOT / "research_v2" / "data_recovery"
STG = ROOT / "stgcn_work"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

orig_inv = sha(STG / "track_inventory_v2.jsonl")
orig_sum = sha(STG / "prepare_summary_v2.json")

spec = importlib.util.spec_from_file_location("prepare_data_orig", str(STG / "prepare_data.py"))
pd = importlib.util.module_from_spec(spec); spec.loader.exec_module(pd)

CONFIGS = [
    ("iou0.25_amb0.05", dict(IOU_THRESHOLD=0.25, AMBIGUITY_MARGIN=0.05)),
    ("iou0.20_amb0.05", dict(IOU_THRESHOLD=0.20, AMBIGUITY_MARGIN=0.05)),
    ("iou0.15_amb0.05", dict(IOU_THRESHOLD=0.15, AMBIGUITY_MARGIN=0.05)),
    ("iou0.30_amb0.00", dict(IOU_THRESHOLD=0.30, AMBIGUITY_MARGIN=0.00)),
    ("iou0.30_amb0.02", dict(IOU_THRESHOLD=0.30, AMBIGUITY_MARGIN=0.02)),
]

base_clips = set()
for line in (ROOT / "data" / "stgcn_dslmf_v2" / "windows_metadata.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        base_clips.add(json.loads(line)["clip_id"])
base_stats = json.loads((REC / "recovery_stats.json").read_text(encoding="utf-8"))

def allstart_from_inventory(inv_path):
    win = 0; cov = set(); cc = np.zeros(8, dtype=np.int64); gap_rej = 0; mix_rej = 0; short = 0; tracks_ge8 = 0; tracks_any = 0; trk_win = 0
    for line in Path(inv_path).read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        t = json.loads(line); tracks_any += 1
        fr = t["frames"]; lb = t["labels"]; vr = t["valid_ratio"]; L = len(fr)
        if L < 8: short += 1; continue
        tracks_ge8 += 1; got = False
        for s in range(0, L - 7):
            dd = np.diff(fr[s:s+8])
            if not (dd == 1).all(): gap_rej += 1; continue
            l = lb[s:s+8]
            if any(x != l[0] for x in l): mix_rej += 1; continue
            if np.mean(vr[s:s+8]) <= 0: continue
            win += 1; cov.add(t["clip_id"]); cc[l[0]] += 1; got = True
        trk_win += int(got)
    return dict(allstart_strict_windows=int(win), allstart_strict_clips=len(cov), allstart_strict_class_counts=cc.tolist(),
                allstart_gap_rej=int(gap_rej), allstart_mixed_rej=int(mix_rej),
                new_clips_vs_baseline=sorted(cov - base_clips), tracks_any=int(tracks_any), tracks_ge8=int(tracks_ge8), tracks_with_strict_window=int(trk_win))

results = {}
for name, cfg in CONFIGS:
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="v2sens_"))
    try:
        old = {k: getattr(pd, k) for k in cfg}
        for k, v in cfg.items(): setattr(pd, k, v)
        pd.__file__ = str(tmp / "prepare_data.py")
        tiny = pd.build_dataset(tmp / "out", write=False)
        inv = tmp / "track_inventory_v2.jsonl"
        a = allstart_from_inventory(inv)
        metrics = dict(tracks=int(tiny.get("tracks", -1)), track_links=int(tiny.get("track_links", -1)),
                       ambiguous_broken=int(tiny.get("ambig_links", -1)), gap_rejected=int(tiny.get("gap_rejected", -1)),
                       mixed_label_rejected=int(tiny.get("mixed_label_rejected", -1)), short_tracks_skipped=int(tiny.get("short_tracks_skipped", -1)),
                       n_windows_stride4=int(tiny.get("n_windows", -1)))
        ss = tiny.get("split_summary", {})
        metrics["stride4_split_clips"] = {k: len(v.get("clip_ids", [])) for k, v in ss.items()}
        metrics["stride4_split_windows"] = {k: v.get("windows") for k, v in ss.items()}
        # per-clip stride4 window counts distribution
        wc = {}
        for line in (tmp / "out" / "windows_metadata.jsonl").read_text(encoding="utf-8").splitlines():
            wc[json.loads(line)["clip_id"]] = wc.get(json.loads(line)["clip_id"], 0) + 1
        vv = sorted(wc.values())
        metrics["stride4_clip_window_count_quantiles_0_50_90_100"] = [int(vv[0]), int(np.percentile(vv,50)), int(np.percentile(vv,90)), int(vv[-1])]
        metrics.update(a)
        results[name] = dict(config=cfg, elapsed_s=round(time.time()-t0, 1), **metrics)
        print(name, json.dumps(results[name], ensure_ascii=False), flush=True)
        for k, v in old.items(): setattr(pd, k, v)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

out = dict(note="Tracking-parameter sensitivity: rerun prepare_data.build_dataset with alternative IOU_THRESHOLD / AMBIGUITY_MARGIN into a temp dir; all-start strict window counts computed from the variant track inventory. Baseline is IOU 0.30 / AMBIG 0.05 (see recovery_stats.json).",
           configs={k: v["config"] for k, v in results.items()}, results=results,
           baseline_unchanged=dict(track_inventory_v2=sha(STG / "track_inventory_v2.jsonl") == orig_inv, prepare_summary_v2=sha(STG / "prepare_summary_v2.json") == orig_sum),
           baseline_reference=dict(tracks=1908, track_links=26376, n_windows=1936))
# NOTE: first run crashed here on a bad key (base_stats["tracks"]); 5 configs were already printed to
# tracking_sensitivity.log. finalize_tracking_sensitivity.py rebuilds the JSON; this patched line lets a rerun write it directly.
(REC / "tracking_sensitivity.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("BASELINE_UNCHANGED", out["baseline_unchanged"])
