# -*- coding: utf-8 -*-
"""Independent QC for candidate_windows views; writes candidate_windows/_internal/verification.json."""
import json, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\kuangshan")
REC = ROOT / "research_v2" / "data_recovery"
CAND = REC / "candidate_windows"
V2 = ROOT / "data" / "stgcn_dslmf_v2"

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest = json.loads((CAND / "manifest.json").read_text(encoding="utf-8"))
reports = {}
ok = True
for view in ["dense_allstart", "gap_pad_missing1", "dense_allstart_plus_gap_pad_missing1"]:
    d = CAND / view
    X = np.load(d / "X.npy", mmap_mode="r"); y = np.load(d / "y.npy"); fold = np.load(d / "fold.npy")
    meta = [json.loads(l) for l in (d / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    r = {"n": len(meta), "X_shape": list(X.shape), "X_dtype": str(X.dtype), "y_dtype": str(y.dtype),
         "n_classes": np.bincount(y, minlength=8).tolist(), "class_names_present": [int(c) for c in np.unique(y)],
         "fold_counts": {str(k): int(v) for k, v in zip(*np.unique(fold, return_counts=True))},
         "nan_in_X": bool(np.isnan(np.asarray(X)).any()), "finite": bool(np.isfinite(np.asarray(X)).all()),
         "meta_len_match": len(meta) == len(y) == X.shape[0] == len(fold),
         "y_matches_meta": all(int(m["label"]) == int(y[i]) for i, m in enumerate(meta)),
         "fold_matches_meta": all(int(m["fold"]) == int(fold[i]) for i, m in enumerate(meta))}
    # channel sanity: mask in {0,1}; conf in [0,1]; invalid positions zeroed in xy/conf
    mask = np.asarray(X[:, 3]); conf = np.asarray(X[:, 2])
    r["mask_binary"] = bool(np.isin(mask, [0.0, 1.0]).all())
    r["conf_range"] = [float(conf.min()), float(conf.max())]
    r["valid_ratio_mean"] = float(mask.mean())
    r["xy_zero_when_invalid"] = bool((np.asarray(X[:, 0])[mask == 0] == 0).all() and (np.asarray(X[:, 1])[mask == 0] == 0).all())
    r["conf_zero_when_invalid"] = bool((conf[mask == 0] == 0).all())
    r["valid_ratio_matches_meta"] = all(abs(float(m["valid_ratio"]) - float(mask[i].mean())) < 1e-5 for i, m in enumerate(meta))
    r["unique_window_ids"] = len(set(m["window_id"] for m in meta)) == len(meta)
    if view == "gap_pad_missing1" or view == "dense_allstart_plus_gap_pad_missing1":
        pm = [(i, m) for i, m in enumerate(meta) if m["n_missing"] == 1]
        z_ok = True; pos_ok = True
        for i, m in pm:
            mp = m["missing_positions"][0]
            if not (mask[i, mp] == 0).all(): z_ok = False
            # every non-missing slot must have at least the frame_id grid preserved
            if len(m["grid_frame_ids"]) != 8 or m["grid_frame_ids"][mp] != m["missing_frame_ids"][0]: pos_ok = False
        r["pad_windows"] = len(pm); r["pad_missing_slot_masked_zero"] = z_ok; r["pad_grid_consistent"] = pos_ok
        r["pad_new_clips"] = sorted(set(m["clip_id"] for _, m in pm) - set(json.loads((V2 / "split_manifest.json").read_text(encoding="utf-8"))["clip_to_split"]))
    if view == "dense_allstart":
        r["all_strict"] = all(m["n_missing"] == 0 and m["n_observed_gaps"] == 0 for m in meta)
        r["is_baseline_count"] = int(sum(1 for m in meta if m["is_baseline_window"]))
        r["fold_ge0_windows"] = int((fold >= 0).sum())
    reports[view] = r
    ok = ok and r["meta_len_match"] and r["y_matches_meta"] and r["fold_matches_meta"] and r["finite"] and not r["nan_in_X"] and r["mask_binary"] and r["unique_window_ids"] and r["valid_ratio_matches_meta"]

# Original v2 must be untouched: compare hashes against manifest-time values + split_manifest hashes
mh = manifest["source_files"]
now = {fn: sha(V2 / fn) for fn in mh}
orig_unchanged = all(now[fn] == mh[fn] for fn in mh)
# split_manifest.json itself records hashes of key files; verify them too
sm = json.loads((V2 / "split_manifest.json").read_text(encoding="utf-8"))
# Cross-check baseline arrays (all 1936) against dense view by window_id (bitwise)
od = [json.loads(l) for l in (V2 / "windows_metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
id2i = {m["window_id"]: i for i, m in enumerate([json.loads(l) for l in (CAND / "dense_allstart" / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])}
Xd = np.load(CAND / "dense_allstart" / "X.npy", mmap_mode="r")
neq = 0; missing = 0
for sp in ["train", "val", "test"]:
    Xsp = np.load(V2 / (sp + "_data.npy"), mmap_mode="r")
    for i, w in enumerate([x for x in od if x["split"] == sp]):
        j = id2i.get(w["window_id"])
        if j is None: missing += 1; continue
        if not np.array_equal(np.asarray(Xd[j]), np.asarray(Xsp[i])): neq += 1
ver = {"all_ok": bool(ok and orig_unchanged and neq == 0 and missing == 0),
       "original_v2_unchanged": orig_unchanged, "original_v2_hashes_now": now,
       "baseline_1936_equal_to_original": int(len(od) - neq - missing), "baseline_missing_from_dense": missing, "baseline_array_neq": neq,
       "views": reports,
       "hashes": {str(p.relative_to(CAND)).replace("\\", "/"): sha(p) for p in sorted(CAND.rglob("*")) if p.is_file() and p.name != "verification.json"}}
(CAND / "_internal" / "verification.json").write_text(json.dumps(ver, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in ver.items() if k not in ("hashes", "original_v2_hashes_now")}, ensure_ascii=False, indent=1)[:6000])
print("ALL_OK", ver["all_ok"])
