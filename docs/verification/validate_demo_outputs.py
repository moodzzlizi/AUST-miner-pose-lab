"""Validate the photo/video CLI outputs for demo acceptance (CPU only)."""
from __future__ import annotations

import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
PHOTO = BASE / "cli_acceptance" / "photo_result.json"
VIDEO = BASE / "cli_acceptance" / "video_result.json"
OUT = BASE / "validation_checks.json"

records = []


def check(name, condition, detail=""):
    records.append({"name": name, "passed": bool(condition), "detail": detail})
    if not condition:
        print("FAIL", name, detail)


def finite(obj):
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(finite(v) for v in obj.values())
    if isinstance(obj, list):
        return all(finite(v) for v in obj)
    return True


def expected_level(score, thresholds):
    if score < thresholds["low"]:
        return "low"
    if score < thresholds["medium"]:
        return "medium"
    if score < thresholds["high"]:
        return "high"
    return "critical"


p = json.loads(PHOTO.read_text(encoding="utf-8"))
v = json.loads(VIDEO.read_text(encoding="utf-8"))

check("photo: all numeric finite", finite(p))
check("video: all numeric finite", finite(v))
check("photo: schema/mode", p.get("schema_version") == "miner-demo-1.0" and p.get("mode") == "photo")
check("photo: completed with 2 persons", p.get("status") == "completed" and len(p["photo"]["persons"]) == 2)
check("photo: 8 classes / 14 keypoints / 14 edges", len(p["class_names"]) == 8 and len(p["keypoint_names"]) == 14 and len(p["skeleton_edges"]) == 14)
check("photo: risk policy not validated", p["risk_policy"]["validated"] is False)
w = p["risk_policy"]["weights"]
pweights = [w[c] for c in p["class_names"]]
for i, person in enumerate(p["photo"]["persons"]):
    b = person["behavior"]
    probs = b["probabilities"]
    check(f"photo p{i}: 8 probabilities sum to 1", len(probs) == 8 and all(q >= 0 for q in probs) and abs(sum(probs) - 1.0) < 1e-5, str(sum(probs)))
    check(f"photo p{i}: argmax = class_id", max(range(8), key=lambda j: probs[j]) == b["class_id"])
    check(f"photo p{i}: probability matches vector", abs(probs[b["class_id"]] - b["probability"]) < 1e-7)
    check(f"photo p{i}: is_temporal false", b["is_temporal"] is False)
    expected = round(100.0 * sum(q * wt for q, wt in zip(probs, pweights)), 3)
    rr = person["risk"]
    check(f"photo p{i}: risk is weighted probability formula", abs(rr["score"] - expected) < 0.0006, f"{rr['score']} vs {expected}")
    check(f"photo p{i}: risk level boundaries", rr["level"] == expected_level(rr["score"], p["risk_policy"]["thresholds"]))
    check(f"photo p{i}: risk disclaimer present", rr["computed"] is True and rr["validated"] is False and rr["scale_max"] == 100)
    kps = person["keypoints"]
    check(f"photo p{i}: 14 keypoint tuples of 4", len(kps) == 14 and all(len(k) == 4 for k in kps))
    m = [bool(k[3]) for k in kps]
    q = person["keypoint_quality"]
    check(f"photo p{i}: valid count agrees with mask", q["valid_keypoints"] == sum(m))
    raw_mean = sum(float(k[2]) for k in kps) / 14
    check(f"photo p{i}: mean keypoint confidence agrees", abs(raw_mean - q["mean_keypoint_confidence"]) < 1e-7)
    if any(m):
        vm = sum(float(k[2]) for k, ok in zip(kps, m) if ok) / sum(m)
        check(f"photo p{i}: valid mean keypoint confidence agrees", abs(vm - q["valid_mean_keypoint_confidence"]) < 1e-7)

check("video: schema/mode", v.get("schema_version") == "miner-demo-1.0" and v.get("mode") == "video")
check("video: completed", v.get("status") == "completed")
video = v["video"]
check("video: 24 frames at 8 fps", v["input"]["frame_count"] == 24 and video["fps"] == 8.0 and video["frame_count"] == 24 and len(video["frames"]) == 24)
check("video: T=8 stride=1", video["window_T"] == 8 and video["window_stride"] == 1)
check("video: 24 frame indices and timestamps", [f["index"] for f in video["frames"]] == list(range(24)) and all(abs(f["timestamp_s"] - f["index"] / video["fps"]) < 1e-5 for f in video["frames"]))
preds = video["window_predictions"]
check("video: 15 window predictions", len(preds) == 15, str(len(preds)))
check("video: 13 tracks", len(video["tracks"]) == 13)
check("video: every frame has at least keypoints structure", all(all(len(pp["keypoints"]) == 14 for pp in f["persons"]) for f in video["frames"]))
for j, wp in enumerate(preds):
    probs = wp["probabilities"]
    check(f"window {j}: 8 probabilities sum to 1", len(probs) == 8 and all(q >= 0 for q in probs) and abs(sum(probs) - 1.0) < 1e-5, str(sum(probs)))
    check(f"window {j}: argmax = class_id", max(range(8), key=lambda k: probs[k]) == wp["class_id"])
    check(f"window {j}: probability equals vector", abs(probs[wp["class_id"]] - wp["probability"]) < 1e-7)
    check(f"window {j}: T=8 span", wp["window_end_frame"] - wp["window_start_frame"] == 7)
    check(f"window {j}: all frame indices in bounds", 0 <= wp["window_start_frame"] <= wp["window_end_frame"] < 24)
    track_ok = all(any(pn["track_id"] == wp["track_id"] for pn in video["frames"][k]["persons"]) for k in range(wp["window_start_frame"], wp["window_end_frame"] + 1))
    check(f"window {j}: track is present across all 8 frames", track_ok)
    expected = round(100.0 * sum(q * wt for q, wt in zip(probs, pweights)), 3)
    check(f"window {j}: risk equals weighted probability formula", abs(wp["risk_score"] - expected) < 0.0006, f"{wp['risk_score']} vs {expected}")
    check(f"window {j}: risk level agrees", wp["risk_level"] == expected_level(wp["risk_score"], v["risk_policy"]["thresholds"]))

# Recompute the number of stride-1 T=8 windows per track from actual per-frame presence.
for tr in video["tracks"]:
    present = [any(pn["track_id"] == tr["track_id"] for pn in f["persons"]) for f in video["frames"]]
    windows_expected = 0
    run = 0
    for ok in present + [False]:
        if ok:
            run += 1
        else:
            windows_expected += max(0, run - 7)
            run = 0
    observed = sum(1 for wp in preds if wp["track_id"] == tr["track_id"])
    check(f"track {tr['track_id']}: window count from frame presence matches", observed == windows_expected and tr["windows"] == observed, f"observed={observed} expected={windows_expected} reported={tr['windows']}")

failed = [r for r in records if not r["passed"]]
report = {"checks_total": len(records), "checks_passed": len(records) - len(failed), "all_passed": not failed, "failed": failed, "checks": records}
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"checks_total": len(records), "checks_passed": len(records) - len(failed), "all_passed": not failed, "failed": failed[:10]}, ensure_ascii=False))
raise SystemExit(0 if not failed else 1)
