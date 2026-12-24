#!/usr/bin/env python
"""v2-audit: read-only extraction of STGCN AUG OOF and MLP M0 old-test predictions.

No training, no data/label/checkpoint modification. Loads the frozen best checkpoints
(STGCN AUG: seed42 from cv_grid1, seeds 43/44 from cv_grid2; MLP M0 seeds 42/43/44
formal_v1 eval_test_predictions.npz), runs batched forward passes (STGCN, CPU),
verifies reproduced metrics against the saved metrics JSON, and writes prediction CSVs.
"""
from __future__ import annotations
import csv, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(r"D:\kuangshan")
STGCN = ROOT / "stgcn_work"
sys.path.insert(0, str(STGCN))
import train_eval as te  # noqa: E402
import model_variants as mv  # noqa: E402

OUT = ROOT / "research_v2" / "error_audit"
OUT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["walking", "sitting", "standing", "operation", "stoop", "lean_against", "tumble", "climb_over"]
K = 8


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stgcn_run_dir(seed: int, fold: int) -> Path:
    if seed == 42:
        return STGCN / "tuning_v3" / "cv_grid1" / "AUG" / f"fold{fold}"
    return STGCN / "tuning_v3" / "cv_grid2" / "AUG" / f"seed{seed}" / f"fold{fold}"


def stgcn_fold_dir(fold: int) -> Path:
    return STGCN / "tuning_v3" / "folds" / f"fold{fold}"


def build_model_from_ckpt(ckpt: dict):
    """Mirror train_eval.evaluate_checkpoint model rebuild exactly."""
    cfg = ckpt.get("model_config", {}) or {}
    variant = ckpt.get("variant") or ckpt.get("args", {}).get("variant")
    model = mv.build_model(
        variant,
        in_channels=int(cfg.get("in_channels", mv.IN_CHANNELS)),
        num_class=int(cfg.get("num_class", mv.NUM_CLASSES)),
        graph_args=cfg.get("graph_args") or dict(mv.GRAPH_ARGS),
        edge_importance_weighting=bool(cfg.get("edge_importance_weighting", True)),
        norm_axis=(cfg.get("norm_axis") or mv.DEFAULT_NORM_AXIS),
        eps=float(cfg.get("eps") if cfg.get("eps") is not None else mv.DEFAULT_EPS),
        reliability_mode=(cfg.get("reliability_mode") or (ckpt.get("args") or {}).get("reliability_mode") or "raw"),
        dropout=float(cfg.get("dropout") if cfg.get("dropout") is not None else (ckpt.get("args") or {}).get("dropout", 0.0) or 0.0),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


@torch.no_grad()
def forward_probs(model, x: np.ndarray, batch_size: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch_size], dtype=np.float32))
        logits = model(xb)
        out.append(torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def entropy(p: np.ndarray) -> np.ndarray:
    q = np.clip(p.astype(np.float64), 1e-12, 1.0)
    return -(q * np.log(q)).sum(axis=1)


def extract_stgcn_splits() -> dict:
    """Load the 3-fold window metadata once; build global-index -> metadata map."""
    info = {}
    for fold in range(3):
        fd = stgcn_fold_dir(fold)
        fi = json.loads((fd / "fold_info.json").read_text(encoding="utf-8"))
        meta = [json.loads(l) for l in (fd / "windows_metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(meta) == 1936, (fold, len(meta))
        assert [m["window_id"] for m in meta] == [m["window_id"] for m in meta]
        info[fold] = {"fold_info": fi, "meta": meta}
    return info


def stgcn_extra_features(x: np.ndarray):
    """Per-window quality features computed from the stored fold val arrays (C,T,V,1)."""
    mask = x[:, 3, :, :, 0] > 0.5          # N,T,V
    conf = x[:, 2, :, :, 0]                # N,T,V (zero where invalid)
    n_valid = mask.sum(axis=(1, 2)).astype(np.int32)
    valid_ratio = mask.mean(axis=(1, 2))
    both = mask & (conf < 0.1)
    n_lowconf = both.sum(axis=(1, 2)).astype(np.int32)
    frac_lowconf = n_lowconf / np.maximum(n_valid, 1)
    conf_valid = np.where(mask, conf, np.nan)
    with np.errstate(all="ignore"):
        mean_conf_all_valid = np.nanmean(conf_valid.reshape(len(x), -1), axis=1)
    mean_conf_all_valid = np.where(np.isfinite(mean_conf_all_valid), mean_conf_all_valid, 0.0)
    frame_valid = mask.sum(axis=2).astype(np.int32)     # N,T
    center_valid = frame_valid[:, 4].astype(np.int32)
    min_frame_valid = frame_valid.min(axis=1).astype(np.int32)
    n_frames_all_valid = (frame_valid == 14).sum(axis=1).astype(np.int32)
    center_mask = mask[:, 4]
    center_conf = np.where(center_mask, conf[:, 4], np.nan)
    with np.errstate(all="ignore"):
        center_mean_conf = np.nanmean(center_conf, axis=1)
    center_mean_conf = np.where(np.isfinite(center_mean_conf), center_mean_conf, 0.0)
    return {
        "n_valid_joints": n_valid,
        "valid_ratio": valid_ratio.astype(np.float64),
        "n_lowconf_joints": n_lowconf,
        "frac_lowconf_joints": frac_lowconf.astype(np.float64),
        "mean_conf_all_valid": mean_conf_all_valid.astype(np.float64),
        "center_valid_joints": center_valid,
        "min_frame_valid_joints": min_frame_valid,
        "n_frames_all_valid": n_frames_all_valid,
        "center_mean_conf": center_mean_conf.astype(np.float64),
    }


STGCN_COLS_BASE = ["window_id", "clip_id", "fold", "y_true", "y_pred"]
STGCN_PROB_COLS = [f"probs_{c}" for c in range(K)]
STGCN_COLS_TAIL = [
    "model_conf", "margin", "entropy", "true_prob", "correct", "error",
    "mean_conf", "valid_ratio", "n_valid_joints", "n_lowconf_joints",
    "frac_lowconf_joints", "mean_conf_all_valid", "center_valid_joints",
    "min_frame_valid_joints", "n_frames_all_valid", "center_mean_conf",
    "label_name", "pred_name", "track_id", "center_frame_id", "n_gaps", "span",
    "n_frames", "fold_best_epoch", "fold_best_val_acc", "fold_best_val_macro_f1",
]
STGCN_COLS = STGCN_COLS_BASE + STGCN_PROB_COLS + STGCN_COLS_TAIL


def extract_stgcn(seed: int, folds_meta: dict):
    rows = []
    checks = []
    used_ckpts = []
    for fold in range(3):
        rd = stgcn_run_dir(seed, fold)
        fd = stgcn_fold_dir(fold)
        ckpt_path = rd / "best_model.pth"
        metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        run_cfg = json.loads((rd / "run_config.json").read_text(encoding="utf-8"))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_model_from_ckpt(ckpt)
        x, y, names = te.load_split(fd, "val")
        meta = folds_meta[fold]["meta"]
        fi = folds_meta[fold]["fold_info"]
        # NOTE: the fold's windows_metadata.jsonl is rewritten in fold-array order:
        # rows 0..n_train-1 = train (index_in_split 0..), rows n_train.. = val.
        # Its 'split' field is the FOLD split; 'global_index' is the v2 global index
        # (fold_info["val_window_indices"] lists those global indices, sorted).
        # So val row i corresponds to metadata row where split=='val' and index_in_split==i.
        m_rows = sorted([m for m in meta if m["split"] == "val"], key=lambda m: m["index_in_split"])
        assert len(m_rows) == len(y), (fold, len(m_rows), len(y))
        assert [m["index_in_split"] for m in m_rows] == list(range(len(y)))
        assert sorted(m["global_index"] for m in m_rows) == sorted(int(g) for g in fi["val_window_indices"]), "val metadata global_index set != val_window_indices"
        assert [m["window_id"] for m in m_rows] == list(names), "metadata window_id order != val_label names"
        assert np.array_equal(np.asarray([m["label"] for m in m_rows], dtype=np.int64), y), "metadata label != val label"
        probs = forward_probs(model, x)
        y_pred = probs.argmax(axis=1).astype(np.int64)
        acc = float(accuracy_score(y, y_pred))
        mf1 = float(f1_score(y, y_pred, labels=list(range(K)), average="macro", zero_division=0))
        bv = metrics["best_val"]
        ok = (abs(acc - float(bv["accuracy"])) <= 1e-9) and (abs(mf1 - float(bv["macro_f1"])) <= 1e-9)
        checks.append({
            "seed": seed, "fold": fold, "n": int(len(y)),
            "reproduced_accuracy": acc, "saved_accuracy": float(bv["accuracy"]),
            "reproduced_macro_f1": mf1, "saved_macro_f1": float(bv["macro_f1"]),
            "match": bool(ok), "best_epoch": int(metrics["best_epoch"]),
            "reload_check_metrics_match": bool(metrics.get("reload_check", {}).get("metrics_match", False)),
        })
        assert ok, f"prediction reproduction mismatch seed={seed} fold={fold}: acc {acc} vs {bv['accuracy']}, f1 {mf1} vs {bv['macro_f1']}"
        ex = stgcn_extra_features(x)
        conf = probs.max(axis=1).astype(np.float64)
        part = np.partition(probs, -2, axis=1)
        margin = (part[:, -1] - part[:, -2]).astype(np.float64)
        ent = entropy(probs)
        tp = probs[np.arange(len(y)), y].astype(np.float64)
        for i in range(len(y)):
            m = m_rows[i]
            row = {
                "window_id": m["window_id"], "clip_id": m["clip_id"], "fold": fold,
                "y_true": int(y[i]), "y_pred": int(y_pred[i]),
            }
            for c in range(K):
                row[f"probs_{c}"] = float(probs[i, c])
            row.update({
                "model_conf": float(conf[i]), "margin": float(margin[i]), "entropy": float(ent[i]),
                "true_prob": float(tp[i]), "correct": int(y_pred[i] == y[i]),
                "error": int(y_pred[i] != y[i]),
                "mean_conf": float(m["mean_conf"]), "valid_ratio": float(m["valid_ratio"]),
                "n_valid_joints": int(ex["n_valid_joints"][i]),
                "n_lowconf_joints": int(ex["n_lowconf_joints"][i]),
                "frac_lowconf_joints": float(ex["frac_lowconf_joints"][i]),
                "mean_conf_all_valid": float(ex["mean_conf_all_valid"][i]),
                "center_valid_joints": int(ex["center_valid_joints"][i]),
                "min_frame_valid_joints": int(ex["min_frame_valid_joints"][i]),
                "n_frames_all_valid": int(ex["n_frames_all_valid"][i]),
                "center_mean_conf": float(ex["center_mean_conf"][i]),
                "label_name": CLASS_NAMES[int(y[i])], "pred_name": CLASS_NAMES[int(y_pred[i])],
                "track_id": m["track_id"], "center_frame_id": int(m["center_frame_id"]),
                "n_gaps": int(m["n_gaps"]), "span": int(m["span"]),
                "n_frames": len(m["frame_ids"]),
                "fold_best_epoch": int(metrics["best_epoch"]),
                "fold_best_val_acc": float(bv["accuracy"]),
                "fold_best_val_macro_f1": float(bv["macro_f1"]),
            })
            rows.append(row)
        used_ckpts.append({"seed": seed, "fold": fold, "checkpoint": str(ckpt_path), "sha256": sha256(ckpt_path),
                           "metrics_json": str(rd / "metrics.json"), "augment": bool(run_cfg.get("augment")),
                           "variant": run_cfg.get("variant"), "args_seed": run_cfg.get("args", {}).get("seed")})
    rows.sort(key=lambda r: (r["fold"], r["window_id"]))
    out_csv = OUT / f"stgcn_oof_seed{seed}_predictions.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=STGCN_COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return {"rows": rows, "checks": checks, "used_ckpts": used_ckpts, "csv": str(out_csv)}


def load_mlp_samples():
    rows = {}
    with open(ROOT / "data" / "mlp_dslmf_v1" / "samples.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rows[int(d["row_index"])] = d
    return rows


MLP_COLS = ["row_index", "clip_id", "v2_clip_split", "in_v2_window_clips", "split",
            "image_id", "frame_id", "instance_index", "source_split",
            "y_true", "y_pred"] + [f"probs_{c}" for c in range(K)] + [
    "model_conf", "margin", "entropy", "true_prob", "correct", "error",
    "mean_conf", "valid_ratio", "valid_count", "n_lowconf_joints", "frac_lowconf_joints",
    "label_name", "pred_name", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "bbox_w", "bbox_h", "bbox_area", "bbox_aspect",
]


def mlp_extra_features(feats: np.ndarray):
    """features: (N,56) -> 14 joints x 4 channels [x_std, y_std, conf, valid_mask]."""
    f = feats.reshape(len(feats), 14, 4).astype(np.float64)
    mask = f[:, :, 3] > 0.5
    conf = f[:, :, 2]
    n_valid = mask.sum(axis=1).astype(np.int32)
    valid_ratio = mask.mean(axis=1)
    n_low = (mask & (conf < 0.1)).sum(axis=1).astype(np.int32)
    out = {}
    with np.errstate(all="ignore"):
        mc = np.nanmean(np.where(mask, conf, np.nan), axis=1)
    out["mean_conf"] = np.where(np.isfinite(mc), mc, 0.0)
    out["valid_ratio"] = valid_ratio
    out["valid_count"] = n_valid
    out["n_lowconf_joints"] = n_low
    out["frac_lowconf_joints"] = n_low / np.maximum(n_valid, 1)
    return out


def extract_mlp(seed: int, samples: dict):
    rd = ROOT / "mlp_work" / "runs" / "formal_v1" / f"M0_seed{seed}"
    z = np.load(rd / "eval_test_predictions.npz", allow_pickle=False)
    ev = json.loads((rd / "eval_test.json").read_text(encoding="utf-8"))
    probs = z["probs"].astype(np.float32)
    y = z["y_true"].astype(np.int64)
    y_pred = z["y_pred"].astype(np.int64)
    row_idx = z["row_indices"].astype(np.int64)
    assert probs.shape == (len(y), K) and len(y) == len(row_idx)
    assert np.array_equal(probs.argmax(axis=1).astype(np.int64), y_pred)
    acc = float(accuracy_score(y, y_pred))
    mf1 = float(f1_score(y, y_pred, labels=list(range(K)), average="macro", zero_division=0))
    evm = ev["metrics"]
    ok = (abs(acc - float(evm["accuracy"])) <= 1e-9) and (abs(mf1 - float(evm["macro_f1"])) <= 1e-9)
    assert ok, f"MLP metric mismatch seed={seed}: {acc} vs {evm['accuracy']}, {mf1} vs {evm['macro_f1']}"
    assert ev["split"] == "test" and len(y) == 4186
    feats = np.load(ROOT / "data" / "mlp_dslmf_v1" / "features.npy", mmap_mode="r")
    labels_all = np.load(ROOT / "data" / "mlp_dslmf_v1" / "labels.npy")
    assert np.array_equal(labels_all[row_idx], y), "npz y_true != labels.npy at row_indices"
    fx = np.asarray(feats[row_idx])
    ex = mlp_extra_features(fx)
    conf = probs.max(axis=1).astype(np.float64)
    part = np.partition(probs, -2, axis=1)
    margin = (part[:, -1] - part[:, -2]).astype(np.float64)
    ent = entropy(probs)
    tp = probs[np.arange(len(y)), y].astype(np.float64)
    rows = []
    for i in range(len(y)):
        s = samples[int(row_idx[i])]
        bx1, by1, bx2, by2 = [float(v) for v in s["bbox_xyxy"]]
        bw, bh = bx2 - bx1, by2 - by1
        row = {
            "row_index": int(row_idx[i]), "clip_id": s["clip_id"],
            "v2_clip_split": s.get("v2_clip_split", ""),
            "in_v2_window_clips": int(bool(s.get("in_v2_window_clips"))),
            "split": s["split"], "image_id": s["image_id"], "frame_id": int(s["frame_id"]),
            "instance_index": int(s["instance_index"]), "source_split": s["source_split"],
            "y_true": int(y[i]), "y_pred": int(y_pred[i]),
        }
        for c in range(K):
            row[f"probs_{c}"] = float(probs[i, c])
        row.update({
            "model_conf": float(conf[i]), "margin": float(margin[i]), "entropy": float(ent[i]),
            "true_prob": float(tp[i]), "correct": int(y_pred[i] == y[i]), "error": int(y_pred[i] != y[i]),
            "mean_conf": float(ex["mean_conf"][i]), "valid_ratio": float(ex["valid_ratio"][i]),
            "valid_count": int(ex["valid_count"][i]), "n_lowconf_joints": int(ex["n_lowconf_joints"][i]),
            "frac_lowconf_joints": float(ex["frac_lowconf_joints"][i]),
            "label_name": CLASS_NAMES[int(y[i])], "pred_name": CLASS_NAMES[int(y_pred[i])],
            "bbox_x1": bx1, "bbox_y1": by1, "bbox_x2": bx2, "bbox_y2": by2,
            "bbox_w": bw, "bbox_h": bh, "bbox_area": bw * bh,
            "bbox_aspect": (bw / bh) if bh > 0 else 0.0,
        })
        rows.append(row)
    out_csv = OUT / f"mlp_oldtest_seed{seed}_predictions.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MLP_COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    ckpt = rd / "best_model.pth"
    return {"rows": rows, "csv": str(out_csv), "check": {
        "seed": seed, "n": int(len(y)), "reproduced_accuracy": acc, "saved_accuracy": float(evm["accuracy"]),
        "reproduced_macro_f1": mf1, "saved_macro_f1": float(evm["macro_f1"]), "match": bool(ok),
        "checkpoint": str(ckpt), "checkpoint_sha256": sha256(ckpt) if ckpt.is_file() else None,
        "npz": str(rd / "eval_test_predictions.npz"), "npz_sha256": sha256(rd / "eval_test_predictions.npz"),
        "split": "test", "explicit_eval": bool(ev.get("explicit_eval", False)),
        "checkpoint_epoch": int(ev.get("checkpoint_epoch", -1)),
    }}


def main():
    torch.set_num_threads(4)
    folds_meta = extract_stgcn_splits()
    manifest = {"generated_utc": datetime.now(timezone.utc).isoformat(), "note": "v2-audit read-only prediction extraction; no training",
                "stgcn": {}, "mlp": {}}
    for seed in (42, 43, 44):
        res = extract_stgcn(seed, folds_meta)
        manifest["stgcn"][f"seed{seed}"] = {"csv": res["csv"], "checks": res["checks"], "used_ckpts": res["used_ckpts"]}
        print(f"[stgcn] seed{seed}: rows={len(res['rows'])} -> {res['csv']}")
        for c in res["checks"]:
            print(f"  fold{c['fold']}: n={c['n']} acc={c['reproduced_accuracy']:.6f} (saved {c['saved_accuracy']:.6f}) macroF1={c['reproduced_macro_f1']:.6f} (saved {c['saved_macro_f1']:.6f}) epoch={c['best_epoch']} match={c['match']}")
    samples = load_mlp_samples()
    for seed in (42, 43, 44):
        res = extract_mlp(seed, samples)
        manifest["mlp"][f"seed{seed}"] = {"csv": res["csv"], "check": res["check"]}
        print(f"[mlp] seed{seed}: rows={len(res['rows'])} -> {res['csv']} acc={res['check']['reproduced_accuracy']:.6f} macroF1={res['check']['reproduced_macro_f1']:.6f} match={res['check']['match']}")
    (OUT / "prediction_extraction_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done] wrote prediction_extraction_manifest.json")


if __name__ == "__main__":
    main()