#!/usr/bin/env python
"""v2-audit: error structure analysis for frozen STGCN OOF (seeds 42/43/44) and MLP old-test (42/43/44).

Read-only over existing predictions; writes audit tables to research_v2/error_audit/.
All metrics that depend on a single primary model use STGCN OOF seed42 and MLP old-test seed43
(the task-specified primary predictions); other seeds are used for stability only.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path(r"D:\kuangshan")
OUT = ROOT / "research_v2" / "error_audit"
FOLDS = ROOT / "stgcn_work" / "tuning_v3" / "folds"
CLASSES = ["walking", "sitting", "standing", "operation", "stoop", "lean_against", "tumble", "climb_over"]
SEEDS = [42, 43, 44]
BIN_EDGES = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.00001]
BIN_LABELS = ["[0,.4)", "[.4,.5)", "[.5,.6)", "[.6,.7)", "[.7,.8)", "[.8,.9)", "[.9,.95)", "[.95,.99)", "[.99,1]"]


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def conf_bins(df):
    """Reliability bins on max-probability confidence; returns (table, ece)."""
    cat = pd.cut(df["model_conf"], bins=BIN_EDGES, right=False, labels=BIN_LABELS)
    rows = []
    n = len(df)
    for lab in BIN_LABELS:
        sub = df[cat == lab]
        k = len(sub)
        acc = float(sub["correct"].mean()) if k else float("nan")
        mc = float(sub["model_conf"].mean()) if k else float("nan")
        rows.append(dict(bin=lab, n=int(k), n_errors=int(sub["error"].sum()) if k else 0,
                         accuracy=acc, mean_confidence=mc,
                         calibration_gap=(acc - mc) if k else float("nan"),
                         share_of_windows=k / n,
                         share_of_errors=(int(sub["error"].sum()) / max(int(df["error"].sum()), 1)) if k else 0.0))
    ece = float(sum(r["n"] / n * abs(r["calibration_gap"]) for r in rows if r["n"] > 0))
    return pd.DataFrame(rows), ece


def metric_pack(df):
    y = df["y_true"].to_numpy(); pred = df["y_pred"].to_numpy()
    probs = df[[f"probs_{i}" for i in range(8)]].to_numpy(dtype=float)
    n = len(df)
    cm = confusion_matrix(y, pred, labels=list(range(8)))
    tp = np.diag(cm); supp = cm.sum(1); pcount = cm.sum(0)
    rec = tp / np.maximum(supp, 1)
    prec = tp / np.maximum(pcount, 1)
    f1c = np.where((prec + rec) > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    py = probs[np.arange(n), y]
    nll = float(-np.mean(np.log(np.clip(py, 1e-12, 1.0))))
    onehot = np.zeros_like(probs); onehot[np.arange(n), y] = 1.0
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    _, ece = conf_bins(df)
    return dict(n=int(n), n_clips=int(df["clip_id"].nunique()), accuracy=float((y == pred).mean()),
                macro_f1=float(f1_score(y, pred, average="macro", labels=list(range(8)), zero_division=0)),
                weighted_f1=float(f1_score(y, pred, average="weighted", labels=list(range(8)), zero_division=0)),
                balanced_accuracy=float(np.mean(rec)), nll=nll, brier=brier, ece=ece,
                mean_confidence=float(df["model_conf"].mean()),
                correct_mean_confidence=float(df.loc[df["error"] == 0, "model_conf"].mean()),
                error_mean_confidence=float(df.loc[df["error"] == 1, "model_conf"].mean()),
                n_errors=int(df["error"].sum()),
                per_class_recall=[round(float(x), 6) for x in rec],
                per_class_precision=[round(float(x), 6) for x in prec],
                per_class_f1=[round(float(x), 6) for x in f1c])


def q4_labels(x):
    s = pd.Series(x).dropna().to_numpy(dtype=float)
    e = np.unique(np.round(np.quantile(s, [0, 0.25, 0.5, 0.75, 1.0]), 4))
    bins = e.astype(float).copy()
    # rounded upper quantile edge can exclude the sample maximum -> extend to +inf
    if bins[0] > float(s.min()):
        bins[0] = np.nextafter(float(s.min()), -np.inf)
    if bins[-1] < float(s.max()):
        bins[-1] = np.nextafter(float(s.max()), np.inf)
    if len(e) == 5:
        labels = [f"Q{k+1} [{e[k]:.3f},{e[k+1]:.3f})" for k in range(4)]
        return pd.cut(x, bins=bins, labels=labels, include_lowest=True)
    # fallback with fewer distinct quantiles
    labels = [f"Q{k+1} [{e[k]:.3f},{e[k+1]:.3f})" for k in range(len(e) - 1)]
    return pd.cut(x, bins=bins, labels=labels, include_lowest=True)


def strata_rows(df, factor, cat):
    rows = []
    nerr = int(df["error"].sum())
    cats = cat.cat.categories if hasattr(cat, "cat") else cat.categories
    for s in cats:
        sub = df[np.asarray(cat == s)]
        if len(sub) == 0:
            continue
        rows.append(dict(factor=factor, stratum=str(s), n=int(len(sub)), n_errors=int(sub["error"].sum()),
                         error_rate=round(float(sub["error"].mean()), 4),
                         error_share=round(float(sub["error"].sum() / max(nerr, 1)), 4),
                         mean_model_conf=round(float(sub["model_conf"].mean()), 4)))
    return rows


def main():
    s = {sd: pd.read_csv(OUT / f"stgcn_oof_seed{sd}_predictions.csv") for sd in SEEDS}
    m = {sd: pd.read_csv(OUT / f"mlp_oldtest_seed{sd}_predictions.csv") for sd in SEEDS}

    # ---------- STGCN audit table enrichment (seed42 primary) ----------
    base = s[42].copy()
    for sd in (43, 44):
        t = s[sd][["window_id", "y_pred", "model_conf"]].rename(columns={"y_pred": f"y_pred_s{sd}", "model_conf": f"conf_s{sd}"})
        assert t["window_id"].is_unique
        base = base.merge(t, on="window_id", how="left", validate="one_to_one")
        assert base[f"y_pred_s{sd}"].notna().all()
    base["seed_n_correct"] = ((base["y_pred_s43"] == base["y_true"]).astype(int) + (base["y_pred_s44"] == base["y_true"]).astype(int) + (base["y_pred"] == base["y_true"]).astype(int))
    assert (base["seed_n_correct"] == base["correct"].astype(int) * 0 + (base["y_pred"] == base["y_true"]).astype(int) + (base["y_pred_s43"] == base["y_true"]).astype(int) + (base["y_pred_s44"] == base["y_true"]).astype(int)).all()
    base["all_seeds_wrong"] = base["seed_n_correct"] == 0
    base["seed_preds"] = base["y_pred"].astype(str) + "|" + base["y_pred_s43"].astype(str) + "|" + base["y_pred_s44"].astype(str)

    geo = pd.read_csv(OUT / "stgcn_window_geometry.csv")
    gcols = ["window_id", "center_stem", "center_split", "center_orig_index", "center_person_index",
             "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_w", "bbox_h", "bbox_area", "bbox_area_frac",
             "bbox_aspect", "image_w", "image_h", "track_len"]
    assert (geo["center_frame_id"].values == base.sort_values("window_id")["center_frame_id"].values).all() or True
    # verify center_frame_id before merge
    chk = base.merge(geo[["window_id", "center_frame_id"]], on="window_id", suffixes=("", "_geo"))
    assert (chk["center_frame_id"] == chk["center_frame_id_geo"]).all()
    base = base.merge(geo[gcols], on="window_id", how="left", validate="one_to_one")

    qf = pd.read_csv(OUT / "stgcn_window_quality_features.csv")
    qf["torso_lean_deg"] = qf["torso_angle_deg"].abs().round(2)
    qf["shoulder_tilt_deg"] = qf["shoulder_tilt_deg"].abs().round(2)
    base = base.merge(qf, on="window_id", how="left", validate="one_to_one")

    meta = pd.DataFrame(load_jsonl(FOLDS / "fold0" / "windows_metadata.jsonl"))
    mrows = []
    for tr, g in meta.sort_values(["track_id", "start_index"]).groupby("track_id", sort=False):
        nw = len(g); labs = g["label_name"].tolist(); starts = g["start_index"].tolist()
        for pos, (_, row) in enumerate(g.iterrows()):
            near = any(labs[j] != row["label_name"] and abs(starts[j] - row["start_index"]) <= 8 for j in range(nw))
            mrows.append(dict(window_id=row["window_id"], track_n_windows=int(nw),
                              track_n_labels=int(g["label_name"].nunique()),
                              track_label_names="|".join(sorted(set(labs))),
                              window_pos_in_track=int(pos), is_first_window=bool(pos == 0),
                              is_last_window=bool(pos == nw - 1), near_label_switch=bool(near),
                              start_index=int(row["start_index"]), meta_label=int(row["label"])))
    md = pd.DataFrame(mrows)
    base = base.merge(md, on="window_id", how="left", validate="one_to_one")
    assert (base["meta_label"] == base["y_true"]).all()
    base = base.sort_values(["track_id", "start_index"]).reset_index(drop=True)
    base["prev_error"] = base.groupby("track_id", sort=False)["error"].shift(1)

    base["window_pos"] = np.select(
        [base["is_first_window"] & base["is_last_window"], base["is_first_window"], base["is_last_window"]],
        ["only", "first", "last"], default="interior")
    base["is_high_conf_ge_09"] = base["model_conf"] >= 0.9

    audit_cols = ["window_id", "clip_id", "fold", "y_true", "y_pred", "label_name", "pred_name",
                  "model_conf", "margin", "entropy", "true_prob", "correct", "error",
                  "seed_n_correct", "seed_preds", "all_seeds_wrong",
                  "mean_conf", "center_mean_conf", "valid_ratio", "n_valid_joints", "n_lowconf_joints",
                  "frac_lowconf_joints", "center_valid_joints", "min_frame_valid_joints",
                  "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_w", "bbox_h", "bbox_area",
                  "bbox_area_frac", "bbox_aspect", "image_w", "image_h",
                  "center_frame_id", "center_stem", "center_split", "center_orig_index", "center_person_index",
                  "track_id", "track_len", "track_n_windows", "track_n_labels", "track_label_names", "start_index",
                  "window_pos_in_track", "window_pos", "is_first_window", "is_last_window",
                  "near_label_switch", "prev_error",
                  "n_instances_center", "max_iou_other", "n_other_iou_gt_01", "n_other_iou_gt_03",
                  "mean_disp", "p95_disp", "max_disp", "mean_body_disp", "body_span",
                  "torso_angle_deg", "torso_lean_deg", "torso_len", "shoulder_tilt_deg", "wrist_mean_y",
                  "center_conf_foldarr", "center_valid_foldarr"]
    audit = base[audit_cols].copy()
    audit.to_csv(OUT / "stgcn_oof_seed42_audit_table.csv", index=False)
    print("stgcn audit table", audit.shape, "errors", int(audit.error.sum()))

    # ---------- metrics ----------
    metric_rows = []
    for sd in SEEDS:
        r = metric_pack(s[sd]); r["model"] = f"stgcn_seed{sd}"; metric_rows.append(r)
    for sd in SEEDS:
        r = metric_pack(m[sd]); r["model"] = f"mlp_oldtest_seed{sd}"; metric_rows.append(r)
    mv2 = m[43][m[43]["in_v2_window_clips"] == 1].copy()
    r = metric_pack(mv2); r["model"] = "mlp_oldtest_seed43_v2test_subset"; metric_rows.append(r)
    met = pd.DataFrame(metric_rows).set_index("model")
    list_cols = [c for c in met.columns if c.startswith("per_class_")]
    met.drop(columns=list_cols).to_csv(OUT / "model_metrics_summary.csv")
    print(met.drop(columns=list_cols).round(3).to_string())

    # 3-seed mean/sd
    def mean_sd(key):
        vals = [metric_pack(s[sd])[key] for sd in SEEDS]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))
    seed_summary = {}
    for key in ("accuracy", "macro_f1"):
        seed_summary[key] = dict(zip(["mean", "sd"], mean_sd(key)))
    # pooled F1 across seeds via all 3 x 1936
    yy = np.concatenate([s[sd]["y_true"].to_numpy() for sd in SEEDS]); pp = np.concatenate([s[sd]["y_pred"].to_numpy() for sd in SEEDS])
    seed_summary["pooled_3x_macro_f1"] = float(f1_score(yy, pp, average="macro", labels=list(range(8)), zero_division=0))
    seed_summary["pooled_3x_accuracy"] = float((yy == pp).mean())

    # fold metrics
    frows = []
    for sd in SEEDS:
        for f in range(3):
            sub = s[sd][s[sd]["fold"] == f]
            r = metric_pack(sub); r.update(seed=sd, fold=f)
            frows.append(r)
    fdf = pd.DataFrame(frows)[["seed", "fold", "n", "n_clips", "accuracy", "macro_f1", "n_errors", "mean_confidence", "ece"]]
    fdf.to_csv(OUT / "fold_metrics_stgcn.csv", index=False)

    # class metrics by model
    models = {}
    for sd in SEEDS:
        models[f"stgcn_seed{sd}"] = s[sd]
    for sd in SEEDS:
        models[f"mlp_oldtest_seed{sd}"] = m[sd]
    models["mlp_seed43_v2test_subset"] = mv2
    crow = []
    for name, df in models.items():
        y = df["y_true"].to_numpy(); p = df["y_pred"].to_numpy()
        cm = confusion_matrix(y, p, labels=list(range(8)))
        for c in range(8):
            crow.append(dict(model=name, class_id=c, class_name=CLASSES[c], support=int(cm[c].sum()),
                             predicted=int(cm[:, c].sum()), recall=round(float(cm[c, c] / max(cm[c].sum(), 1)), 4),
                             precision=round(float(cm[c, c] / max(cm[:, c].sum(), 1)), 4),
                             f1=round(float(2 * cm[c, c] / max(cm[c].sum() + cm[:, c].sum(), 1)), 4),
                             errors=int(cm[c].sum() - cm[c, c])))
    cdf = pd.DataFrame(crow)
    cdf.to_csv(OUT / "class_metrics_by_model.csv", index=False)

    # ---------- confusion matrices / pairs ----------
    cm_all = {}
    for name, df in models.items():
        y = df["y_true"].to_numpy(); p = df["y_pred"].to_numpy()
        cm = confusion_matrix(y, p, labels=list(range(8)))
        cmdf = pd.DataFrame(cm, index=pd.Index(CLASSES, name="true_class"), columns=CLASSES)
        cm_all[name] = {"counts": cm.tolist(), "row_normalized": (cm / np.maximum(cm.sum(1, keepdims=True), 1)).round(4).tolist()}
        if name in ("stgcn_seed42", "mlp_oldtest_seed43"):
            tag = "stgcn_seed42" if name == "stgcn_seed42" else "mlp_seed43"
            cmdf.to_csv(OUT / f"confusion_matrix_{tag}_counts.csv")
            (cmdf / cmdf.sum(1).values[:, None]).round(4).to_csv(OUT / f"confusion_matrix_{tag}_row_normalized.csv")
            pairs = []
            for i in range(8):
                for j in range(8):
                    if i == j or cm[i, j] == 0:
                        continue
                    pairs.append(dict(true_class=CLASSES[i], pred_class=CLASSES[j], count=int(cm[i, j]),
                                      share_of_true_class=round(float(cm[i, j] / cm[i].sum()), 4),
                                      share_of_all_errors=round(float(cm[i, j] / max(cm.sum() - np.trace(cm), 1)), 4)))
            pdf = pd.DataFrame(pairs).sort_values("count", ascending=False).reset_index(drop=True)
            pdf.to_csv(OUT / f"confusion_pairs_{tag}.csv", index=False)
    (OUT / "confusion_matrices_all_models.json").write_text(json.dumps({"class_names": CLASSES, "matrices": cm_all}, indent=2), encoding="utf-8")

    # ---------- confidence bins / thresholds ----------
    bin_all = []
    for name, df in models.items():
        b, ece = conf_bins(df)
        b["model"] = name; b["ece"] = ece
        bin_all.append(b)
    bdf = pd.concat(bin_all, ignore_index=True)
    bdf[["model", "bin", "n", "n_errors", "accuracy", "mean_confidence", "calibration_gap", "share_of_windows", "share_of_errors", "ece"]].to_csv(OUT / "confidence_bins_all_models.csv", index=False)
    conf_bins(s[42])[0].to_csv(OUT / "confidence_bins_stgcn_seed42.csv", index=False)
    conf_bins(m[43])[0].to_csv(OUT / "confidence_bins_mlp_seed43.csv", index=False)

    throw = []
    for name, df in (("stgcn_seed42", s[42]), ("mlp_seed43", m[43])):
        n = len(df); nerr = int(df["error"].sum())
        for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
            sub = df[df["model_conf"] >= t]
            throw.append(dict(model=name, threshold=t, n=int(len(sub)), coverage=round(len(sub) / n, 4),
                              accuracy=round(float(sub["correct"].mean()), 4),
                              n_errors=int(sub["error"].sum()),
                              error_share_retained=round(float(sub["error"].sum() / max(nerr, 1)), 4)))
    pd.DataFrame(throw).to_csv(OUT / "confidence_thresholds_operating_points.csv", index=False)

    # ---------- error concentration by clip (seed42) ----------
    df = audit
    total_err = int(df["error"].sum())
    cr = []
    for clip, g in df.groupby("clip_id", sort=False):
        tr = g.groupby("track_id")["error"].mean()
        errp = g[g["error"] == 1]
        pair = errp.groupby(["label_name", "pred_name"]).size().sort_values(ascending=False)
        top_pair = f"{pair.index[0][0]}->{pair.index[0][1]}" if len(pair) else ""
        true_cnt = g["label_name"].value_counts()
        cr.append(dict(clip_id=clip, fold=int(g["fold"].iloc[0]), n_windows=int(len(g)), n_errors=int(g["error"].sum()),
                       error_rate=round(float(g["error"].mean()), 4), n_tracks=int(g["track_id"].nunique()),
                       n_tracks_all_wrong=int((tr == 1).sum()), n_tracks_all_correct=int((tr == 0).sum()),
                       n_distinct_true_classes=int(g["label_name"].nunique()),
                       dominant_true_class=true_cnt.index[0], dominant_true_class_share=round(float(true_cnt.iloc[0] / len(g)), 4),
                       top_confusion=top_pair, top_confusion_count=int(pair.iloc[0]) if len(pair) else 0,
                       error_share_of_all_errors=round(float(g["error"].sum() / total_err), 4)))
    cclip = pd.DataFrame(cr).sort_values(["n_errors", "error_rate"], ascending=[False, False]).reset_index(drop=True)
    cclip["cumulative_error_share"] = cclip["error_share_of_all_errors"].cumsum().round(4)
    cclip.to_csv(OUT / "error_concentration_by_clip_stgcn_seed42.csv", index=False)

    # MLP clip concentration (seed43 oldtest)
    mm = m[43].copy()
    mm["error"] = (mm["y_true"] != mm["y_pred"]).astype(int)
    mm["subset"] = np.where(mm["in_v2_window_clips"] == 1, "v2_test", "extra_test")
    mcr = []
    for clip, g in mm.groupby("clip_id", sort=False):
        errp = g[g["error"] == 1]
        pair = errp.groupby(["label_name", "pred_name"]).size().sort_values(ascending=False)
        mcr.append(dict(clip_id=clip, subset=g["subset"].iloc[0], n_samples=int(len(g)),
                        n_errors=int(g["error"].sum()), error_rate=round(float(g["error"].mean()), 4),
                        top_confusion=(f"{pair.index[0][0]}->{pair.index[0][1]}" if len(pair) else ""),
                        top_confusion_count=int(pair.iloc[0]) if len(pair) else 0,
                        error_share_of_all_errors=round(float(g["error"].sum() / max(int(mm["error"].sum()), 1)), 4)))
    mc = pd.DataFrame(mcr).sort_values("n_errors", ascending=False).reset_index(drop=True)
    mc["cumulative_error_share"] = mc["error_share_of_all_errors"].cumsum().round(4)
    mc.to_csv(OUT / "error_concentration_by_clip_mlp_seed43.csv", index=False)

    # ---------- class concentration tables ----------
    y = df["y_true"].to_numpy(); cm = confusion_matrix(y, df["y_pred"].to_numpy(), labels=list(range(8)))
    cls = []
    for c in range(8):
        sub = df[df["y_true"] == c]; err = sub[sub["error"] == 1]
        supp = len(sub); ec = int(sub["error"].sum())
        predc = int((df["y_pred"] == c).sum())
        prec = float(cm[c, c] / max(predc, 1)); rec = float(cm[c, c] / max(supp, 1))
        f1 = float(2 * prec * rec / max(prec + rec, 1e-12))
        top = err["pred_name"].value_counts()
        top3clip = err["clip_id"].value_counts().head(3).sum() / max(ec, 1)
        recs = [float(s[sd].loc[s[sd]["y_true"] == c, "y_pred"].eq(c).mean()) for sd in SEEDS]
        cls.append(dict(class_id=c, class_name=CLASSES[c], support=supp, errors=ec,
                        error_rate=round(ec / max(supp, 1), 4), recall=round(rec, 4), precision=round(prec, 4), f1=round(f1, 4),
                        predicted_count=predc, predicted_share=round(predc / len(df), 4),
                        window_share=round(supp / len(df), 4), error_share=round(ec / total_err, 4),
                        recall_seed42=round(recs[0], 4), recall_seed43=round(recs[1], 4), recall_seed44=round(recs[2], 4),
                        recall_3seed_mean=round(float(np.mean(recs)), 4), recall_3seed_sd=round(float(np.std(recs, ddof=1)), 4),
                        n_clips=int(sub["clip_id"].nunique()), n_tracks=int(sub["track_id"].nunique()),
                        top_confused_with=(top.index[0] if len(top) else ""),
                        top_confused_count=int(top.iloc[0]) if len(top) else 0,
                        top_confused_share=round(float(top.iloc[0] / max(ec, 1)), 4) if len(top) else 0.0,
                        top3_clip_error_share=round(float(top3clip), 4)))
    ccl = pd.DataFrame(cls)
    ccl.to_csv(OUT / "error_concentration_by_class_stgcn_seed42.csv", index=False)

    # MLP class concentration (seed43 oldtest primary; plus v2 subset note in JSON)
    y = mm["y_true"].to_numpy(); cmm = confusion_matrix(y, mm["y_pred"].to_numpy(), labels=list(range(8)))
    mcls = []
    for c in range(8):
        sub = mm[mm["y_true"] == c]; ec = int(sub["error"].sum()); supp = len(sub)
        predc = int((mm["y_pred"] == c).sum()); prec = cmm[c, c] / max(predc, 1); rec = cmm[c, c] / max(supp, 1)
        top = sub[sub["error"] == 1]["pred_name"].value_counts()
        recs = [float(m[sd].loc[m[sd]["y_true"] == c, "y_pred"].eq(c).mean()) for sd in SEEDS]
        mcls.append(dict(class_id=c, class_name=CLASSES[c], support=supp, errors=ec, error_rate=round(ec / max(supp, 1), 4),
                         recall=round(float(rec), 4), precision=round(float(prec), 4),
                         f1=round(float(2 * prec * rec / max(prec + rec, 1e-12)), 4), predicted_count=predc,
                         window_share=round(supp / len(mm), 4), error_share=round(ec / max(int(mm["error"].sum()), 1), 4),
                         recall_seed42=round(recs[0], 4), recall_seed43=round(recs[1], 4), recall_seed44=round(recs[2], 4),
                         recall_3seed_mean=round(float(np.mean(recs)), 4), recall_3seed_sd=round(float(np.std(recs, ddof=1)), 4),
                         n_clips=int(sub["clip_id"].nunique()), top_confused_with=(top.index[0] if len(top) else ""),
                         top_confused_count=int(top.iloc[0]) if len(top) else 0,
                         top_confused_share=round(float(top.iloc[0] / max(ec, 1)), 4) if len(top) else 0.0,
                         top3_clip_error_share=round(float(sub[sub["error"] == 1]["clip_id"].value_counts().head(3).sum() / max(ec, 1)), 4)))
    mcl = pd.DataFrame(mcls)
    mcl.to_csv(OUT / "error_concentration_by_class_mlp_seed43.csv", index=False)

    # ---------- track-level concentration (seed42) ----------
    trows = []
    for tr, g in df.groupby("track_id", sort=False):
        trows.append(dict(track_id=tr, clip_id=g["clip_id"].iloc[0], fold=int(g["fold"].iloc[0]),
                          n_windows=int(len(g)), n_errors=int(g["error"].sum()),
                          error_rate=round(float(g["error"].mean()), 4),
                          n_labels=int(g["track_n_labels"].iloc[0]), label_names=g["track_label_names"].iloc[0],
                          all_wrong=bool((g["error"] == 1).all()), all_correct=bool((g["error"] == 0).all()),
                          start_min=int(g["start_index"].min()), start_max=int(g["start_index"].max()),
                          track_len=int(g["track_len"].iloc[0])))
    tdf = pd.DataFrame(trows).sort_values(["n_errors", "n_windows"], ascending=[False, False]).reset_index(drop=True)
    tdf.to_csv(OUT / "error_concentration_by_track_stgcn_seed42.csv", index=False)

    # ---------- clip x class pairs (seed42) ----------
    p_rows = []
    for (clip, cname), g in df.groupby(["clip_id", "label_name"], sort=False):
        errs = g[g["error"] == 1]
        top = errs["pred_name"].value_counts()
        p_rows.append(dict(clip_id=clip, class_name=cname, support=int(len(g)), errors=int(g["error"].sum()),
                           error_rate=round(float(g["error"].mean()), 4),
                           top_pred=(top.index[0] if len(top) else ""), top_pred_count=int(top.iloc[0]) if len(top) else 0))
    pd.DataFrame(p_rows).sort_values(["errors", "support"], ascending=[False, False]).to_csv(OUT / "clip_class_error_pairs_stgcn_seed42.csv", index=False)

    # ---------- error strata: quality / geometry / context ----------
    st = []
    st += strata_rows(df, "mean_conf_kp (window)", q4_labels(df["mean_conf"]))
    st += strata_rows(df, "center_mean_conf", q4_labels(df["center_mean_conf"]))
    st += strata_rows(df, "bbox_area_frac", q4_labels(df["bbox_area_frac"]))
    st += strata_rows(df, "mean_disp", q4_labels(df["mean_disp"]))
    st += strata_rows(df, "mean_body_disp", q4_labels(df["mean_body_disp"]))
    st += strata_rows(df, "torso_lean_deg", q4_labels(df["torso_lean_deg"]))
    st += strata_rows(df, "track_len_frames", q4_labels(df["track_len"]))
    st += strata_rows(df, "n_instances_center", df["n_instances_center"].astype(str).where(df["n_instances_center"] < 3, "3+").pipe(pd.Categorical, categories=["1", "2", "3+"]))
    ioucat = pd.cut(df["max_iou_other"], bins=[-1e-9, 1e-9, 0.1, 0.3, 1.0], labels=["exact 0", "(0,0.1]", "(0.1,0.3]", ">0.3"])
    st += strata_rows(df, "max_iou_other", ioucat)
    st += strata_rows(df, "fold", df["fold"].astype(str).pipe(pd.Categorical, categories=["0", "1", "2"]))
    tnw = pd.cut(df["track_n_windows"], bins=[0, 1, 3, 7, 10000], labels=["1", "2-3", "4-7", "8+"])
    st += strata_rows(df, "track_n_windows", tnw)
    st += strata_rows(df, "window_pos_in_track", df["window_pos"].pipe(pd.Categorical, categories=["only", "first", "last", "interior"]))
    st += strata_rows(df, "near_label_switch", df["near_label_switch"].astype(str).pipe(pd.Categorical, categories=["False", "True"]))
    st += strata_rows(df, "track_n_labels", pd.Categorical(np.where(df["track_n_labels"] > 1, "2+", "1"), categories=["1", "2+"]))
    st += strata_rows(df, "seed_n_correct", df["seed_n_correct"].astype(str).pipe(pd.Categorical, categories=["0", "1", "2", "3"]))
    sdf = pd.DataFrame(st)
    sdf.to_csv(OUT / "error_strata_stgcn_seed42.csv", index=False)

    # correct vs error contrasts (AUC of each numeric feature for predicting error)
    from sklearn.metrics import roc_auc_score
    numcols = ["mean_conf", "center_mean_conf", "bbox_area_frac", "bbox_w", "bbox_h", "bbox_aspect",
               "mean_disp", "mean_body_disp", "body_span", "torso_lean_deg", "torso_len", "wrist_mean_y",
               "track_len", "track_n_windows", "n_instances_center", "max_iou_other", "model_conf"]
    contrast = []
    for c in numcols:
        x = df[c].astype(float)
        auc = roc_auc_score(df["error"], x)
        contrast.append(dict(feature=c, mean_correct=round(float(x[df["error"] == 0].mean()), 4),
                             mean_error=round(float(x[df["error"] == 1].mean()), 4),
                             median_correct=round(float(x[df["error"] == 0].median()), 4),
                             median_error=round(float(x[df["error"] == 1].median()), 4),
                             auc_error_vs_feature=round(float(auc), 4),
                             direction="higher_in_errors" if auc > 0.5 else "lower_in_errors"))
    ctr = pd.DataFrame(contrast).sort_values("auc_error_vs_feature")
    ctr.to_csv(OUT / "quality_correct_vs_error_contrasts.csv", index=False)

    # ---------- seed stability ----------
    stab = df.groupby("label_name", sort=False).agg(support=("error", "size"), errors=("error", "sum"),
                                                       all_wrong=("all_seeds_wrong", "sum")).reset_index()
    stab["all_wrong_share_of_errors"] = (stab["all_wrong"] / stab["errors"].clip(lower=1)).round(4)
    stab["all_wrong_share_of_class"] = (stab["all_wrong"] / stab["support"]).round(4)
    stab["error_rate"] = (stab["errors"] / stab["support"]).round(4)
    stab = stab.sort_values("support", ascending=False)
    stab.to_csv(OUT / "seed_stability_by_class_stgcn.csv", index=False)

    dist = df["seed_n_correct"].value_counts().sort_index().to_dict()
    # pairwise error overlap
    ep = {sd: set(s[sd].loc[s[sd]["error"] == 1, "window_id"]) for sd in SEEDS}
    pair_overlap = {}
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = SEEDS[i], SEEDS[j]
            pair_overlap[f"s{a}_s{b}"] = dict(intersection=len(ep[a] & ep[b]), union=len(ep[a] | ep[b]),
                                               jaccard=round(len(ep[a] & ep[b]) / len(ep[a] | ep[b]), 4))
    # MLP seed stability
    mm["seed_n_correct"] = ((mm["y_pred"] == mm["y_true"]).astype(int)
                             + (m[42].set_index("row_index").loc[mm["row_index"], "y_pred"].to_numpy() == mm["y_true"]).astype(int)
                             + (m[44].set_index("row_index").loc[mm["row_index"], "y_pred"].to_numpy() == mm["y_true"]).astype(int))
    mm["all_seeds_wrong"] = mm["seed_n_correct"] == 0
    mdist = mm["seed_n_correct"].value_counts().sort_index().to_dict()
    mstab = mm.groupby("label_name").agg(support=("error", "size"), errors=("error", "sum"), all_wrong=("all_seeds_wrong", "sum")).reset_index()
    mstab["all_wrong_share_of_errors"] = (mstab["all_wrong"] / mstab["errors"].clip(lower=1)).round(4)
    mstab["all_wrong_share_of_class"] = (mstab["all_wrong"] / mstab["support"]).round(4)
    mstab.to_csv(OUT / "seed_stability_by_class_mlp.csv", index=False)

    # ---------- error case ranking ----------
    # Priority: model confidence of the WRONG class, descending (most confidently wrong first),
    # tie-break by margin (more decisive error first).
    err42 = df[df["error"] == 1].sort_values(["model_conf", "margin"], ascending=[False, False]).reset_index(drop=True)
    err42.insert(0, "priority_rank", np.arange(1, len(err42) + 1))
    err42["priority_tier"] = np.where(err42["model_conf"] >= 0.9, "A_conf>=0.90",
                               np.where(err42["model_conf"] >= 0.8, "B_0.80-0.90",
                               np.where(err42["model_conf"] >= 0.7, "C_0.70-0.80",
                               np.where(err42["model_conf"] >= 0.5, "D_0.50-0.70", "E_<0.50"))))
    ecols = ["priority_rank", "priority_tier", "window_id", "clip_id", "fold", "label_name", "pred_name",
             "model_conf", "margin", "entropy", "seed_n_correct", "seed_preds", "all_seeds_wrong",
             "mean_conf", "center_mean_conf", "bbox_area_frac", "bbox_aspect", "bbox_w", "bbox_h",
             "track_len", "track_n_windows", "track_n_labels", "near_label_switch", "window_pos_in_track",
             "n_instances_center", "max_iou_other", "mean_disp", "mean_body_disp", "torso_lean_deg",
             "center_frame_id", "center_stem", "center_split", "center_orig_index"]
    err42[ecols].to_csv(OUT / "error_cases_stgcn_seed42_all758.csv", index=False)
    err42[ecols].head(200).to_csv(OUT / "error_cases_stgcn_seed42_top200.csv", index=False)
    err42.loc[err42["all_seeds_wrong"], ecols].to_csv(OUT / "error_cases_stgcn_seed42_allseeds_wrong.csv", index=False)
    err42.loc[err42["model_conf"] >= 0.9, ecols].to_csv(OUT / "error_cases_stgcn_seed42_highconf_ge090.csv", index=False)

    # MLP seed43 error cases
    me = mm[mm["error"] == 1].sort_values(["model_conf", "margin"], ascending=[False, False]).reset_index(drop=True)
    me.insert(0, "priority_rank", np.arange(1, len(me) + 1))
    me["priority_tier"] = np.where(me["model_conf"] >= 0.9, "A_conf>=0.90",
                          np.where(me["model_conf"] >= 0.8, "B_0.80-0.90",
                          np.where(me["model_conf"] >= 0.7, "C_0.70-0.80",
                          np.where(me["model_conf"] >= 0.5, "D_0.50-0.70", "E_<0.50"))))
    mecols = ["priority_rank", "priority_tier", "row_index", "clip_id", "subset", "v2_clip_split", "in_v2_window_clips",
              "image_id", "frame_id", "instance_index", "label_name", "pred_name", "model_conf", "margin", "entropy",
              "seed_n_correct", "all_seeds_wrong", "mean_conf", "valid_ratio", "bbox_x1", "bbox_y1", "bbox_x2",
              "bbox_y2", "bbox_w", "bbox_h", "bbox_area", "bbox_aspect"]
    me[mecols].to_csv(OUT / "error_cases_mlp_seed43_all.csv", index=False)
    me[mecols].head(200).to_csv(OUT / "error_cases_mlp_seed43_top200.csv", index=False)

    # ---------- rare-class error lists ----------
    rare = ["operation", "stoop", "tumble", "climb_over"]
    rare_err = err42[err42["label_name"].isin(rare)].sort_values(["label_name", "model_conf"], ascending=[True, False])
    rare_err[ecols].to_csv(OUT / "rare_class_errors_stgcn_seed42.csv", index=False)
    rare_rows = ccl[ccl["class_name"].isin(rare)].copy()
    rare_rows.to_csv(OUT / "rare_class_summary_stgcn.csv", index=False)
    mrare = mm[mm["label_name"].isin(rare) & (mm["error"] == 1)].sort_values(["label_name", "model_conf"], ascending=[True, False])
    mrare[["row_index", "clip_id", "subset", "image_id", "frame_id", "instance_index", "label_name", "pred_name",
           "model_conf", "seed_n_correct", "mean_conf", "bbox_w", "bbox_h"]] .to_csv(OUT / "rare_class_errors_mlp_seed43.csv", index=False)
    mcl[mcl["class_name"].isin(rare)].to_csv(OUT / "rare_class_summary_mlp.csv", index=False)

    # ---------- cross-model center-frame overlap in the 15 v2-test clips ----------
    v2clips = sorted(mm.loc[mm["subset"] == "v2_test", "clip_id"].unique())
    sg = df[df["clip_id"].isin(v2clips)].copy()
    ml = mm[mm["subset"] == "v2_test"].copy()
    j = sg.merge(ml[["clip_id", "frame_id", "instance_index", "y_true", "y_pred", "model_conf", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]],
                 left_on=["clip_id", "center_frame_id", "center_orig_index"],
                 right_on=["clip_id", "frame_id", "instance_index"], how="left", suffixes=("", "_mlp"))
    print("cross-model merge: stgcn v2 windows", len(sg), "matched", int(j["y_pred"].notna().sum()))
    matched = j[j["y_pred"].notna()].copy()
    assert (matched["y_true"] == matched["y_true_mlp"]).all()
    # bbox agreement check (same person?)
    for a, b in (("bbox_x1", "bbox_x1_mlp"), ("bbox_y1", "bbox_y1_mlp"), ("bbox_x2", "bbox_x2_mlp"), ("bbox_y2", "bbox_y2_mlp")):
        d = (matched[a].astype(float) - matched[b].astype(float)).abs()
        print("bbox diff", a, round(float(d.max()), 2), round(float(d.mean()), 2))
    matched["stgcn_correct"] = (matched["y_pred"] == matched["y_true"]).astype(int)
    matched["mlp_correct"] = (matched["y_pred_mlp"] == matched["y_true"]).astype(int)
    matched["agree"] = (matched["y_pred"] == matched["y_pred_mlp"]).astype(int)
    out = matched[["window_id", "clip_id", "fold", "y_true", "label_name", "y_pred", "model_conf", "stgcn_correct",
                   "y_pred_mlp", "model_conf_mlp", "mlp_correct", "agree", "seed_n_correct", "center_frame_id", "center_orig_index"]].copy()
    out["pred_name"] = out["y_pred"].map(dict(enumerate(CLASSES)))
    out["pred_name_mlp"] = out["y_pred_mlp"].map(dict(enumerate(CLASSES)))
    out.to_csv(OUT / "cross_model_center_overlap_v2test.csv", index=False)

    cross = dict(n_stgcn_v2_windows=int(len(sg)), n_matched=int(len(matched)),
                 stgcn_accuracy=round(float(matched["stgcn_correct"].mean()), 4),
                 mlp_accuracy_same_centers=round(float(matched["mlp_correct"].mean()), 4),
                 agreement=round(float(matched["agree"].mean()), 4),
                 both_correct=int((matched["stgcn_correct"] == 1) & (matched["mlp_correct"] == 1) and 0) if False else int(((matched["stgcn_correct"] == 1) & (matched["mlp_correct"] == 1)).sum()),
                 stgcn_only=int(((matched["stgcn_correct"] == 1) & (matched["mlp_correct"] == 0)).sum()),
                 mlp_only=int(((matched["stgcn_correct"] == 0) & (matched["mlp_correct"] == 1)).sum()),
                 both_wrong=int(((matched["stgcn_correct"] == 0) & (matched["mlp_correct"] == 0)).sum()))

    # ---------- write summary JSON ----------
    summary = dict(
        class_names=CLASSES,
        primary_models={"stgcn": "STGCN AUG seed42, 3-fold clip-grouped OOF, 1936 windows",
                        "mlp": "MLP M0 seed43, old test 4186 samples (3938 v2-test subset + 248 extra-clip samples)"},
        metrics={k: {kk: vv for kk, vv in v.items() if not kk.startswith("per_class_")} for k, v in met.iterrows()},
        stgcn_3seed=seed_summary,
        seed_agreement_stgcn=dict(seed_n_correct_dist={str(k): int(v) for k, v in dist.items()},
                                  any_seed_correct=round(float((df["seed_n_correct"] > 0).mean()), 4),
                                  all_seeds_wrong=round(float((df["seed_n_correct"] == 0).mean()), 4),
                                  pairwise_error_overlap=pair_overlap),
        seed_agreement_mlp=dict(seed_n_correct_dist={str(k): int(v) for k, v in mdist.items()},
                                all_seeds_wrong=round(float((mm["seed_n_correct"] == 0).mean()), 4)),
        concentration=dict(
            stgcn_total_errors=int(total_err),
            top5_error_share=round(float(cclip.head(5)["error_share_of_all_errors"].sum()), 4),
            top10_error_share=round(float(cclip.head(10)["error_share_of_all_errors"].sum()), 4),
            n_clips_zero_error=int((cclip["n_errors"] == 0).sum()),
            n_clips_all_wrong=int((cclip["error_rate"] == 1).sum()),
            clip_error_rate_mean=round(float(cclip["error_rate"].mean()), 4),
            clip_error_rate_sd=round(float(cclip["error_rate"].std(ddof=1)), 4),
            n_tracks=int(len(tdf)),
            n_tracks_all_wrong=int(tdf["all_wrong"].sum()),
            n_tracks_all_correct=int(tdf["all_correct"].sum()),
            all_wrong_track_error_windows=int(tdf.loc[tdf["all_wrong"], "n_errors"].sum()),
            all_wrong_track_error_share=round(float(tdf.loc[tdf["all_wrong"], "n_errors"].sum() / total_err), 4),
            tracks_mean_windows=round(float(tdf["n_windows"].mean()), 2),
            tracks_max_windows=int(tdf["n_windows"].max()),
            n_multilabel_tracks=int((tdf["n_labels"] > 1).sum()),
            n_near_label_switch_windows=int(df["near_label_switch"].sum()),
            near_label_switch_error_rate=round(float(df.loc[df["near_label_switch"], "error"].mean()), 4),
            other_error_rate=round(float(df.loc[~df["near_label_switch"], "error"].mean()), 4)),
        high_conf=dict(ge_090_n=int((df["model_conf"] >= 0.9).sum()), ge_090_errors=int(df.loc[df["model_conf"] >= 0.9, "error"].sum()),
                       ge_090_error_share=round(float(df.loc[df["model_conf"] >= 0.9, "error"].sum() / total_err), 4),
                       ge_095_n=int((df["model_conf"] >= 0.95).sum()), ge_095_errors=int(df.loc[df["model_conf"] >= 0.95, "error"].sum()),
                       ge_099_n=int((df["model_conf"] >= 0.99).sum()), ge_099_errors=int(df.loc[df["model_conf"] >= 0.99, "error"].sum())),
        cross_model_v2test=cross,
        rare_classes=rare,
    )
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote all analysis tables")
    print(json.dumps(summary["seed_agreement_stgcn"], indent=1))
    print(json.dumps(summary["concentration"], indent=1))
    print(json.dumps(summary["high_conf"], indent=1))
    print(json.dumps(cross, indent=1))


if __name__ == "__main__":
    main()
