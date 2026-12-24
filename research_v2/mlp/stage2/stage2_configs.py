#!/usr/bin/env python
"""Stage-2 (task-16) pre-registered sampler definitions for MLP v2 CV.

All stage-2 candidates keep the stage-1 training recipe fixed and only change the
per-sample sampling weights applied to the fold-TRAIN rows. No val/test information
is used. Formulas are documented in stage2/STAGE2_PREREGISTRATION.md.
"""
from __future__ import annotations

from typing import Any

import numpy as np

CLASS_NAMES = ["walking", "sitting", "standing", "operation", "stoop", "lean_against", "tumble", "climb_over"]
RARE_CLASSES = ["operation", "tumble", "climb_over"]
RARE_IDX = [3, 6, 7]
STOOP_IDX = 4

ALPHA_CONFIGS = {"alpha0.25": 0.25, "alpha0.35": 0.35}
TARGETED_CONFIGS = {
    "target3_x2": {"family": "targeted_three", "rare_mult": 2.0, "stoop_mult": None},
    "target3_x4": {"family": "targeted_three", "rare_mult": 4.0, "stoop_mult": None},
    "target4_x2_stoop1.5": {"family": "targeted_four", "rare_mult": 2.0, "stoop_mult": 1.5},
}
CONFIG_ORDER = ["alpha0.25", "alpha0.35", "target3_x2", "target3_x4", "target4_x2_stoop1.5"]
SAMPLER_FAMILY = {c: "alpha" for c in ALPHA_CONFIGS}
SAMPLER_FAMILY.update({c: TARGETED_CONFIGS[c]["family"] for c in TARGETED_CONFIGS})

TARGET_FORMULA = (
    "e_c = m_c * n_c, where n_c = fold-train class count and e_c = expected sampler draws per epoch; "
    "sum_c e_c = n_train. Boosted classes use m_c = r (rare) and optional m_stoop = s; "
    "all remaining classes share tau = (n_train - sum_boosted m_c n_c) / sum_other n_c so their "
    "natural mutual ratios are preserved. Per-sample weight = m_c; WeightedRandomSampler draws i "
    "with probability w_i / sum(w)."
)


def build_sampler_design(train_counts: Any, config: str, seed: int) -> dict[str, Any]:
    """Return class weights + audit docs for one (fold-train counts, config) pair."""
    n = np.asarray(train_counts, dtype=np.float64)
    if n.shape != (8,) or not np.isfinite(n).all() or (n <= 0).any():
        raise ValueError(f"bad train_counts: {train_counts!r}")
    n_train = float(n.sum())
    if config in ALPHA_CONFIGS:
        alpha = float(ALPHA_CONFIGS[config])
        wc = n ** (-alpha)
        doc: dict[str, Any] = {"family": "alpha", "alpha": alpha,
                               "class_weight_formula": "w_c = n_c^{-alpha} (train labels only)"}
    elif config in TARGETED_CONFIGS:
        spec = TARGETED_CONFIGS[config]
        r = float(spec["rare_mult"])
        s = spec["stoop_mult"]
        boosted = list(RARE_IDX)
        if s is not None:
            boosted.append(STOOP_IDX)
        other = [c for c in range(8) if c not in boosted]
        mult = np.zeros(8, dtype=np.float64)
        for c in RARE_IDX:
            mult[c] = r
        if s is not None:
            mult[STOOP_IDX] = float(s)
        boosted_mass = float((mult[boosted] * n[boosted]).sum())
        tau = (n_train - boosted_mass) / float(n[other].sum())
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError(f"non-positive tau {tau} for config={config} counts={train_counts}")
        mult[other] = tau
        wc = mult
        doc = {"family": spec["family"], "alpha": None, "formula": TARGET_FORMULA,
               "rare_multiplier": r, "stoop_multiplier": (None if s is None else float(s)),
               "other_class_multiplier_tau": float(tau),
               "boosted_classes": [CLASS_NAMES[c] for c in boosted],
               "other_classes": [CLASS_NAMES[c] for c in other],
               "per_class_multiplier": wc.tolist()}
    else:
        raise KeyError(config)
    exp = wc * n
    exp_frac = exp / exp.sum()
    exp_count = exp_frac * n_train
    doc.update({
        "type": "WeightedRandomSampler", "replacement": True,
        "num_samples_per_epoch": int(round(n_train)),
        "weights_source": "fold-train labels only",
        "class_weights": wc.tolist(),
        "expected_draw_count_per_epoch": exp_count.tolist(),
        "expected_draw_fraction": exp_frac.tolist(),
        "expected_count_ratio_to_natural": (exp_count / n).tolist(),
        "class_weight_mean_per_sample": float((n * wc).sum() / n_train),
        "generator": "torch.Generator(device='cpu').manual_seed(seed), persistent across epochs",
        "draw_order": "WeightedRandomSampler(weights=sample_weights, num_samples=len(train), replacement=True, generator=g)",
        "sample_weights_definition": "sample_weights = class_weights[y_train] (float64); no other weighting/loss change",
    })
    return {"config": config, "seed": int(seed), "family": SAMPLER_FAMILY[config],
            "class_weights": wc.tolist(), "expected_draw_count_per_epoch": exp_count.tolist(),
            "expected_draw_fraction": exp_frac.tolist(),
            "expected_count_ratio_to_natural": (exp_count / n).tolist(), "doc": doc}
