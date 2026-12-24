#!/usr/bin/env python
"""Tuning-only model and class-weight helpers for STGCN anti-overfitting runs.

Kept separate from model_variants.py so the formal B0/C1/C2 definitions remain
untouched; build_tuned_model only forwards the tuning knobs to the existing
factory.  C1N/C2N are convenience aliases for C1/C2 with --reliability-normalized.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_STGCN_WORK = _HERE.parent
if str(_STGCN_WORK) not in sys.path:
    sys.path.insert(0, str(_STGCN_WORK))

import model_variants as mv

CLASS_WEIGHTING_MODES = ('none', 'mild', 'balanced')
VARIANT_CHOICES = ('B0', 'C1', 'C2', 'C1N', 'C2N')
VARIANT_ALIASES = {'C1N': 'C1', 'C2N': 'C2'}


def class_weights_from_labels(
    labels,
    mode: str = 'none',
    num_classes: int = mv.NUM_CLASSES,
):
    """Return (weights or None, per-class train counts) for the requested mode.

    Counts are computed from this fold's training labels only.

    mode='none'     -> (None, counts): unweighted CrossEntropyLoss.
    mode='balanced' -> w_c = n / (K * n_c) for present classes, 0 for absent
                       classes (identical to train_eval.class_weights_from_labels).
    mode='mild'     -> w_c proportional to n_c**-0.5 over the classes present in
                       the training labels, then divided by the mean of those
                       present-class weights so their mean is exactly 1.0;
                       absent classes receive 0 weight.  No class is silently
                       dropped: if a train class is missing its weight is 0 and
                       an explicit warning is printed by the training entry.

    No-sample / all-absent protection: empty labels return all-zero counts and
    weights (never NaN/inf).  A single present class gets weight 1.0 in mild.
    """
    mode = str(mode).lower()
    if mode not in CLASS_WEIGHTING_MODES:
        raise ValueError(f'class_weighting must be one of {CLASS_WEIGHTING_MODES}, got {mode!r}')
    raw = np.asarray(labels).reshape(-1)
    if raw.size > 0 and not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f'labels must be integers, got dtype {raw.dtype}')
    if raw.size > 0:
        lo = int(raw.min())
        hi = int(raw.max())
        if lo < 0 or hi >= int(num_classes):
            raise ValueError(f'labels out of range [0,{num_classes - 1}]: min={lo}, max={hi}')
    counts = np.bincount(raw.astype(np.int64), minlength=int(num_classes)).astype(np.int64)
    if counts.shape[0] != int(num_classes):
        raise ValueError(f'labels produce more than {num_classes} classes')
    n = int(raw.size)
    present = counts > 0
    if mode == 'none':
        return None, counts
    if mode == 'balanced':
        w = np.zeros(int(num_classes), dtype=np.float64)
        if n > 0:
            w[present] = n / (float(num_classes) * counts[present].astype(np.float64))
        return w, counts
    # mild: inverse square-root frequency over classes present in this fold's train labels
    w = np.zeros(int(num_classes), dtype=np.float64)
    if present.any():
        raw_w = counts[present].astype(np.float64) ** -0.5
        w[present] = raw_w / raw_w.mean()  # mean over present classes == 1.0
    return w, counts


def mild_class_weights(labels, num_classes: int = mv.NUM_CLASSES):
    """Convenience wrapper: mild inverse-sqrt class weights and counts."""
    return class_weights_from_labels(labels, mode='mild', num_classes=num_classes)


def resolve_variant(variant: str, reliability_normalized: bool = False) -> tuple[str, str]:
    """Return (base_variant, reliability_mode) for CLI/checkpoint bookkeeping.

    C1N/C2N aliases imply reliability_mode='normalized'.  The normalized mode
    is only valid for C1/C2 (B0 has no reliability gate).
    """
    v = str(variant).strip().upper()
    flag = bool(reliability_normalized)
    if v in VARIANT_ALIASES:
        base = VARIANT_ALIASES[v]
        mode = 'normalized'
    elif v in mv.VARIANTS:
        base = v
        mode = 'normalized' if flag else 'raw'
    else:
        raise ValueError(f'unknown variant {variant!r}; expected one of {VARIANT_CHOICES}')
    if base == 'B0' and mode == 'normalized':
        raise ValueError('reliability-normalized applies only to C1/C2 (B0 has no reliability gate)')
    if mode not in mv.RELIABILITY_MODES:
        raise ValueError(f'invalid reliability mode {mode!r}')
    return base, mode


def build_tuned_model(
    variant: str,
    norm_axis: str = mv.DEFAULT_NORM_AXIS,
    eps: float = mv.DEFAULT_EPS,
    reliability_mode: str = 'raw',
    dropout: float = 0.0,
    **kwargs,
):
    """Build B0/C1/C2 with optional dropout and normalized reliability.

    Passes dropout through the official Model -> st_gcn path (st_gcn dropout
    default is 0, so dropout=0.0 reproduces the pre-tuning baseline exactly).
    C1N/C2N aliases are accepted here as well as C1/C2 + reliability_mode.
    """
    if reliability_mode not in mv.RELIABILITY_MODES:
        raise ValueError(f'reliability_mode must be one of {mv.RELIABILITY_MODES}, got {reliability_mode!r}')
    base, mode = resolve_variant(variant, reliability_normalized=(reliability_mode == 'normalized'))
    drop = float(dropout)
    if not 0.0 <= drop <= 1.0:
        raise ValueError(f'dropout must be in [0,1], got {dropout!r}')
    return mv.build_model(
        base,
        norm_axis=norm_axis,
        eps=eps,
        reliability_mode=mode,
        dropout=drop,
        **kwargs,
    )


def tuning_model_config(
    variant: str,
    norm_axis: str = mv.DEFAULT_NORM_AXIS,
    eps: float = mv.DEFAULT_EPS,
    reliability_mode: str = 'raw',
    dropout: float = 0.0,
) -> dict:
    """Resolve aliases then return model_variants.model_config with tuning keys."""
    base, mode = resolve_variant(variant, reliability_normalized=(reliability_mode == 'normalized'))
    return mv.model_config(base, norm_axis=norm_axis, eps=eps, reliability_mode=mode, dropout=float(dropout))


def variant_label(base_variant: str, reliability_mode: str = 'raw') -> str:
    """Short display name: C1 + normalized -> C1N (same as the CLI alias)."""
    return f'{base_variant}N' if reliability_mode == 'normalized' else str(base_variant)


__all__ = [
    'CLASS_WEIGHTING_MODES', 'VARIANT_CHOICES', 'VARIANT_ALIASES',
    'class_weights_from_labels', 'mild_class_weights', 'resolve_variant',
    'build_tuned_model', 'tuning_model_config', 'variant_label',
]
