#!/usr/bin/env python
"""Training-only augmentations for the STGCN tuning experiments.

All functions operate on the stored tensor layout (..., 4, T, V) or
(..., 4, T, V, M) with channels [x_std, y_std, confidence, valid_mask].
The x/y channels are standardised with the *training-fold* statistics from
dataset_meta.json (`coordinate_normalization.standardization_train_only`).

Horizontal mirroring is applied in bounding-box normalised coordinates:
    x_norm = inverse_standardize(x_std, stats)
    x_norm' = -x_norm after swapping the left/right keypoint pairs
    x_std' = standardize(x_norm', stats)
Equivalently x_std' = -x_std - 2*mean_x/std_x for valid entries.  The
valid_mask/confidence/x/y channels are permuted together so validity follows
the keypoint: invalid entries stay all-zero.

Gaussian jitter has sigma=0.01 in bounding-box-normalised x/y units (NOT in
the standardised units): noise is added to x_norm/y_norm before
re-standardisation.  All randomness comes from a supplied torch.Generator or
an explicit integer seed; the global RNG is never touched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch

NUM_KEYPOINTS = 14
NUM_CHANNELS = 4

# Left/right keypoint pairs for the 14-keypoint CrowdPose layout:
# 0/1 shoulder, 2/3 elbow, 4/5 wrist, 6/7 hip, 8/9 knee, 10/11 ankle;
# 12 top_head and 13 neck are mid-line keypoints and do not move.
HFLIP_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11),
)


def hflip_permutation(num_nodes: int = NUM_KEYPOINTS) -> list[int]:
    """Return the keypoint index permutation used by horizontal mirroring."""
    if int(num_nodes) != NUM_KEYPOINTS:
        raise ValueError(f'expected {NUM_KEYPOINTS} keypoints, got {num_nodes!r}')
    perm = list(range(NUM_KEYPOINTS))
    for left, right in HFLIP_PAIRS:
        perm[left], perm[right] = perm[right], perm[left]
    return perm


HFLIP_PERMUTATION: tuple[int, ...] = tuple(hflip_permutation())


@dataclass(frozen=True)
class StandardizationStats:
    """Train-fold-only coordinate standardisation statistics (bbox-normalised -> std)."""

    mean_x: float
    std_x: float
    mean_y: float
    std_y: float

    def __post_init__(self) -> None:
        values = (self.mean_x, self.std_x, self.mean_y, self.std_y)
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in values):
            raise ValueError(f'standardization stats must be finite numbers, got {values!r}')
        if float(self.std_x) <= 0.0 or float(self.std_y) <= 0.0:
            raise ValueError(f'standardization std must be positive, got std_x={self.std_x!r}, std_y={self.std_y!r}')

    def to_dict(self) -> dict[str, float]:
        return {
            'mean_x': float(self.mean_x),
            'std_x': float(self.std_x),
            'mean_y': float(self.mean_y),
            'std_y': float(self.std_y),
        }


def stats_from_metadata(meta: Mapping[str, Any]) -> StandardizationStats:
    """Load the train-only mean/std used to standardise the stored x/y channels."""
    if not isinstance(meta, Mapping):
        raise TypeError('metadata must be a mapping')
    cn = meta.get('coordinate_normalization') or {}
    raw = cn.get('standardization_train_only') if isinstance(cn, Mapping) else None
    if raw is None:
        raw = meta.get('standardization_train_only')
    if not isinstance(raw, Mapping):
        raise ValueError(
            'metadata has no coordinate_normalization.standardization_train_only block; '
            'cannot undo the stored coordinate standardisation for augmentation'
        )
    missing = [k for k in ('mean_x', 'std_x', 'mean_y', 'std_y') if k not in raw]
    if missing:
        raise ValueError(f'standardization stats missing keys: {missing}')
    return StandardizationStats(
        mean_x=float(raw['mean_x']),
        std_x=float(raw['std_x']),
        mean_y=float(raw['mean_y']),
        std_y=float(raw['std_y']),
    )


def standardize_x(x_norm: torch.Tensor, stats: StandardizationStats) -> torch.Tensor:
    """BBox-normalised x -> stored standardised x (using this fold's train stats)."""
    return (x_norm - stats.mean_x) / stats.std_x


def inverse_standardize_x(x_std: torch.Tensor, stats: StandardizationStats) -> torch.Tensor:
    """Stored standardised x -> bounding-box-normalised x coordinates."""
    return x_std * stats.std_x + stats.mean_x


def inverse_standardize_y(y_std: torch.Tensor, stats: StandardizationStats) -> torch.Tensor:
    """Stored standardised y -> bounding-box-normalised y coordinates."""
    return y_std * stats.std_y + stats.mean_y


def _as_5d(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f'expected a torch.Tensor, got {type(x).__name__}')
    if not x.is_floating_point():
        raise TypeError(f'expected a floating point tensor, got dtype {x.dtype}')
    if x.ndim == 4:
        return x.unsqueeze(-1), True
    if x.ndim == 5:
        return x, False
    raise ValueError(f'expected (...,4,T,V) or (...,4,T,V,M), got shape {tuple(x.shape)}')


def _check_channels(x5: torch.Tensor) -> None:
    if x5.shape[1] != NUM_CHANNELS:
        raise ValueError(f'expected 4 channels [x_std,y_std,confidence,valid_mask], got shape {tuple(x5.shape)}')


def _restore_dim(x: torch.Tensor, squeezed: bool) -> torch.Tensor:
    return x.squeeze(-1) if squeezed else x


def _init_generator(generator: torch.Generator | None, seed: int | None) -> torch.Generator:
    if generator is not None and seed is not None:
        raise ValueError('pass either generator or seed, not both')
    if generator is not None:
        if not isinstance(generator, torch.Generator):
            raise TypeError('generator must be a torch.Generator')
        return generator
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(int(seed))
    return gen


def _draw_uniform(shape: tuple[int, ...], like: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Uniform[0,1) draw on the generator's device (CPU generator is portable)."""
    gdev = generator.device
    if gdev.type == like.device.type:
        return torch.rand(shape, generator=generator, dtype=like.dtype, device=like.device)
    return torch.rand(shape, generator=generator, dtype=like.dtype, device=gdev).to(like.device)


def _draw_normal(shape: tuple[int, ...], like: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    gdev = generator.device
    if gdev.type == like.device.type:
        return torch.randn(shape, generator=generator, dtype=like.dtype, device=like.device)
    return torch.randn(shape, generator=generator, dtype=like.dtype, device=gdev).to(like.device)


def mirror_x(x: torch.Tensor, stats: StandardizationStats) -> torch.Tensor:
    """Mirror a batch horizontally, swapping left/right keypoints and their masks.

    Input/return shape (...,4,T,V) or (...,4,T,V,M); the input is not modified.
    Invalid pixels (valid_mask == 0) are forced to all-zero in all four channels.
    """
    x5, squeezed = _as_5d(x)
    _check_channels(x5)
    if x5.size(3) != NUM_KEYPOINTS:
        raise ValueError(f'expected V={NUM_KEYPOINTS}, got {x5.size(3)}')
    perm = torch.tensor(HFLIP_PERMUTATION, dtype=torch.long, device=x5.device)
    xp = x5.index_select(3, perm)  # validity, confidence and x/y all move with the keypoint
    valid = xp[:, 3] > 0
    zero = torch.zeros((), dtype=xp.dtype, device=xp.device)
    # undo the train-fold standardisation, flip around x=0 in bbox-normalised space,
    # then apply the same standardisation again (only for valid entries).
    x_norm_flipped = -inverse_standardize_x(xp[:, 0], stats)
    x_std_flipped = standardize_x(x_norm_flipped, stats)
    out = xp.clone()
    out[:, 0] = torch.where(valid, x_std_flipped, zero)
    out[:, 1] = torch.where(valid, xp[:, 1], zero)
    out[:, 2] = torch.where(valid, xp[:, 2], zero)
    out[:, 3] = torch.where(valid, xp[:, 3], zero)
    return _restore_dim(out, squeezed)


def hflip_batch(
    x: torch.Tensor,
    stats: StandardizationStats,
    generator: torch.Generator | None = None,
    seed: int | None = None,
    p_mirror: float = 0.5,
) -> torch.Tensor:
    """Randomly mirror whole windows with probability p_mirror (per sample)."""
    if not 0.0 <= float(p_mirror) <= 1.0:
        raise ValueError(f'p_mirror must be in [0,1], got {p_mirror!r}')
    if generator is not None and seed is not None:
        raise ValueError('pass either generator or seed, not both')
    x5, squeezed = _as_5d(x)
    _check_channels(x5)
    if float(p_mirror) <= 0.0:
        return x.clone()
    if float(p_mirror) >= 1.0:
        return mirror_x(x, stats)
    gen = _init_generator(generator, seed)
    n = int(x5.shape[0])
    u = _draw_uniform((n,), x5, gen)
    flags = (u < float(p_mirror)).nonzero(as_tuple=False).reshape(-1).tolist()
    out = x5.clone()
    if flags:
        out[flags] = mirror_x(x5[flags], stats)
    return _restore_dim(out, squeezed)


def add_gaussian_jitter(
    x: torch.Tensor,
    stats: StandardizationStats,
    sigma: float = 0.01,
    generator: torch.Generator | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """Add N(0, sigma) noise in bounding-box-normalised x/y units (valid entries only).

    sigma=0.01 means the noise std is 0.01 in x_norm/y_norm units, i.e.
    sigma_x_std = 0.01/std_x and sigma_y_std = 0.01/std_y after standardisation.
    Confidence and valid_mask are untouched; invalid entries stay all-zero.
    """
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f'sigma must be a finite non-negative number, got {sigma!r}')
    if generator is not None and seed is not None:
        raise ValueError('pass either generator or seed, not both')
    x5, squeezed = _as_5d(x)
    _check_channels(x5)
    if sigma == 0.0:
        return x.clone()
    gen = _init_generator(generator, seed)
    valid = x5[:, 3] > 0
    zero = torch.zeros((), dtype=x5.dtype, device=x5.device)
    n, _, t, v, m = x5.shape
    coords_noise = _draw_normal((n, 2, t, v, m), x5, gen) * sigma
    x_norm = inverse_standardize_x(x5[:, 0], stats) + coords_noise[:, 0]
    y_norm = inverse_standardize_y(x5[:, 1], stats) + coords_noise[:, 1]
    out = x5.clone()
    out[:, 0] = torch.where(valid, (x_norm - stats.mean_x) / stats.std_x, zero)
    out[:, 1] = torch.where(valid, (y_norm - stats.mean_y) / stats.std_y, zero)
    return _restore_dim(out, squeezed)


def zero_valid_points(
    x: torch.Tensor,
    p_joint_zero: float = 0.05,
    generator: torch.Generator | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """Zero all four channels of each valid keypoint position with prob p_joint_zero.

    Each valid (t, v) entry is independently dropped.  A dropped keypoint has
    x_std, y_std, confidence and valid_mask all set to 0 so downstream
    reliability/graph code treats it as invalid.
    """
    p = float(p_joint_zero)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f'p_joint_zero must be in [0,1], got {p_joint_zero!r}')
    if generator is not None and seed is not None:
        raise ValueError('pass either generator or seed, not both')
    x5, squeezed = _as_5d(x)
    _check_channels(x5)
    valid = x5[:, 3] > 0
    if p <= 0.0 or not bool(valid.any()):
        return x.clone()
    gen = _init_generator(generator, seed)
    if p >= 1.0:
        drop = valid
    else:
        u = _draw_uniform(tuple(valid.shape), x5, gen)
        drop = valid & (u < p)
    if not bool(drop.any()):
        return x.clone()
    out = x5.clone()
    out = out.masked_fill(drop.unsqueeze(1), 0.0)  # (N,4,T,V,M) all four channels
    return _restore_dim(out, squeezed)


def augment_batch(
    x: torch.Tensor,
    stats: StandardizationStats,
    generator: torch.Generator | None = None,
    seed: int | None = None,
    p_mirror: float = 0.5,
    sigma: float = 0.01,
    p_joint_zero: float = 0.05,
) -> torch.Tensor:
    """Apply hflip -> Gaussian jitter -> valid-point zeroing to a training batch.

    Deterministic given (seed) or a persistent generator: the same seed on the
    same CPU tensor produces bit-identical output.  Callers must only invoke
    this on training batches, before moving the batch to the model device; the
    validation loader is never augmented.
    """
    if generator is not None and seed is not None:
        raise ValueError('pass either generator or seed, not both')
    gen = _init_generator(generator, seed)
    out = hflip_batch(x, stats, generator=gen, p_mirror=p_mirror)
    out = add_gaussian_jitter(out, stats, sigma=sigma, generator=gen)
    out = zero_valid_points(out, p_joint_zero=p_joint_zero, generator=gen)
    return out


__all__ = [
    'HFLIP_PAIRS', 'HFLIP_PERMUTATION', 'StandardizationStats',
    'hflip_permutation', 'stats_from_metadata', 'standardize_x',
    'inverse_standardize_x', 'inverse_standardize_y', 'mirror_x',
    'hflip_batch', 'add_gaussian_jitter', 'zero_valid_points', 'augment_batch',
]
