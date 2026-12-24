#!/usr/bin/env python
'''Unit and synthetic end-to-end tests for the tuning_v3 entrypoint.

Run either:
    python stgcn_work/tuning_v3/test_tuning.py
    pytest -q stgcn_work/tuning_v3/test_tuning.py

No real data is modified or read: every test uses small synthetic CPU tensors
and a temporary toy fold with only train/val splits.
'''
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_STGCN_WORK = _HERE.parent
for _p in (str(_STGCN_WORK), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import augment_tuning as at
import model_tuning as mt
import model_variants as mv
import train_eval as te
import train_tune as tt

# Keep the CPU tests small and deterministic without oversubscribing threads.
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

SYNTH_STATS = at.StandardizationStats(mean_x=0.137, std_x=0.41, mean_y=-0.073, std_y=0.52)
SYNTH_CLASS_NAMES = [
    'walking', 'sitting', 'standing', 'operation',
    'stoop', 'lean_against', 'tumble', 'climb_over',
]
SYNTH_KEYPOINT_NAMES = [
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle',
    'top_head', 'neck',
]


def _assert_nested_close(a, b, path='root', atol=1e-12, rtol=0.0):
    '''Recursively compare JSON-like values with an absolute tolerance.'''
    if isinstance(a, dict):
        assert isinstance(b, dict), f'{path}: type mismatch'
        assert set(a) == set(b), f'{path}: keys differ {set(a) ^ set(b)}'
        for k in a:
            _assert_nested_close(a[k], b[k], f'{path}.{k}', atol=atol, rtol=rtol)
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f'{path}: length mismatch'
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_nested_close(x, y, f'{path}[{i}]', atol=atol, rtol=rtol)
    elif isinstance(a, bool) or isinstance(b, bool):
        assert a == b, f'{path}: {a!r} != {b!r}'
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        assert math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol), f'{path}: {a!r} != {b!r}'
    else:
        assert a == b, f'{path}: {a!r} != {b!r}'


def _make_batch(n=8, t=8, v=14, seed=0):
    '''Synthetic stored-layout batch: (N,4,T,V,1), channels x,y,conf,mask.'''
    g = torch.Generator().manual_seed(int(seed))
    x = torch.zeros((n, 4, t, v, 1), dtype=torch.float32)
    mask = (torch.rand((n, t, v, 1), generator=g) < 0.8).float()
    mask[:, 0, 0, :] = 1.0  # guarantee a few valid points in every window
    conf = torch.rand((n, t, v, 1), generator=g) * 0.9 + 0.1
    xs = torch.randn((n, t, v, 1), generator=g) * 0.8
    ys = torch.randn((n, t, v, 1), generator=g) * 0.8
    x[:, 0] = xs * mask
    x[:, 1] = ys * mask
    x[:, 2] = conf * mask
    x[:, 3] = mask
    return x


def _write_toy_fold(root):
    '''Write a tiny 8-class/14-keypoint/train+val-only fold to a temp directory.'''
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    x_train = _make_batch(14, seed=101)
    x_val = _make_batch(8, seed=202)
    y_train = np.array([0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 0, 1, 2], dtype=np.int64)
    y_val = np.arange(8, dtype=np.int64)
    assert len(y_train) == 14 and len(y_val) == 8
    np.save(root / 'train_data.npy', x_train.numpy().astype(np.float32))
    np.save(root / 'val_data.npy', x_val.numpy().astype(np.float32))
    for split, labels in (('train', y_train), ('val', y_val)):
        names = [f'{split}_window_{i:02d}' for i in range(len(labels))]
        with open(root / f'{split}_label.pkl', 'wb') as f:
            pickle.dump((names, labels), f)
    meta = {
        'schema_version': 'tuning_v3_synthetic_test_v1',
        'dataset': 'synthetic_toy_for_unit_tests_only',
        'class_names': list(SYNTH_CLASS_NAMES),
        'num_classes': 8,
        'num_keypoints': 14,
        'T': 8,
        'M': 1,
        'keypoint_names': list(SYNTH_KEYPOINT_NAMES),
        'coordinate_normalization': {
            'standardization_train_only': SYNTH_STATS.to_dict(),
        },
    }
    (root / 'dataset_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return root


def test_cli_defaults_and_validation():
    ap = tt.build_parser()
    a = ap.parse_args([])
    assert a.variant == 'B0' and a.seed == 42 and a.epochs == 30 and a.batch_size == 32
    assert a.label_smoothing == 0.0 and a.class_weighting == 'none' and a.augment is False
    assert a.dropout == 0.0 and a.reliability_normalized is False
    assert a.fold_dir is None and a.data_dir is None
    dd, base, mode = tt.resolve_run_settings(a)
    assert dd == Path(te.DEFAULT_DATA_DIR).resolve(), (dd, te.DEFAULT_DATA_DIR)
    assert (base, mode) == ('B0', 'raw')
    assert tt.default_run_name(a, base, mode) == 'B0_seed42'

    c1n = ap.parse_args([
        '--variant', 'C1N', '--seed', '43', '--label-smoothing', '0.1',
        '--class-weighting', 'mild', '--augment', '--dropout', '0.3',
        '--weight-decay', '0.0002', '--lr', '0.0005', '--epochs', '10',
        '--batch-size', '16',
    ])
    dd2, base2, mode2 = tt.resolve_run_settings(c1n)
    assert (base2, mode2) == ('C1', 'normalized')
    assert tt.default_run_name(c1n, base2, mode2) == (
        'C1N_seed43_ls0.1_mild_aug_dropout0.3_wd0.0002_lr0.0005_ep10_bs16'
    )

    with tempfile.TemporaryDirectory(prefix='stgcn_tune_cli_') as tmp:
        same = str(Path(tmp) / 'fold')
        b = ap.parse_args(['--fold-dir', same, '--data-dir', same])
        dd3, base3, mode3 = tt.resolve_run_settings(b)
        assert dd3 == Path(same).resolve() and (base3, mode3) == ('B0', 'raw')
        c = ap.parse_args(['--fold-dir', str(Path(tmp) / 'a'), '--data-dir', str(Path(tmp) / 'b')])
        try:
            tt.resolve_run_settings(c)
        except ValueError:
            pass
        else:
            raise AssertionError('conflicting --fold-dir/--data-dir must be rejected')
    for bad in (['--variant', 'B0', '--reliability-normalized'],
                ['--label-smoothing', '-0.1'], ['--label-smoothing', '1.0'],
                ['--dropout', '-0.1'], ['--dropout', '1.0']):
        bad_args = ap.parse_args(bad)
        try:
            tt.resolve_run_settings(bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f'invalid settings accepted: {bad}')


def test_label_smoothing_ce():
    torch.manual_seed(0)
    B, K = 5, 8
    logits = torch.randn(B, K, dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0, 2, 7, 4, 1], dtype=torch.long)
    ar = torch.arange(B)
    for eps in (0.0, 0.05, 0.1, 0.2):
        loss = tt.make_criterion(None, eps, 'cpu')(logits, target)
        assert bool(torch.isfinite(loss)), eps
        assert float(loss.detach()) > 0.0
        logp = torch.log_softmax(logits, dim=1)
        expected = (-(1.0 - eps) * logp[ar, target] - eps * logp.mean(dim=1)).mean()
        torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
        ref = F.cross_entropy(logits, target, label_smoothing=eps)
        torch.testing.assert_close(loss, ref, rtol=1e-12, atol=1e-12)
    zero_loss = tt.make_criterion(None, 0.0, 'cpu')(logits, target)
    torch.testing.assert_close(zero_loss, F.cross_entropy(logits, target), rtol=0.0, atol=0.0)

    # weighted CE + smoothing must be finite and give finite non-zero gradients
    weights = torch.tensor([0.5, 1.0, 1.5, 2.0, 1.0, 0.75, 1.25, 2.5], dtype=torch.float32)
    lg = logits.detach().float().clone().requires_grad_(True)
    crit = tt.make_criterion(weights, 0.1, 'cpu')
    loss = crit(lg, target)
    assert bool(torch.isfinite(loss))
    loss.backward()
    assert lg.grad is not None and bool(torch.isfinite(lg.grad).all())
    assert float(lg.grad.abs().sum()) > 0.0
    ref = F.cross_entropy(lg, target, weight=weights, label_smoothing=0.1)
    torch.testing.assert_close(loss, ref, rtol=1e-6, atol=1e-7)
    for bad in (-0.01, 1.0, float('nan')):
        try:
            tt.make_criterion(None, bad, 'cpu')
        except ValueError:
            pass
        else:
            raise AssertionError(f'make_criterion accepted invalid label_smoothing={bad}')


def test_class_weighting_mild_balanced():
    labels = np.array([0] * 4 + [1] * 2 + [2] * 1 + [3] * 5 + [4] * 8 + [5] * 1 + [6] * 2 + [7] * 1,
                      dtype=np.int64)
    counts_expected = np.array([4, 2, 1, 5, 8, 1, 2, 1], dtype=np.int64)
    w, c = mt.mild_class_weights(labels)
    assert np.array_equal(c, counts_expected)
    assert w.shape == (8,) and w.dtype == np.float64
    raw = counts_expected.astype(np.float64) ** -0.5
    expected = raw / raw.mean()
    np.testing.assert_allclose(w, expected, rtol=1e-13, atol=1e-13)
    assert abs(float(w.mean()) - 1.0) < 1e-12
    np.testing.assert_allclose(w * np.sqrt(counts_expected),
                               np.full(8, w[0] * math.sqrt(float(counts_expected[0]))),
                               rtol=1e-12, atol=1e-12)
    # missing class gets weight 0 and the mean over present classes is still 1
    wm, cm = mt.class_weights_from_labels(labels[labels != 7], 'mild')
    assert cm[7] == 0 and wm[7] == 0.0
    present = cm > 0
    assert abs(float(wm[present].mean()) - 1.0) < 1e-12
    assert np.all(np.isfinite(wm))
    # none / balanced parity
    wn, cn = mt.class_weights_from_labels(labels, 'none')
    assert wn is None and np.array_equal(cn, counts_expected)
    wb, cb = mt.class_weights_from_labels(labels, 'balanced')
    old_wb, old_cb = te.class_weights_from_labels(labels)
    np.testing.assert_allclose(wb, old_wb, rtol=0.0, atol=0.0)
    assert np.array_equal(cb, old_cb.astype(np.int64))
    np.testing.assert_allclose(wb, np.where(counts_expected > 0, len(labels) / (8 * counts_expected), 0.0),
                               rtol=1e-13, atol=1e-13)
    # empty labels and single-class protection: finite, no NaN, absent->0
    we, ce = mt.class_weights_from_labels(np.array([], dtype=np.int64), 'mild')
    assert ce.tolist() == [0] * 8 and np.all(we == 0) and np.all(np.isfinite(we))
    ws, cs = mt.class_weights_from_labels(np.array([3, 3, 3]), 'mild')
    np.testing.assert_allclose(ws, [0, 0, 0, 1, 0, 0, 0, 0], rtol=0, atol=0)
    assert abs(float(ws[cs > 0].mean()) - 1.0) < 1e-12
    for bad in (-1, 8):
        try:
            mt.class_weights_from_labels(np.array([bad]), 'mild')
        except ValueError:
            pass
        else:
            raise AssertionError(f'out-of-range label {bad} accepted')


def test_hflip_mirror_contract():
    assert at.HFLIP_PERMUTATION == (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12, 13)
    stats = SYNTH_STATS
    x = _make_batch(8, seed=101)
    x_before = x.clone()
    out = at.mirror_x(x, stats)
    assert torch.equal(x, x_before), 'mirror_x must not mutate its input'
    perm = torch.tensor(at.HFLIP_PERMUTATION, dtype=torch.long)
    xp = x.index_select(3, perm)
    valid = xp[:, 3] > 0
    assert torch.equal(out[:, 3], xp[:, 3])
    assert torch.equal(out[:, 2], xp[:, 2])
    assert torch.equal(out[:, 1], xp[:, 1])
    xnorm_expected = -at.inverse_standardize_x(xp[:, 0], stats)
    xstd_expected = at.standardize_x(xnorm_expected, stats)
    expected_x = torch.where(valid, xstd_expected, torch.zeros_like(xstd_expected))
    torch.testing.assert_close(out[:, 0], expected_x, rtol=1e-6, atol=1e-6)
    # inverse-standardised x flips sign around 0 in bbox-normalised space
    xn_out = at.inverse_standardize_x(out[:, 0], stats)
    xn_perm = at.inverse_standardize_x(xp[:, 0], stats)
    torch.testing.assert_close(xn_out[valid], -xn_perm[valid], rtol=1e-5, atol=1e-6)
    out_valid = out[:, 3] > 0
    assert torch.count_nonzero(out.permute(0, 2, 3, 4, 1)[~out_valid]) == 0, 'invalid joint must be all-zero in 4 channels'
    for left, right in at.HFLIP_PAIRS:
        assert torch.equal(out[:, 3, :, left, :], x[:, 3, :, right, :])
        assert torch.equal(out[:, 3, :, right, :], x[:, 3, :, left, :])
    assert torch.equal(out[:, 3, :, 12, :], x[:, 3, :, 12, :])
    assert torch.equal(out[:, 3, :, 13, :], x[:, 3, :, 13, :])
    # explicit edge case: left point is valid, its right partner is invalid
    z = torch.zeros((1, 4, 1, 14, 1), dtype=torch.float32)
    z[0, 0, 0, 0, 0] = 0.3
    z[0, 1, 0, 0, 0] = 0.2
    z[0, 2, 0, 0, 0] = 0.8
    z[0, 3, 0, 0, 0] = 1.0
    zo = at.mirror_x(z, stats)
    assert torch.count_nonzero(zo[0, :, 0, 0, 0]) == 0, 'valid left point must become invalid from its invalid right partner'
    assert float(zo[0, 3, 0, 1, 0]) == 1.0
    assert abs(float(zo[0, 2, 0, 1, 0]) - 0.8) < 1e-7
    assert abs(float(zo[0, 1, 0, 1, 0]) - 0.2) < 1e-7
    exp_x = -0.3 - 2.0 * stats.mean_x / stats.std_x
    assert abs(float(zo[0, 0, 0, 1, 0]) - exp_x) < 1e-5
    # 4-D (N,4,T,V) convenience path must match the 5-D path
    torch.testing.assert_close(at.mirror_x(x[..., 0], stats), out[..., 0], rtol=0.0, atol=0.0)
    # hflip_batch p=0 / p=1 are exact; mixed p=.5 selects whole windows only
    assert torch.equal(at.hflip_batch(x, stats, p_mirror=0.0), x)
    assert torch.equal(at.hflip_batch(x, stats, p_mirror=1.0), out)
    mm = at.mirror_x(x, stats)
    mixed_seed = None
    for s in range(64):
        h = at.hflip_batch(x, stats, seed=s, p_mirror=0.5)
        flags = [not torch.equal(h[i], x[i]) for i in range(x.shape[0])]
        if any(flags) and not all(flags):
            mixed_seed = s
            assert torch.equal(h, at.hflip_batch(x, stats, seed=s, p_mirror=0.5))
            for i in range(x.shape[0]):
                same = torch.equal(h[i], x[i])
                flipped = torch.equal(h[i], mm[i])
                assert same != flipped, f'sample {i} is not exactly x or mirror_x'
            break
    assert mixed_seed is not None, 'p=.5 hflip never produced a mixed batch'


def test_augmentation_contract():
    stats = SYNTH_STATS
    x = _make_batch(8, seed=7)
    a = at.augment_batch(x, stats, seed=2024)
    b = at.augment_batch(x, stats, seed=2024)
    c = at.augment_batch(x, stats, seed=2025)
    assert torch.equal(a, b), 'same seed must give bit-identical augmented batches'
    assert not torch.equal(a, c), 'different seeds should give different augmentation'
    assert not torch.equal(a, x)
    assert bool(torch.isfinite(a).all())
    mask = a[:, 3] > 0
    assert int(mask.sum()) <= int((x[:, 3] > 0).sum())
    assert torch.count_nonzero(a.permute(0, 2, 3, 4, 1)[~mask]) == 0
    assert torch.equal(at.augment_batch(x[..., 0], stats, seed=2024), a[..., 0])
    ident = at.augment_batch(x, stats, seed=99, p_mirror=0.0, sigma=0.0, p_joint_zero=0.0)
    assert torch.equal(ident, x), 'all-off augmentation must be identity'

    # valid-point zeroing: dropped entries have all four channels exactly zero
    assert torch.equal(at.zero_valid_points(x, p_joint_zero=0.0, seed=1), x)
    assert torch.count_nonzero(at.zero_valid_points(x, p_joint_zero=1.0, seed=1)) == 0
    z = at.zero_valid_points(x, p_joint_zero=0.05, seed=42)
    valid = x[:, 3] > 0
    kept = z[:, 3] > 0
    assert bool(torch.all(kept <= valid))
    dropped = valid & ~kept
    assert int(dropped.sum()) > 0
    for ch in range(4):
        assert torch.equal(z[:, ch][kept], x[:, ch][kept]), f'kept entries changed in channel {ch}'
        assert torch.count_nonzero(z[:, ch][dropped]) == 0, f'dropped entries non-zero in channel {ch}'

    # jitter uses bbox-normalised x/y units: delta_std_units = sigma / std, delta_norm = sigma
    j = at.add_gaussian_jitter(x, stats, sigma=0.01, seed=33)
    assert torch.equal(j, at.add_gaussian_jitter(x, stats, sigma=0.01, seed=33))
    assert torch.equal(j[:, 2:], x[:, 2:]), 'confidence/mask must be unchanged by jitter'
    assert torch.count_nonzero(j.permute(0, 2, 3, 4, 1)[~valid]) == 0, 'invalid entries must stay all-zero after jitter'
    dx = (j[:, 0] - x[:, 0]) * stats.std_x
    dy = (j[:, 1] - x[:, 1]) * stats.std_y
    assert torch.count_nonzero(dx[~valid]) == 0 and torch.count_nonzero(dy[~valid]) == 0
    combo = torch.cat([dx[valid], dy[valid]])
    assert int(combo.numel()) > 200
    mean = float(combo.mean())
    std = float(combo.std())
    assert abs(mean) < 0.002, f'jitter mean {mean} too far from 0'
    assert 0.0075 < std < 0.0125, f'bbox-normalised jitter std {std} not ~0.01'
    raw_dx = (j[:, 0] - x[:, 0])[valid]
    assert abs(float(raw_dx.std()) - 0.01 / stats.std_x) < 0.004
    assert float(raw_dx.std()) > 0.01, 'jitter must be bbox scale, not standardised scale'


def test_reliability_normalized_values():
    eps = 1e-6
    torch.manual_seed(3)
    n, t, v = 3, 2, 3
    mask = (torch.rand(n, t, v) < 0.7).float()
    mask[:, 0, 0] = 1.0
    conf = torch.rand(n, t, v) * 0.8 + 0.2
    x = torch.zeros(n, 4, t, v, 1)
    x[:, 3] = mask.unsqueeze(-1)
    x[:, 2] = (mask * conf).unsqueeze(-1)
    out = mv.normalized_reliability_from_input(x, eps=eps)
    assert out.shape == (n, t, v)
    r = mask * conf
    mu = r.sum(dim=(1, 2), keepdim=True) / mask.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    q = torch.clamp(r / (mu + eps), 0.0, 2.5)
    exp = mask * (0.2 + 0.8 * q)
    torch.testing.assert_close(out, exp, rtol=1e-6, atol=1e-7)
    assert bool(torch.isfinite(out).all())
    assert float(out[mask > 0].min()) >= 0.2 - 1e-6
    assert float(out[mask > 0].max()) <= 2.2 + 1e-6
    assert torch.count_nonzero(out[mask == 0]) == 0
    assert not torch.allclose(mv.reliability_from_input(x), out)

    def _x(mask_, conf_):
        x_ = torch.zeros(mask_.shape[0], 4, mask_.shape[1], mask_.shape[2], 1)
        x_[:, 3] = mask_.unsqueeze(-1)
        x_[:, 2] = (mask_ * conf_).unsqueeze(-1)
        return x_

    # all-invalid window -> all zeros, no NaN
    mz = torch.zeros(2, 2, 3)
    cz = torch.full((2, 2, 3), 0.5)
    oz = mv.normalized_reliability_from_input(_x(mz, cz), eps=eps)
    assert bool(torch.isfinite(oz).all()) and torch.count_nonzero(oz) == 0
    # all confidence zero with valid mask -> finite floor 0.2*m
    m0 = torch.ones(2, 2, 3)
    c0 = torch.zeros(2, 2, 3)
    o0 = mv.normalized_reliability_from_input(_x(m0, c0), eps=eps)
    torch.testing.assert_close(o0, 0.2 * m0, rtol=0.0, atol=1e-7)
    assert bool(torch.isfinite(o0).all())
    # constant confidence -> q ~ 1 -> rtilde ~ 1
    mc = torch.ones(1, 1, 4)
    cc = torch.full((1, 1, 4), 0.37)
    oc = mv.normalized_reliability_from_input(_x(mc, cc), eps=eps)
    torch.testing.assert_close(oc, torch.ones_like(oc), rtol=0.0, atol=5e-6)
    # normalisation is per window: .2 and .8 constant-confidence windows both become ~1
    mw = torch.ones(2, 1, 3)
    cw = torch.stack([torch.full((1, 3), 0.2), torch.full((1, 3), 0.8)])
    ow = mv.normalized_reliability_from_input(_x(mw, cw), eps=eps)
    assert ow.shape == (2, 1, 3)
    torch.testing.assert_close(ow, torch.ones_like(ow), rtol=0.0, atol=5e-6)
    # clipping: ratio 1/.325 > 2.5 -> rtilde 2.2; low conf -> q=0.1/.325
    mcl = torch.ones(1, 1, 4)
    ccl = torch.tensor([1.0, 0.1, 0.1, 0.1]).view(1, 1, 4)
    ocl = mv.normalized_reliability_from_input(_x(mcl, ccl), eps=eps)
    mu_cl = 0.325
    qlo = 0.1 / (mu_cl + eps)
    exp_cl = torch.tensor([[[2.2, 0.2 + 0.8 * qlo, 0.2 + 0.8 * qlo, 0.2 + 0.8 * qlo]]], dtype=torch.float32)
    torch.testing.assert_close(ocl, exp_cl, rtol=1e-5, atol=1e-6)
    assert abs(float(ocl.max()) - 2.2) < 1e-5
    assert float(ocl.mean()) < 0.9  # clipped case does not have mean 1
    # no clipped ratio -> the mean over valid entries is exactly ~1
    mnc = torch.ones(1, 1, 3)
    cnc = torch.tensor([0.5, 0.75, 1.0]).view(1, 1, 3)
    onc = mv.normalized_reliability_from_input(_x(mnc, cnc), eps=eps)
    qnc = torch.clamp(cnc / (cnc.mean() + eps), 0.0, 2.5)
    exp_nc = 0.2 + 0.8 * qnc
    torch.testing.assert_close(onc, exp_nc, rtol=0.0, atol=5e-6)
    assert float(onc.min()) < 1.0 < float(onc.max())
    assert abs(float(onc.mean()) - 1.0) < 5e-6
    # folded M produces (N*M,T,V) and stays finite / valid
    xm = torch.zeros(2, 4, 2, 3, 2)
    xm[:, 3] = 1.0
    xm[:, 2] = 0.5
    om = mv.normalized_reliability_from_input(xm, eps=eps)
    assert om.shape == (4, 2, 3) and bool(torch.isfinite(om).all())
    torch.testing.assert_close(om, torch.ones_like(om), rtol=0.0, atol=5e-6)


def test_c1n_forward_backward_and_variants():
    assert mt.resolve_variant('C1') == ('C1', 'raw')
    assert mt.resolve_variant('C1N') == ('C1', 'normalized')
    assert mt.resolve_variant('C2N') == ('C2', 'normalized')
    assert mt.resolve_variant('C1', True) == ('C1', 'normalized')
    assert mt.resolve_variant('B0') == ('B0', 'raw')
    assert mt.variant_label('C1', 'normalized') == 'C1N'
    try:
        mt.resolve_variant('B0', True)
    except ValueError:
        pass
    else:
        raise AssertionError('B0 + normalized reliability must be rejected')
    cfg = mt.tuning_model_config('C1N', dropout=0.1)
    assert cfg['variant'] == 'C1' and cfg['reliability_mode'] == 'normalized' and cfg['dropout'] == 0.1
    # dropout must actually reach the shared st_gcn blocks
    b0d = mt.build_tuned_model('B0', dropout=0.25)
    ps = [mod.p for mod in b0d.modules() if isinstance(mod, torch.nn.Dropout)]
    # official Model drops dropout from the first st_gcn block via kwargs0; the remaining 9 blocks get p
    assert len(ps) == 10 and ps[0] == 0.0 and sum(abs(p - 0.25) < 1e-9 for p in ps) == 9
    b0 = mt.build_tuned_model('B0')
    ps0 = [mod.p for mod in b0.modules() if isinstance(mod, torch.nn.Dropout)]
    assert all(p == 0.0 for p in ps0)

    B = 2
    x = _make_batch(B, seed=303)
    torch.manual_seed(123)
    raw = mt.build_tuned_model('C1', reliability_mode='raw', dropout=0.0)
    norm = mt.build_tuned_model('C1', reliability_mode='normalized', dropout=0.0)
    assert mv.count_parameters(raw) == mv.count_parameters(norm)
    assert list(raw.state_dict()) == list(norm.state_dict()), 'normalized reliability must add no parameters'
    norm.load_state_dict(raw.state_dict(), strict=True)
    raw.eval()
    norm.eval()
    with torch.no_grad():
        o_raw = raw(x)
        o_norm = norm(x)
    assert o_raw.shape == (B, 8) and o_norm.shape == (B, 8)
    assert bool(torch.isfinite(o_raw).all()) and bool(torch.isfinite(o_norm).all())
    assert not torch.allclose(o_raw, o_norm, atol=1e-6), 'normalized reliability should change outputs on non-constant confidence'
    # constant r=1 (all valid and conf=1) -> rtilde ~ 1 -> raw/normalized outputs agree
    x_const = x.clone()
    x_const[:, 2] = 1.0
    x_const[:, 3] = 1.0
    with torch.no_grad():
        oc_raw = raw(x_const)
        oc_norm = norm(x_const)
    torch.testing.assert_close(oc_norm, oc_raw, rtol=1e-4, atol=1e-5)

    # backward for both raw C1 and normalized C1: finite, non-zero gradients
    y = torch.tensor([0, 5], dtype=torch.long)
    for label, model in (('C1 raw', raw), ('C1N', norm)):
        model.zero_grad(set_to_none=True)
        model.train()
        # Parameter gradients are the training contract. Input-space gradients are not used and can be
        # non-finite at invalid joints because d sqrt(r_v*r_w)/dr is singular when mask=0; inputs are fixed data.
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads, label
        assert all(bool(torch.isfinite(g).all()) for g in grads), label
        total = sum(float(g.abs().sum()) for g in grads)
        assert total > 0.0, label
    # C2N also builds, shares state_dict keys, and runs forward with finite output
    c2n = mt.build_tuned_model('C2', reliability_mode='normalized', dropout=0.0)
    assert list(c2n.state_dict()) == list(raw.state_dict())
    c2n.load_state_dict(raw.state_dict(), strict=True)
    c2n.eval()
    with torch.no_grad():
        o2 = c2n(x)
    assert o2.shape == (B, 8) and bool(torch.isfinite(o2).all())


def test_train_tune_end_to_end_augmented_c1n():
    with tempfile.TemporaryDirectory(prefix='stgcn_tune_e2e_') as tmp:
        root = Path(tmp)
        fold = _write_toy_fold(root / 'fold0')
        out1 = root / 'run1'
        out2 = root / 'run2'
        assert not (fold / 'test_data.npy').exists()
        argv = [
            '--fold-dir', str(fold), '--variant', 'C1N', '--seed', '17',
            '--epochs', '1', '--batch-size', '5', '--device', 'cpu',
            '--label-smoothing', '0.05', '--class-weighting', 'mild',
            '--augment', '--dropout', '0.1',
        ]
        calls = []
        orig_augment = at.augment_batch

        def counting_augment(x, stats, **kwargs):
            calls.append(int(x.shape[0]))
            return orig_augment(x, stats, **kwargs)

        at.augment_batch = counting_augment
        try:
            args1 = tt.build_parser().parse_args(argv + ['--out-dir', str(out1)])
            res1 = tt.run_train(args1)
            first_calls = list(calls)
            calls.clear()
            assert sum(first_calls) == 14, f'augmentation saw {sum(first_calls)} training rows, expected 14'
            assert len(first_calls) == 3 and max(first_calls) <= 5
            ev = te.evaluate_checkpoint(out1 / 'best_model.pth', data_dir=str(fold),
                                        split='val', device='cpu', batch_size=5)
            assert calls == [], 'evaluate_checkpoint must never augment validation batches'
            args2 = tt.build_parser().parse_args(argv + ['--out-dir', str(out2)])
            res2 = tt.run_train(args2)
            second_calls = list(calls)
            calls.clear()
            assert sum(second_calls) == 14 and len(second_calls) == 3
        finally:
            at.augment_batch = orig_augment

        assert ev['split'] == 'val' and ev['n_samples'] == 8
        for key in ('accuracy', 'macro_f1', 'loss'):
            assert math.isclose(ev[key], res1['best_val'][key], rel_tol=0.0, abs_tol=1e-12), key
        assert ev['epoch'] == 1

        required = {'history.csv', 'metrics.json', 'best_model.pth', 'last_model.pth', 'run_config.json'}
        for od in (out1, out2):
            assert required <= {p.name for p in od.iterdir()}
        m1 = json.loads((out1 / 'metrics.json').read_text(encoding='utf-8'))
        m2 = json.loads((out2 / 'metrics.json').read_text(encoding='utf-8'))
        rc = json.loads((out1 / 'run_config.json').read_text(encoding='utf-8'))
        assert m1['entrypoint'] == tt.ENTRYPOINT
        assert m1['variant'] == 'C1' and m1['variant_label'] == 'C1N' and m1['variant_requested'] == 'C1N'
        assert m1['reliability_mode'] == 'normalized'
        assert m1['label_smoothing'] == 0.05 and m1['dropout'] == 0.1
        assert m1['class_weighting'] == 'mild' and m1['augment'] is True
        assert m1['seed'] == 17 and m1['best_epoch'] == 1 and m1['last_epoch'] == 1
        assert m1['test_split_used_in_training_or_selection'] is False
        assert m1['reload_check']['metrics_match'] is True and m1['reload_check']['max_abs_diff'] <= 1e-6
        assert m1['augment_config']['enabled'] is True and m1['augment_config']['scope'] == 'train_batches_only'
        assert len(m1['history']) == 1
        assert res1['best_epoch'] == m1['best_epoch']

        assert rc['entrypoint'] == tt.ENTRYPOINT
        assert rc['variant'] == 'C1' and rc['variant_label'] == 'C1N' and rc['variant_requested'] == 'C1N'
        assert rc['reliability_mode'] == 'normalized' and rc['reliability_normalized'] is True
        assert rc['label_smoothing'] == 0.05 and rc['dropout'] == 0.1 and rc['augment'] is True
        assert rc['class_weighting'] == 'mild' and rc['seed'] == 17
        assert rc['args']['augment'] is True and rc['args']['variant'] == 'C1N'
        assert Path(rc['args']['fold_dir']).resolve() == fold.resolve()
        assert Path(rc['data']['data_dir']).resolve() == fold.resolve()
        assert rc['data']['train_windows'] == 14 and rc['data']['val_windows'] == 8
        assert rc['data']['test_split_read_by_training'] is False
        assert rc['reload_check_metrics_match'] is True and rc['best_epoch'] == 1
        assert rc['model_config']['variant'] == 'C1'
        assert rc['model_config']['reliability_mode'] == 'normalized'
        assert rc['model_config']['dropout'] == 0.1
        ac = rc['augment_config']
        assert ac['enabled'] is True and ac['scope'] == 'train_batches_only'
        assert ac['seed'] == 17 + tt.AUGMENT_SEED_OFFSET
        assert ac['p_mirror'] == 0.5 and ac['jitter_sigma_normalized'] == 0.01 and ac['p_joint_zero'] == 0.05
        assert ac['horizontal_flip_keypoint_pairs'] == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]
        assert ac['standardization'] == SYNTH_STATS.to_dict()
        assert ac['standardization_source'] == 'dataset_meta.json:coordinate_normalization.standardization_train_only'
        _, y_train, _ = te.load_split(fold, 'train')
        expected_w, _ = mt.class_weights_from_labels(y_train, 'mild')
        np.testing.assert_allclose(rc['class_weights'], expected_w, rtol=1e-13, atol=1e-13)
        assert len(rc['class_weights']) == 8 and abs(float(np.mean(rc['class_weights'])) - 1.0) < 1e-12

        with open(out1 / 'history.csv', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)
        assert fieldnames == list(te.HISTORY_COLUMNS)
        assert len(rows) == 1 and int(rows[0]['epoch']) == 1
        for k in ('train_loss', 'train_loss_unweighted', 'train_acc', 'train_macro_f1',
                  'val_loss', 'val_loss_unweighted', 'val_acc', 'val_macro_f1', 'lr'):
            assert math.isclose(float(rows[0][k]), float(m1['history'][0][k]), rel_tol=0.0, abs_tol=1e-12), k
        for k in ('train_time_s', 'val_time_s', 'epoch_time_s'):
            assert float(rows[0][k]) > 0.0, k

        ck1 = torch.load(out1 / 'best_model.pth', map_location='cpu', weights_only=False)
        ck_last = torch.load(out1 / 'last_model.pth', map_location='cpu', weights_only=False)
        assert ck1['format_version'] == 'stgcn-b0c1c2-ckpt-v1' and ck1['epoch'] == 1
        assert ck1['variant'] == 'C1' and ck1['variant_requested'] == 'C1N'
        assert ck1['reliability_mode'] == 'normalized' and ck1['label_smoothing'] == 0.05
        assert ck1['dropout'] == 0.1 and ck1['class_weighting'] == 'mild' and ck1['augment'] is True
        assert ck1['entrypoint'] == tt.ENTRYPOINT
        assert ck1['model_config'] == rc['model_config']
        assert ck1['augment_config'] == rc['augment_config']
        np.testing.assert_allclose(ck1['class_weights'], expected_w, rtol=1e-13, atol=1e-13)
        assert ck_last['epoch'] == 1 and ck_last['state_dict'].keys() == ck1['state_dict'].keys()
        for key in ck1['state_dict']:
            assert torch.equal(ck1['state_dict'][key], ck_last['state_dict'][key]), key

        # same seed twice -> identical metrics and weights (end-to-end determinism)
        for section in ('best_val', 'best_train', 'last_val'):
            _assert_nested_close(m1[section], m2[section], path=section)
        for k, v in m1['history'][0].items():
            if k.endswith('_time_s'):
                continue
            _assert_nested_close(v, m2['history'][0][k], path=f'history.{k}')
        ck2 = torch.load(out2 / 'best_model.pth', map_location='cpu', weights_only=False)
        assert list(ck1['state_dict']) == list(ck2['state_dict'])
        for key, t1 in ck1['state_dict'].items():
            assert torch.equal(t1, ck2['state_dict'][key]), f'non-deterministic weight: {key}'
        assert res2['best_epoch'] == 1


def test_baseline_matches_old_train_eval():
    with tempfile.TemporaryDirectory(prefix='stgcn_tune_baseline_') as tmp:
        root = Path(tmp)
        fold = _write_toy_fold(root / 'fold0')
        old_out = root / 'old'
        new_out = root / 'new'
        common = ['--data-dir', str(fold), '--variant', 'B0', '--seed', '23',
                  '--epochs', '1', '--batch-size', '5', '--device', 'cpu']
        old_args = te.build_parser().parse_args(['--mode', 'train'] + common + ['--out-dir', str(old_out)])
        old_res = te.run_train(old_args)
        new_args = tt.build_parser().parse_args(common + ['--out-dir', str(new_out)])
        new_res = tt.run_train(new_args)
        old_m = json.loads((old_out / 'metrics.json').read_text(encoding='utf-8'))
        new_m = json.loads((new_out / 'metrics.json').read_text(encoding='utf-8'))
        new_rc = json.loads((new_out / 'run_config.json').read_text(encoding='utf-8'))
        assert old_m['variant'] == new_m['variant'] == 'B0'
        assert old_m['best_epoch'] == new_m['best_epoch'] == 1
        for section in ('best_val', 'best_train', 'last_val'):
            _assert_nested_close(new_m[section], old_m[section], path=section, atol=1e-10)
        old_hist = old_m['history'][0]
        new_hist = new_m['history'][0]
        for k in ('epoch', 'train_loss', 'train_loss_unweighted', 'train_acc', 'train_macro_f1',
                  'val_loss', 'val_loss_unweighted', 'val_acc', 'val_macro_f1', 'lr'):
            _assert_nested_close(new_hist[k], old_hist[k], path=f'history.{k}', atol=1e-10)
        # defaults are explicitly recorded as the pre-tuning baseline
        assert new_m['reliability_mode'] == 'raw' and new_m['label_smoothing'] == 0.0
        assert new_m['dropout'] == 0.0 and new_m['class_weighting'] == 'none'
        assert new_m['class_weights'] is None and new_m['augment'] is False
        assert new_rc['augment_config']['enabled'] is False
        assert new_rc['augment_config']['standardization'] is None and new_rc['augment_config']['seed'] is None
        assert new_rc['reliability_mode'] == 'raw' and new_rc['class_weights'] is None
        # weights should be identical too (RNG order and training loop mirror the old entrypoint)
        old_ck = torch.load(old_out / 'best_model.pth', map_location='cpu', weights_only=False)
        new_ck = torch.load(new_out / 'best_model.pth', map_location='cpu', weights_only=False)
        assert list(old_ck['state_dict']) == list(new_ck['state_dict'])
        max_abs = 0.0
        for key, ot in old_ck['state_dict'].items():
            nt = new_ck['state_dict'][key]
            assert ot.shape == nt.shape
            max_abs = max(max_abs, float((ot.float() - nt.float()).abs().max()))
            assert torch.allclose(nt.float(), ot.float(), rtol=1e-6, atol=1e-7), key
        assert max_abs <= 1e-7, f'baseline weights differ from old train_eval by {max_abs}'
        assert old_res['best_epoch'] == new_res['best_epoch'] == 1


def main():
    tests = [
        test_cli_defaults_and_validation,
        test_label_smoothing_ce,
        test_class_weighting_mild_balanced,
        test_hflip_mirror_contract,
        test_augmentation_contract,
        test_reliability_normalized_values,
        test_c1n_forward_backward_and_variants,
        test_train_tune_end_to_end_augmented_c1n,
        test_baseline_matches_old_train_eval,
    ]
    started = time.perf_counter()
    for fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f'[PASS] {fn.__name__} ({time.perf_counter() - t0:.2f}s)', flush=True)
    print(f'[test_tuning] ALL {len(tests)} TESTS PASSED in {time.perf_counter() - started:.2f}s', flush=True)


if __name__ == '__main__':
    main()
