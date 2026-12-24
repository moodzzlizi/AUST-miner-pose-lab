"""CPU-only unit tests for the demo preprocessing/risk contract.

Run from D:/kuangshan/miner_system:
    D:/anaconda3.5/envs/stgcn/python.exe -m unittest discover -s miner_demo/tests -t . -v
"""
from __future__ import annotations

import unittest

import numpy as np

from miner_demo.config import load_config
from miner_demo.preprocess import (
    CLASS_NAMES,
    KEYPOINT_NAMES,
    NUM_KEYPOINTS,
    SKELETON_EDGES,
    make_instance,
    mlp_features,
    softmax,
    stgcn_window,
    valid_mask_for,
)
from miner_demo.risk import RiskEngine
from miner_demo.tracker import Observation, Tracker, iou_xyxy, match_assignments, pose_distance


def _points_and_scores():
    kp = np.stack((20.0 + 3.0 * np.arange(14), 30.0 + 2.0 * np.arange(14)), axis=1).astype(np.float32)
    scores = np.full(14, 0.5, dtype=np.float32)
    return kp, scores


def _obs(bbox=(10.0, 10.0, 110.0, 210.0)):
    return Observation(
        bbox=np.asarray(bbox, dtype=np.float32),
        xy_norm=np.zeros((14, 2), dtype=np.float32),
        confidence=np.full(14, 0.5, dtype=np.float32),
        valid_mask=np.ones(14, dtype=bool),
    )


class PreprocessTests(unittest.TestCase):
    def test_contract_constants(self):
        self.assertEqual(NUM_KEYPOINTS, 14)
        self.assertEqual(len(KEYPOINT_NAMES), 14)
        self.assertEqual(len(SKELETON_EDGES), 14)
        self.assertEqual(CLASS_NAMES[6], "tumble")
        cfg = load_config()
        self.assertEqual(cfg["classification"]["window_T"], 8)
        self.assertEqual(cfg["classification"]["window_stride"], 1)
        self.assertEqual(len(cfg["risk"]["weights"]), 8)

    def test_valid_mask_checks_bounds_and_finite_confidence(self):
        kp, scores = _points_and_scores()
        mask = valid_mask_for(kp, scores, 100, 100)
        self.assertEqual(mask.dtype, np.bool_)
        self.assertTrue(mask.all())

        kp_low = kp.copy(); kp_low[0, 0] = -0.01
        self.assertFalse(valid_mask_for(kp_low, scores, 100, 100)[0])
        kp_wide = kp.copy(); kp_wide[1, 0] = 100.0
        self.assertFalse(valid_mask_for(kp_wide, scores, 100, 100)[1])
        kp_high = kp.copy(); kp_high[2, 1] = 100.0
        self.assertFalse(valid_mask_for(kp_high, scores, 100, 100)[2])

        bad_conf = scores.copy(); bad_conf[3] = 1.2
        self.assertFalse(valid_mask_for(kp, bad_conf, 100, 100)[3])
        nan_conf = scores.copy(); nan_conf[4] = np.nan
        self.assertFalse(valid_mask_for(kp, nan_conf, 100, 100)[4])
        nan_kp = kp.copy(); nan_kp[5, 0] = np.inf
        self.assertFalse(valid_mask_for(nan_kp, scores, 100, 100)[5])
        # confidence just above 1 is invalid, not silently clipped.
        self.assertTrue(valid_mask_for(kp, scores, 100, 100).all())

    def test_make_instance_normalizes_by_bbox_center_and_sqrt_area(self):
        kp, scores = _points_and_scores()
        inst = make_instance(np.array([10.0, 20.0, 110.0, 220.0]), kp, scores, 100, 100)
        scale = float(np.sqrt(100.0 * 200.0))
        expected = (kp[0] - np.array([60.0, 120.0], dtype=np.float32)) / scale
        np.testing.assert_allclose(inst.xy_norm[0], expected, atol=1e-6)
        self.assertTrue(inst.valid_mask.all())
        self.assertAlmostEqual(inst.mean_keypoint_conf, 0.5, places=6)

        bad = kp.copy(); bad[0, 0] = -5.0
        inst_bad = make_instance(np.array([10.0, 20.0, 110.0, 220.0]), bad, scores, 100, 100)
        self.assertFalse(inst_bad.valid_mask[0])
        self.assertEqual(float(inst_bad.confidence[0]), 0.0)
        self.assertEqual(float(inst_bad.pixel_confidence[0]), 0.5)

    def test_features_and_window_zero_out_invalid_positions(self):
        kp, scores = _points_and_scores()
        kp[0, 0] = -3.0
        inst = make_instance(np.array([10.0, 20.0, 110.0, 220.0]), kp, scores, 100, 100)
        mean_x, mean_y, std_x, std_y = 0.1, -0.2, 0.5, 0.8
        flat = mlp_features(inst, mean_x, mean_y, std_x, std_y)
        self.assertEqual(flat.shape, (56,))
        self.assertTrue(np.isfinite(flat).all())
        self.assertEqual(float(np.abs(flat[:4]).max()), 0.0)
        f = flat.reshape(14, 4)
        np.testing.assert_allclose(f[1, :2], (inst.xy_norm[1] - np.array([mean_x, mean_y])) / np.array([std_x, std_y]), atol=1e-5)
        self.assertAlmostEqual(float(f[1, 2]), 0.5, places=6)
        self.assertEqual(float(f[1, 3]), 1.0)

        window = stgcn_window([inst] * 8, mean_x, mean_y, std_x, std_y)
        self.assertEqual(window.shape, (1, 4, 8, 14, 1))
        self.assertEqual(window.dtype, np.float32)
        self.assertTrue(np.isfinite(window).all())
        self.assertEqual(float(np.abs(window[0, :, :, 0, 0]).max()), 0.0)
        self.assertEqual(float(window[0, 3, 0, 1, 0]), 1.0)
        np.testing.assert_allclose(window[0, 0, 0, 1, 0], (inst.xy_norm[1, 0] - mean_x) / std_x, atol=1e-5)

    def test_softmax_is_stable_and_sums_to_one(self):
        out = softmax(np.array([[1000.0, 1000.0, 1000.0], [0.0, 0.0, 0.0]], dtype=np.float32))
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out.sum(axis=1), np.ones(2), atol=1e-6)
        np.testing.assert_allclose(out[0], [1.0 / 3.0] * 3, atol=1e-6)


class TrackerTests(unittest.TestCase):
    def test_iou_and_pose_distance_basic(self):
        a = _obs()
        b = _obs()
        self.assertAlmostEqual(iou_xyxy(a.bbox, b.bbox), 1.0, places=5)
        self.assertAlmostEqual(pose_distance(a, b), 0.0, places=6)
        c = _obs((400.0, 400.0, 500.0, 600.0))
        self.assertEqual(iou_xyxy(a.bbox, c.bbox), 0.0)
        self.assertEqual(match_assignments([a], [c]), {})

    def test_same_track_due_at_8_and_12_only(self):
        tracker = Tracker()
        ob = _obs()
        ids = []
        due = []
        for frame in range(12):
            tracks = tracker.update(frame, [ob])
            self.assertEqual(len(tracks), 1)
            ids.append(tracks[0].id)
            due.append(tracker.window_due(tracks[0], T=8, stride=4))
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(due, [False] * 7 + [True] + [False, False, False] + [True])
        self.assertGreaterEqual(iou_xyxy(ob.bbox, ob.bbox), 0.99)

    def test_missed_frame_ends_track(self):
        tracker = Tracker()
        first = tracker.update(0, [_obs()])[0]
        self.assertEqual(tracker.update(1, []), [])
        second = tracker.update(2, [_obs()])[0]
        self.assertNotEqual(first.id, second.id)


class RiskTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.engine = RiskEngine(cfg["risk"], list(CLASS_NAMES))

    def _score_for(self, cls, value=1.0):
        probs = np.zeros(8, dtype=np.float64)
        probs[CLASS_NAMES.index(cls)] = value
        return self.engine.score_probabilities(probs)

    def test_pure_class_probabilities_map_to_weight_x_100(self):
        weights = load_config()["risk"]["weights"]
        for i, name in enumerate(CLASS_NAMES):
            probs = np.zeros(8, dtype=np.float64); probs[i] = 1.0
            item = self.engine.score_probabilities(probs)
            self.assertAlmostEqual(item["score"], round(100.0 * weights[name], 3), places=4)
            self.assertTrue(item["computed"])
            self.assertFalse(item["validated"])
        self.assertEqual(self._score_for("tumble")["level"], "critical")
        self.assertEqual(self._score_for("walking")["level"], "low")

    def test_probability_normalization_and_level_boundaries(self):
        a = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        b = a * 7.0
        self.assertAlmostEqual(self.engine.score_probabilities(a)["score"], self.engine.score_probabilities(b)["score"], places=6)
        mixed = np.zeros(8); mixed[2] = 0.5; mixed[6] = 0.5
        self.assertEqual(self.engine.score_probabilities(mixed)["level"], "high")
        self.assertEqual(self._score_for("operation")["level"], "medium")
        self.assertTrue(np.isfinite(self.engine.score_probabilities(np.ones(8))["score"]))

    def test_invalid_probability_raises(self):
        with self.assertRaises((ValueError, AssertionError)):
            self.engine.score_probabilities(np.full(8, np.nan))
        with self.assertRaises((ValueError, AssertionError)):
            self.engine.score_probabilities(np.full(8, -1.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
