"""Synthetic tracking edge cases and algorithm integration tests."""

import json
import unittest
from dataclasses import asdict

import numpy as np

from drivesense.tracking import (
    ASSOCIATION_FEATURE_NAMES,
    AdaptiveTracker,
    AppearanceMemory,
    Detection,
    MotionState,
    Track,
    TrackerConfig,
    assign,
    pairwise_iou,
)


def detection(x=0, confidence=.95, class_id=0, embedding=None):
    return Detection((x, 0, x + 40, 40), confidence, class_id, embedding)


class GeometryTests(unittest.TestCase):
    def test_iou_and_thresholded_assignment(self):
        np.testing.assert_allclose(pairwise_iou([[0, 0, 2, 2]], [[1, 1, 3, 3]]), [[1 / 7]])
        self.assertEqual(pairwise_iou([], [[0, 0, 1, 1]]).shape, (0, 1))
        self.assertEqual(assign(np.empty((2, 0)), .5), [])
        self.assertEqual(assign([[.2, .1], [.3, np.nan], [.9, .8]], .35), [(0, 1), (1, 0)])
        self.assertEqual(assign([[.35]], .35), [(0, 0)])

    def test_invalid_coordinates_and_embeddings(self):
        for box in ((0, 0, 0, 1), (0, 0, 2, np.nan), (0, 0, 2, np.inf)):
            with self.subTest(box=box), self.assertRaises(ValueError):
                Detection(box, .8, 0)
        with self.assertRaises(ValueError):
            detection(embedding=[0, 0])
        self.assertEqual(detection(embedding=[3, 4]).embedding.dtype, np.float32)
        self.assertFalse(detection(embedding=[3, 4]).embedding.flags.writeable)

    def test_motion_uncertainty_grows_without_updates(self):
        state = MotionState(detection().bbox)
        before = state.uncertainty
        state.translate(60, -5)
        state.predict(.4)
        self.assertGreater(state.uncertainty, before)
        self.assertEqual(state.bbox, (60, -5, 100, 35))
        self.assertEqual(state.distance(state.bbox), 0)
        state.update(state.bbox)
        self.assertLess(state.uncertainty, .11)


class MemoryTests(unittest.TestCase):
    def test_quality_and_duplicate_protection(self):
        memory = AppearanceMemory(capacity=2, half_life=4.0)
        self.assertFalse(memory.admit([1, 0, 0], .1, 0))
        self.assertTrue(memory.admit([1, 0, 0], .95, 0))
        self.assertFalse(memory.admit([1, .01, 0], .60, .1))
        self.assertTrue(memory.admit([0, 1, 0], .85, 1))
        self.assertFalse(memory.admit([0, 0, 1], .55, 1.1))
        self.assertTrue(memory.admit([0, 0, 1], .99, 2))
        self.assertEqual(len(memory.items), 2)

    def test_latest_ema_fifo_quality_and_retrieval(self):
        expected_counts = {"latest": 1, "ema": 1, "fifo": 2, "quality": 2, "diversity": 2}
        for mode, count in expected_counts.items():
            with self.subTest(mode=mode):
                memory = AppearanceMemory(policy=mode, capacity=2, half_life=2, update_interval=.20)
                self.assertTrue(memory.admit([1, 0], 1, 0))
                self.assertFalse(memory.admit([0, 1], .8, .1))
                self.assertTrue(memory.admit([0, 1], .8, 1))
                self.assertEqual(len(memory.items), count)
                recent = memory.compare([0, 1], 1)
                decayed = memory.compare([0, 1], 3)
                self.assertGreater(recent.reliability, decayed.reliability)
                if mode in ("fifo", "quality", "diversity"):
                    older = memory.compare([1, 0], 1)
                    self.assertAlmostEqual(older.similarity, 1)
                    self.assertEqual(older.source, "historical")


class TrackerTests(unittest.TestCase):
    def test_random_retry_preserves_draw_and_fractional_budget(self):
        tracker = AdaptiveTracker(TrackerConfig(scheduler="random_rate", random_crop_rate=.5))
        objects = [detection(50 * i) for i in range(9)]
        calls = []

        def encode(frame, boxes):
            calls.append(boxes.copy())
            if len(calls) == 1:
                raise RuntimeError("encoder unavailable")
            return np.ones((len(boxes), 4), dtype=np.float32)

        frame = np.zeros((60, 480, 3), dtype=np.uint8)
        with self.assertRaises(RuntimeError):
            tracker.update(objects, 0, frame, encode)
        tracker.update(objects, 0, frame, encode)
        np.testing.assert_array_equal(calls[0], calls[1])
        self.assertEqual(tracker._random_rate_acc[0], .5)

    def test_recovery_threshold_ablation(self):
        # One missed frame, then IoU 26/54. Keep the published default unchanged.
        for mode, threshold, expected in (("iou", .55, 1), ("heuristic", .55, 2),
                                          ("heuristic", .45, 1), ("heuristic", .35, 1)):
            with self.subTest(mode=mode, threshold=threshold):
                tracker = AdaptiveTracker(TrackerConfig(association=mode, recovery_iou=threshold))
                tracker.update([detection()], 0)
                tracker.update([], .2)
                result = tracker.update([detection(14)], .4)
                self.assertEqual(result[0].track_id, expected)

    def test_multiple_classes_weak_detections_empty_reset(self):
        tracker = AdaptiveTracker()
        self.assertEqual(tracker.update([], 0), [])
        initial = tracker.update([detection(class_id=0), detection(class_id=1)], .2)
        self.assertEqual([track.track_id for track in initial], [1, 2])
        self.assertTrue(all(isinstance(track, Track) for track in initial))
        second = tracker.update([detection(class_id=1, confidence=.25), detection(110, confidence=.15)], .4)
        self.assertEqual([track.track_id for track in second], [2])
        self.assertEqual(tracker.last_assignments, {2: 0})
        self.assertIn("class_mismatch", [candidate.reason for candidate in tracker.last_candidates])
        self.assertEqual(tracker.update([], .6), [])
        self.assertEqual(tracker.update([detection(class_id=0)], 2.5)[0].track_id, 3)
        tracker.reset()
        self.assertEqual(tracker.update([detection()], 0)[0].track_id, 1)

    def test_camera_motion_and_confirmed_tracks(self):
        tracker = AdaptiveTracker(TrackerConfig(confirm_hits=2))
        self.assertEqual(tracker.update([detection()], 0), [])
        state = tracker.update([detection(140)], .2, camera_shift=(140, 0))
        self.assertEqual([track.track_id for track in state], [1])
        self.assertEqual(state[0].history, ((0, (0, 0, 40, 40)), (.2, (140, 0, 180, 40))))
        self.assertEqual(state[0].bbox, (140, 0, 180, 40))
        with self.assertRaises(ValueError):
            tracker.update([], .1)

    def test_occlusion_recovery_requires_evidence_for_weak_geometry(self):
        first = detection(embedding=[1, 0])
        resumed = detection(18, embedding=[1, 0])
        tracker = AdaptiveTracker()
        tracker.update([first], 0)
        tracker.update([], .2)
        self.assertEqual(tracker.update([resumed], .6)[0].track_id, 1)
        self.assertEqual(tracker.last_debug[0]["recovery"], "appearance_and_motion")
        json.dumps(tracker.last_debug, allow_nan=False)

        unknown = AdaptiveTracker()
        unknown.update([first], 0)
        unknown.update([], .2)
        self.assertEqual(unknown.update([detection(18)], .6)[0].track_id, 2)
        self.assertEqual(unknown.last_candidates[0].reason, "insufficient_recovery_evidence")

    def test_feature_reuse_refresh_and_budget(self):
        tracker = AdaptiveTracker(TrackerConfig(scheduler="budget", max_features=2, feature_batch_size=1))
        frame = np.full((60, 150, 3), 128, dtype=np.uint8)
        calls = []

        def encoder(source, boxes):
            self.assertIs(source, frame)
            self.assertEqual(boxes.dtype, np.float32)
            calls.append(len(boxes))
            return np.ones((len(boxes), 4), dtype=np.float32)

        objects = [detection(0), detection(50), detection(100)]
        tracker.update(objects, 0, frame, encoder)
        self.assertEqual(calls, [1, 1])
        self.assertEqual(tracker.last_feature_plan.requested, (0, 1))
        tracker.update(objects, .2, frame, encoder, feature_budget=0)
        self.assertEqual(tracker.last_feature_plan.requested, ())
        self.assertEqual(tracker.metrics.cache_hits, 2)
        self.assertEqual(tracker.metrics.cache_misses, 4)
        self.assertAlmostEqual(tracker.metrics.cache_hit_rate, 1 / 3)
        tracker.update(objects, 1.2, frame, encoder)
        self.assertEqual(len(calls), 4)
        self.assertEqual(tracker.metrics.features_extracted, 4)
        self.assertEqual(tracker.metrics.average_batch_size, 1)
        self.assertEqual(asdict(tracker.metrics)["frames"], 3)
        tracker.reset()
        self.assertEqual(tracker.metrics.cache_hits, 0)

    def test_learned_feature_contract_and_fallback(self):
        recorded = []

        def scorer(values):
            self.assertEqual(values.dtype, np.float32)
            self.assertEqual(values.shape[1], len(ASSOCIATION_FEATURE_NAMES))
            self.assertTrue(np.all((values >= 0) & (values <= 1)))
            recorded.extend(values)
            return np.full(len(values), .95)

        config = TrackerConfig(association="learned")
        tracker = AdaptiveTracker(config, scorer)
        tracker.update([detection(embedding=[1, 0])], 0)
        tracker.update([detection(2, embedding=[1, 0])], .2)
        self.assertEqual(len(recorded), 1)
        record = tracker.last_candidates[0]
        self.assertEqual(record.matcher, "learned")
        self.assertEqual(record.track_id, 1)
        self.assertEqual(record.detection_index, 0)
        self.assertEqual(record.features[-1], 1)
        self.assertAlmostEqual(record.cost, .05, places=5)

        with self.assertRaisesRegex(ValueError, "learned association scorer"):
            AdaptiveTracker(config)
        fallback = AdaptiveTracker(config, allow_heuristic_fallback=True)
        fallback.update([detection()], 0)
        fallback.update([detection()], .2)
        self.assertEqual(fallback.last_candidates[0].matcher, "heuristic")

    def test_failed_inference_can_retry_same_frame_with_camera_shift(self):
        tracker = AdaptiveTracker(TrackerConfig(scheduler="full"))
        tracker.update([detection(embedding=[0, 1])], 0)
        frame = np.full((55, 140, 3), 128, dtype=np.uint8)
        with self.assertRaises(ValueError):
            tracker.update([detection(80)], .2, frame, lambda frame, boxes: np.ones((1, 3)), camera_shift=(80, 0))
        self.assertEqual(tracker.last_assignments, {1: 0})
        retried = tracker.update(
            [detection(80)], .2, frame, lambda frame, boxes: np.ones((1, 2)), camera_shift=(80, 0),
        )
        self.assertEqual(retried[0].track_id, 1)
        self.assertEqual(retried[0].bbox, (80, 0, 120, 40))
        self.assertEqual(tracker.metrics.frames, 2)

    def test_encoder_invalidation_retains_id_and_accepts_new_dimension(self):
        tracker = AdaptiveTracker()
        tracker.update([detection(embedding=[1, 0])], 0)
        tracker.invalidate_appearance()
        tracks = tracker.update([detection(embedding=[0, 1, 0])], .2)
        self.assertEqual(tracks[0].track_id, 1)
        self.assertIsNone(tracker.last_candidates[0].appearance_source)
        tracker.update([detection(embedding=[0, 1, 0])], .4)
        self.assertEqual(tracker.last_candidates[0].appearance_source, "latest")

    def test_learned_model_runs_without_recording_debug_candidates(self):
        config = TrackerConfig(association="learned", record_candidates=False)
        tracker = AdaptiveTracker(config, scorer=lambda values: np.full(len(values), .95))
        tracker.update([detection()], 0)
        self.assertEqual(tracker.update([detection()], .2)[0].track_id, 1)
        self.assertEqual(tracker.last_debug, [])
        self.assertEqual(tracker.last_candidates, [])

    def test_runs_deterministically_for_equal_costs(self):
        def run():
            tracker = AdaptiveTracker()
            tracker.update([detection(0), detection(2)], 0)
            tracker.update([detection(1), detection(1)], .2)
            return tracker.last_assignments, tracker.last_debug

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
