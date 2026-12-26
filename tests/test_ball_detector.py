"""Tests for variable-count, visible-only sphere proposals."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from app.detection.ball_detector import detect_sphere_candidates


def synthetic_frame(centers: list[tuple[int, int]]) -> np.ndarray:
    frame = np.zeros((1280, 588, 3), dtype=np.uint8)
    frame[:] = (70, 42, 24)
    for center in centers:
        cv2.circle(frame, center, 18, (180, 180, 180), -1, cv2.LINE_AA)
        cv2.circle(frame, center, 12, (220, 220, 220), -1, cv2.LINE_AA)
        cv2.circle(frame, (center[0] - 5, center[1] - 5), 4, (245, 245, 245), -1, cv2.LINE_AA)
    return frame


class BallDetectorTests(unittest.TestCase):
    def test_zero_one_and_two_candidates_are_counted_without_expected_count(self) -> None:
        empty = synthetic_frame([])
        one = synthetic_frame([(180, 625)])
        two = synthetic_frame([(156, 625), (431, 625)])
        self.assertEqual(len(detect_sphere_candidates(empty)), 0)
        self.assertEqual(len(detect_sphere_candidates(one)), 1)
        self.assertEqual(len(detect_sphere_candidates(two)), 2)

    def test_orange_ui_control_outside_game_roi_is_rejected(self) -> None:
        frame = synthetic_frame([])
        cv2.circle(frame, (578, 512), 23, (0, 140, 255), -1, cv2.LINE_AA)
        self.assertEqual(detect_sphere_candidates(frame), [])

    def test_temporal_evidence_is_reported_and_required_for_visible_state(self) -> None:
        frame = synthetic_frame([(156, 625)])
        candidate = detect_sphere_candidates(frame)[0]
        self.assertEqual(candidate["state"], "UNCERTAIN")
        matched = detect_sphere_candidates(frame, [(156.0, 625.0, 18.0)])[0]
        self.assertEqual(matched["state"], "VISIBLE")
        self.assertTrue(matched["evidence"]["previous_frame_consistency"])
        self.assertLessEqual(matched["evidence"]["previous_frame_match_distance_px"], 8.0)

    def test_cup_top_reflection_shape_is_not_a_sphere_proposal(self) -> None:
        frame = synthetic_frame([])
        # Bright elliptical rim and radial highlights sit well above the sphere band.
        cv2.ellipse(frame, (156, 520), (48, 15), 0, 0, 360, (205, 205, 205), -1, cv2.LINE_AA)
        cv2.line(frame, (156, 505), (156, 535), (245, 245, 245), 2, cv2.LINE_AA)
        cv2.line(frame, (108, 520), (204, 520), (245, 245, 245), 2, cv2.LINE_AA)
        self.assertEqual(detect_sphere_candidates(frame), [])


if __name__ == "__main__":
    unittest.main()
