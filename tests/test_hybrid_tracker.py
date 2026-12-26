"""Unit checks for optical-flow evidence and tracker identity output shape."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from app.tracking.hybrid_tracker import _flow, _flow_continuity_supported


class HybridTrackerTests(unittest.TestCase):
    def test_forward_backward_flow_measures_synthetic_translation(self) -> None:
        previous = np.zeros((120, 160), dtype=np.uint8)
        for x, y in ((25, 25), (45, 35), (75, 28), (100, 70), (130, 45), (62, 88)):
            cv2.rectangle(previous, (x, y), (x + 8, y + 8), 220, -1)
        transform = np.float32([[1, 0, 3], [0, 1, 2]])
        current = cv2.warpAffine(previous, transform, (160, 120))
        points = np.float32([[[29, 29]], [[49, 39]], [[79, 32]], [[104, 74]], [[134, 49]], [[66, 92]]])
        evidence = _flow(previous, current, points)
        self.assertTrue(evidence["available"])
        self.assertAlmostEqual(evidence["dx"], 3.0, delta=0.5)
        self.assertAlmostEqual(evidence["dy"], 2.0, delta=0.5)
        self.assertGreater(evidence["consistency"], 0.4)

    def test_missing_points_return_finite_unavailable_evidence(self) -> None:
        frame = np.zeros((32, 32), dtype=np.uint8)
        evidence = _flow(frame, frame, None)
        self.assertFalse(evidence["available"])
        self.assertEqual(evidence["consistency"], 0.0)
        self.assertIsNone(evidence["median_fb_error"])

    def test_flow_continuity_requires_strong_motion_consistent_nonoverlap(self) -> None:
        evidence = {"available": True, "consistency": 0.8, "valid_points": 20}
        self.assertTrue(_flow_continuity_supported(evidence, 0.1, 0.0))
        self.assertFalse(_flow_continuity_supported(evidence, 0.1, 0.08))
        self.assertFalse(_flow_continuity_supported(evidence, 0.5, 0.0))
        self.assertFalse(_flow_continuity_supported({**evidence, "valid_points": 4}, 0.1, 0.0))


if __name__ == "__main__":
    unittest.main()
