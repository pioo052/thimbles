"""Tests for visible identity and uncertainty overlay behavior."""

from __future__ import annotations

from collections import deque
import unittest

import numpy as np

from app.tracking.identity_registry import CUP_COLORS
from app.visualization.annotation import annotate_tracking_frame


def record(cup_id: str, status: str, box: list[int]) -> dict:
    x, y, width, height = box
    return {
        "cup_id": cup_id,
        "bbox_xywh": box,
        "center_xy": [x + width // 2, y + height // 2],
        "uncertainty_status": status,
        "visibility_state": "visible" if status == "confirmed" else "uncertain",
        "identity_confidence": 0.8 if status == "confirmed" else None,
    }


class VideoAnnotationTests(unittest.TestCase):
    def test_confirmed_ids_use_fixed_colors_and_uncertain_ids_are_hidden(self) -> None:
        # Keep boxes below the header and uncertainty banner so these pixel
        # assertions sample the actual box edges rather than UI overlays.
        frame = np.zeros((180, 180, 3), dtype=np.uint8)
        records = [
            record("CUP_A", "confirmed", [10, 100, 25, 30]),
            record("CUP_B", "UNCERTAIN", [70, 100, 25, 30]),
            record("CUP_C", "confirmed", [130, 100, 25, 30]),
        ]
        trails = {cup_id: deque(maxlen=48) for cup_id in ("CUP_A", "CUP_B", "CUP_C")}
        annotated, audit = annotate_tracking_frame(frame, 5, 0.25, records, trails)
        self.assertEqual(audit["confirmed_ids"], ["CUP_A", "CUP_C"])
        self.assertEqual(audit["uncertain_box_count"], 1)
        self.assertTrue(audit["has_uncertainty"])
        self.assertEqual(tuple(annotated[130, 20]), CUP_COLORS["CUP_A"]["bgr"])
        self.assertEqual(tuple(annotated[130, 140]), CUP_COLORS["CUP_C"]["bgr"])
        self.assertEqual(tuple(annotated[130, 80]), (255, 0, 255))
        self.assertEqual(len(trails["CUP_B"]), 0)

    def test_uncertain_records_break_the_colored_trajectory(self) -> None:
        frame = np.zeros((100, 180, 3), dtype=np.uint8)
        trails = {cup_id: deque(maxlen=48) for cup_id in ("CUP_A", "CUP_B", "CUP_C")}
        annotate_tracking_frame(frame, 1, 0.05,
                                [record("CUP_A", "confirmed", [10, 10, 20, 20]),
                                 record("CUP_B", "confirmed", [60, 10, 20, 20]),
                                 record("CUP_C", "confirmed", [110, 10, 20, 20])], trails)
        annotate_tracking_frame(frame, 2, 0.10,
                                [record("CUP_A", "UNCERTAIN", [12, 10, 20, 20]),
                                 record("CUP_B", "confirmed", [62, 10, 20, 20]),
                                 record("CUP_C", "confirmed", [112, 10, 20, 20])], trails)
        self.assertEqual(len(trails["CUP_A"]), 0)
        self.assertEqual(len(trails["CUP_B"]), 2)
        self.assertEqual(len(trails["CUP_C"]), 2)


if __name__ == "__main__":
    unittest.main()
