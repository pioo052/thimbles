"""OpenCV-only tests for the initial cup proposal stage."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.detection.cup_detector import _consensus_boxes, _is_stable_window, _read_corrections, detect_frame_candidates
from app.detection.cup_detector import FrameCandidates


def synthetic_game_frame(offset_y: int = 0) -> np.ndarray:
    frame = np.full((480, 320, 3), (70, 42, 18), dtype=np.uint8)
    for cx in (75, 160, 245):
        polygon = np.array([[cx - 22, 190 + offset_y], [cx + 22, 190 + offset_y],
                            [cx + 31, 270 + offset_y], [cx - 31, 270 + offset_y]], dtype=np.int32)
        cv2.fillConvexPoly(frame, polygon, (205, 205, 205))
    return frame


class CupDetectionTests(unittest.TestCase):
    def test_detects_three_silver_regions_in_playfield(self) -> None:
        candidates = detect_frame_candidates(synthetic_game_frame())
        self.assertEqual(len(candidates), 3)
        self.assertEqual([candidate.bbox[0] + candidate.bbox[2] // 2 for candidate in candidates], [75, 160, 245])

    def test_consensus_requires_multiple_stable_frames(self) -> None:
        frames = tuple(FrameCandidates(index, index / 10, tuple(detect_frame_candidates(synthetic_game_frame())))
                       for index in range(5))
        self.assertTrue(_is_stable_window(frames))
        proposals = _consensus_boxes(frames)
        self.assertEqual(len(proposals), 3)
        self.assertEqual([item["evidence"]["supported_samples"] for item in proposals], [5, 5, 5])
        self.assertEqual([item["detection_confidence"] for item in proposals], [1.0, 1.0, 1.0])

    def test_rejects_motion_during_initialization_window(self) -> None:
        frames = tuple(FrameCandidates(index, index / 10,
                                       tuple(detect_frame_candidates(synthetic_game_frame(index * 8))))
                       for index in range(5))
        self.assertFalse(_is_stable_window(frames))

    def test_manual_corrections_are_validated_and_kept_separate(self) -> None:
        proposals = [
            {"candidate_id": "CANDIDATE_1", "bbox": [10, 20, 30, 40]},
            {"candidate_id": "CANDIDATE_2", "bbox": [50, 20, 30, 40]},
            {"candidate_id": "CANDIDATE_3", "bbox": [90, 20, 30, 40]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            path.write_text(json.dumps({"corrections": {
                "CANDIDATE_1": {"bbox": [11, 21, 30, 40]},
                "CANDIDATE_2": {"bbox": [50, 20, 30, 40]},
                "CANDIDATE_3": {"bbox": [90, 20, 30, 40]},
            }}), encoding="utf-8")
            corrected = _read_corrections(path, proposals, 320, 480)
        self.assertEqual(corrected[0]["bbox"], [11, 21, 30, 40])
        self.assertEqual(corrected[0]["source"], "manual_correction")
        self.assertEqual(proposals[0]["bbox"], [10, 20, 30, 40])


if __name__ == "__main__":
    unittest.main()
