"""Tests for scoring against a separate manual tracking review file."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.tracking.evaluation import box_iou, evaluate_manual_review


class TrackingEvaluationTests(unittest.TestCase):
    def test_iou_for_identical_and_disjoint_boxes(self) -> None:
        self.assertEqual(box_iou([1, 2, 10, 10], [1, 2, 10, 10]), 1.0)
        self.assertEqual(box_iou([0, 0, 10, 10], [20, 20, 10, 10]), 0.0)

    def test_evaluator_keeps_unresolved_references_out_of_accuracy_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records.jsonl"
            records.write_text("\n".join(json.dumps({
                "frame_index": 5, "cup_id": cup_id, "bbox_xywh": box,
                "uncertainty_status": "confirmed",
            }) for cup_id, box in (("CUP_A", [10, 10, 10, 10]), ("CUP_B", [30, 10, 10, 10]),
                                  ("CUP_C", [50, 10, 10, 10]))) + "\n", encoding="utf-8")
            review = root / "manual.json"
            review.write_text(json.dumps({"reviewed_frames": [{"frame_index": 5, "event": "overlap",
                "tracks": [{"cup_id": "CUP_A", "bbox_xywh": [10, 10, 10, 10], "identity_resolved": True}],
                "unresolved_cup_ids": ["CUP_B", "CUP_C"]}]}), encoding="utf-8")
            result = evaluate_manual_review(records, review)
        self.assertEqual(result["identity_agreement"]["correct"], 1)
        self.assertEqual(result["identity_agreement"]["identity_swaps_observed"], 0)
        self.assertEqual(result["bounding_box_iou"]["mean"], 1.0)
        self.assertEqual(result["unresolved_manual_reference_count"], 2)


if __name__ == "__main__":
    unittest.main()
