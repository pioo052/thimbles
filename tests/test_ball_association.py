"""Tests for evidence-gated initial sphere-to-cup association."""

from __future__ import annotations

import unittest

from app.tracking.ball_association import associate_initial_spheres


def tracks() -> dict[str, dict]:
    return {
        "CUP_A": {"id": "CUP_A", "center_xy": [100, 100]},
        "CUP_B": {"id": "CUP_B", "center_xy": [200, 100]},
        "CUP_C": {"id": "CUP_C", "center_xy": [300, 100]},
    }


def cup_frame(frame_index: int, *, lifted: set[str] | None = None,
              uncertain: set[str] | None = None,
              centers: dict[str, tuple[float, float]] | None = None) -> dict[str, dict]:
    lifted = lifted or set()
    uncertain = uncertain or set()
    centers = centers or {"CUP_A": (100, 70), "CUP_B": (200, 100), "CUP_C": (300, 70)}
    result = {}
    for cup_id, center in centers.items():
        result[cup_id] = {
            "frame_index": frame_index,
            "cup_id": cup_id,
            "bbox_xywh": [int(center[0] - 20), int(center[1] - 20), 40, 40],
            "center_xy": [center[0], center[1]],
            "uncertainty_status": "UNCERTAIN" if cup_id in uncertain else "confirmed",
        }
    return result


def ball_frame(frame_index: int, centers: list[tuple[float, float]], state: str = "VISIBLE") -> dict:
    detections = []
    for index, center in enumerate(centers, start=1):
        detections.append({"candidate_index": index, "center_xy": list(center),
                           "bbox_xywh": [int(center[0] - 10), int(center[1] - 10), 20, 20],
                           "state": state})
    return {"frame_index": frame_index, "timestamp_seconds": frame_index / 21.0,
            "frame_state": "VISIBLE" if detections else "NOT_VISIBLE",
            "visible_sphere_count": len(detections) if state == "VISIBLE" else None,
            "detections": detections}


def sequence(centers_by_frame: dict[int, list[tuple[float, float]]],
             *, cup_records: dict[int, dict[str, dict]] | None = None,
             state: str = "VISIBLE") -> tuple[dict[int, dict], dict[int, dict[str, dict]]]:
    ball_frames, cup_records = {}, cup_records or {}
    for frame_index, centers in centers_by_frame.items():
        ball_frames[frame_index] = ball_frame(frame_index, centers, state)
        cup_records.setdefault(frame_index, cup_frame(frame_index))
    return ball_frames, cup_records


class BallAssociationTests(unittest.TestCase):
    def test_single_sphere_is_associated_after_five_frames_of_unique_evidence(self) -> None:
        balls, cups = sequence({n: [(100, 130)] for n in range(10, 15)})
        result = associate_initial_spheres(balls, cups, tracks())
        self.assertEqual(result[13]["associations"][0]["association_status"], "UNCERTAIN")
        self.assertEqual(result[14]["associations"][0]["association_status"], "CONFIRMED")
        self.assertEqual(result[14]["associations"][0]["assigned_cup_id"], "CUP_A")

    def test_multiple_spheres_are_associated_independently(self) -> None:
        balls, cups = sequence({n: [(100, 130), (300, 130)] for n in range(10, 15)})
        result = associate_initial_spheres(balls, cups, tracks())
        self.assertEqual([a["assigned_cup_id"] for a in result[14]["associations"]],
                         ["CUP_A", "CUP_C"])
        self.assertEqual([a["sphere_detection_id"] for a in result[14]["associations"]],
                         ["F000014_C01", "F000014_C02"])

    def test_multiple_plausible_cups_produce_uncertain_not_nearest_assignment(self) -> None:
        cups_by_frame = {}
        balls = {}
        close_centers = {"CUP_A": (100, 70), "CUP_B": (120, 70), "CUP_C": (300, 100)}
        for frame_index in range(10, 15):
            balls[frame_index] = ball_frame(frame_index, [(110, 130)])
            cups_by_frame[frame_index] = cup_frame(frame_index, centers=close_centers)
        result = associate_initial_spheres(balls, cups_by_frame, tracks())
        association = result[14]["associations"][0]
        self.assertEqual(association["association_status"], "UNCERTAIN")
        self.assertIsNone(association["assigned_cup_id"])
        self.assertEqual(set(association["plausible_cup_ids"]), {"CUP_A", "CUP_B"})

    def test_unconfirmed_cup_record_blocks_association(self) -> None:
        cups_by_frame = {n: cup_frame(n, uncertain={"CUP_A"}) for n in range(10, 15)}
        balls, _ = sequence({n: [(100, 130)] for n in range(10, 15)}, cup_records=cups_by_frame)
        result = associate_initial_spheres(balls, cups_by_frame, tracks())
        self.assertEqual(result[14]["associations"][0]["association_status"], "UNCERTAIN")
        self.assertIsNone(result[14]["associations"][0]["assigned_cup_id"])

    def test_uncertain_sphere_detection_never_receives_a_cup_id(self) -> None:
        balls, cups = sequence({n: [(100, 130)] for n in range(10, 15)}, state="UNCERTAIN")
        result = associate_initial_spheres(balls, cups, tracks())
        association = result[14]["associations"][0]
        self.assertEqual(association["association_status"], "UNCERTAIN")
        self.assertIsNone(association["assigned_cup_id"])

    def test_no_visible_sphere_creates_no_association(self) -> None:
        balls, cups = sequence({10: []})
        result = associate_initial_spheres(balls, cups, tracks())
        self.assertEqual(result[10]["associations"], [])


if __name__ == "__main__":
    unittest.main()
