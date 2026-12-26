"""Tests for persistent ball IDs, hidden states, and conservative recovery."""

from __future__ import annotations

import unittest

from app.tracking.ball_association import _cup_geometry
from app.tracking.ball_identity_tracker import (
    BallTrackMemory,
    _unique_recovery_evidence,
    _update_track,
)


def initial_tracks() -> dict[str, dict]:
    return {
        "CUP_A": {"id": "CUP_A", "center_xy": [100, 100]},
        "CUP_B": {"id": "CUP_B", "center_xy": [200, 100]},
        "CUP_C": {"id": "CUP_C", "center_xy": [300, 100]},
    }


def cup_record(cup_id: str, center: tuple[float, float] = (100, 70),
               state: str = "confirmed") -> dict:
    return {"cup_id": cup_id, "center_xy": list(center),
            "bbox_xywh": [int(center[0] - 20), int(center[1] - 20), 40, 40],
            "uncertainty_status": state, "visibility_state": "visible" if state == "confirmed" else "uncertain"}


def visible_link(frame_index: int, center: tuple[float, float]) -> dict:
    return {"sphere_detection_id": f"F{frame_index:06d}_C01",
            "detection": {"center_xy": list(center), "bbox_xywh": [int(center[0]-10), int(center[1]-10), 20, 20]},
            "association_evidence": {"fixture": "confirmed M7 link"}}


class BallIdentityTrackerTests(unittest.TestCase):
    def test_normal_visible_motion_keeps_ball_id_and_original_cup(self) -> None:
        track = BallTrackMemory("BALL_001", "CUP_A", "EVENT_A", 1)
        for frame_index, center in [(1, (100, 130)), (2, (105, 130)), (3, (112, 130))]:
            record, _ = _update_track(
                track, frame_index, cup_record("CUP_A"),
                direct_visible_link=visible_link(frame_index, center),
                uncertain_candidates=[], recovery_candidates=[],
                lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3,
            )
            self.assertEqual(record["state"], "VISIBLE")
            self.assertEqual(record["ball_id"], "BALL_001")
            self.assertEqual(record["initial_cup_id"], "CUP_A")
        self.assertEqual(track.last_visible_center, (112.0, 130.0))

    def test_cup_crossing_does_not_rename_or_transfer_ball_identity(self) -> None:
        track = BallTrackMemory("BALL_001", "CUP_A", "EVENT_A", 1)
        _update_track(track, 1, cup_record("CUP_A"), direct_visible_link=visible_link(1, (100, 130)),
                      uncertain_candidates=[], recovery_candidates=[],
                      lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3)
        # CUP_A has crossed to the other side. The track's immutable carrier ID stays CUP_A.
        moved_a = cup_record("CUP_A", center=(300, 70))
        record, _ = _update_track(track, 2, moved_a, direct_visible_link=None,
                                  uncertain_candidates=[], recovery_candidates=[],
                                  lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3)
        self.assertEqual(record["state"], "OCCLUDED")
        self.assertEqual(record["initial_cup_id"], "CUP_A")
        self.assertIsNone(record["current_observation"])

    def test_overlapping_uncertain_carrier_preserves_uncertainty(self) -> None:
        track = BallTrackMemory("BALL_001", "CUP_A", "EVENT_A", 1)
        record, _ = _update_track(track, 1, cup_record("CUP_A", state="UNCERTAIN"),
                                  direct_visible_link=None, uncertain_candidates=[], recovery_candidates=[],
                                  lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3)
        self.assertEqual(record["state"], "UNCERTAIN")
        self.assertEqual(record["initial_cup_id"], "CUP_A")
        self.assertFalse(record["current_position_observed"])

    def test_disappearance_and_unique_reappearance_recovers_only_after_three_frames(self) -> None:
        tracks = initial_tracks()
        track = BallTrackMemory("BALL_001", "CUP_A", "EVENT_A", 1)
        _update_track(track, 1, cup_record("CUP_A"), direct_visible_link=visible_link(1, (100, 130)),
                      uncertain_candidates=[], recovery_candidates=[],
                      lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3)
        hidden, _ = _update_track(track, 2, cup_record("CUP_A"), direct_visible_link=None,
                                  uncertain_candidates=[], recovery_candidates=[],
                                  lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3)
        self.assertEqual(hidden["state"], "OCCLUDED")
        recovered = None
        recovery_event = None
        for frame_index in [3, 4, 5]:
            detection = {"sphere_detection_id": f"F{frame_index:06d}_C01",
                         "state": "VISIBLE", "center_xy": [100.0, 130.0],
                         "bbox_xywh": [90, 120, 20, 20]}
            carrier_records = {cup_id: cup_record(cup_id, (100, 70) if cup_id == "CUP_A"
                                                   else ((200, 100) if cup_id == "CUP_B" else (300, 100)))
                               for cup_id in tracks}
            assigned_cup, geometry = _unique_recovery_evidence(detection, carrier_records, tracks)
            self.assertEqual(assigned_cup, "CUP_A")
            recovered, recovery_event = _update_track(
                track, frame_index, carrier_records["CUP_A"], direct_visible_link=None,
                uncertain_candidates=[], recovery_candidates=[(detection, assigned_cup, geometry)],
                lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3,
            )
            if frame_index < 5:
                self.assertEqual(recovered["state"], "UNCERTAIN")
                self.assertFalse(recovered["current_position_observed"])
        self.assertEqual(recovered["state"], "VISIBLE")
        self.assertEqual(recovery_event["ball_id"], "BALL_001")
        self.assertEqual(recovery_event["initial_cup_id"], "CUP_A")
        self.assertEqual(len(recovery_event["supporting_frames"]), 3)

    def test_ambiguous_reappearance_cannot_switch_to_nearest_cup(self) -> None:
        tracks = initial_tracks()
        track = BallTrackMemory("BALL_001", "CUP_A", "EVENT_A", 1)
        _update_track(track, 1, cup_record("CUP_A"), direct_visible_link=visible_link(1, (100, 130)),
                      uncertain_candidates=[], recovery_candidates=[],
                      lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3)
        _update_track(track, 2, cup_record("CUP_A"), direct_visible_link=None,
                      uncertain_candidates=[], recovery_candidates=[],
                      lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3)
        centers = {"CUP_A": (100, 70), "CUP_B": (120, 70), "CUP_C": (300, 100)}
        carrier_records = {cup_id: cup_record(cup_id, center) for cup_id, center in centers.items()}
        detection = {"sphere_detection_id": "F000003_C01", "state": "VISIBLE",
                     "center_xy": [110.0, 130.0], "bbox_xywh": [100, 120, 20, 20]}
        assigned_cup, geometry = _unique_recovery_evidence(detection, carrier_records, tracks)
        self.assertIsNone(assigned_cup)
        record, recovery = _update_track(
            track, 3, carrier_records["CUP_A"], direct_visible_link=None,
            uncertain_candidates=[], recovery_candidates=[(detection, assigned_cup, geometry)],
            lost_after_missing_carrier_frames=30, recovery_confirmation_frames=3,
        )
        self.assertEqual(record["state"], "UNCERTAIN")
        self.assertIsNone(recovery)
        self.assertEqual(record["initial_cup_id"], "CUP_A")

    def test_lost_is_only_emitted_after_carrier_record_loss_window(self) -> None:
        track = BallTrackMemory("BALL_001", "CUP_A", "EVENT_A", 1)
        _update_track(track, 1, cup_record("CUP_A"), direct_visible_link=visible_link(1, (100, 130)),
                      uncertain_candidates=[], recovery_candidates=[],
                      lost_after_missing_carrier_frames=2, recovery_confirmation_frames=3)
        first, _ = _update_track(track, 2, None, direct_visible_link=None,
                                 uncertain_candidates=[], recovery_candidates=[],
                                 lost_after_missing_carrier_frames=2, recovery_confirmation_frames=3)
        last, _ = _update_track(track, 3, None, direct_visible_link=None,
                                uncertain_candidates=[], recovery_candidates=[],
                                lost_after_missing_carrier_frames=2, recovery_confirmation_frames=3)
        self.assertEqual(first["state"], "UNCERTAIN")
        self.assertEqual(last["state"], "LOST")
        self.assertFalse(last["current_position_observed"])


if __name__ == "__main__":
    unittest.main()
