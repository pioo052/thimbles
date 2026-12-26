import unittest

from app.tracking.analysis_engine import build_analysis_report


PATHS = {key: f"{key}.json" for key in (
    "cup_tracking_jsonl", "cup_tracking_summary", "ball_detection_jsonl",
    "ball_detection_summary", "initial_associations", "ball_identity_jsonl",
    "ball_identity_summary", "final_cup_results",
)}


def inputs(ball_cups=("CUP_X",), final_status="CONFIRMED", m6_state="VISIBLE", conflict=False):
    event_rows = []
    accepted = []
    tracks = []
    final_results = []
    m8_frame_tracks = []
    for i, cup_id in enumerate(ball_cups):
        event_id = f"EV_{i}"
        event_cup = ("CUP_Y" if conflict and i == 0 else cup_id)
        event_rows.append({"association_event_id": event_id, "cup_id": event_cup,
                           "source_frame_range": [10, 12], "confirmed_frame_count": 3})
        accepted.extend({"association_status": "CONFIRMED", "cup_id": event_cup,
                         "source_frame_index": frame, "timestamp_seconds": frame / 10}
                        for frame in (10, 11, 12))
        ball_id = f"BALL_{i + 1:03d}"
        tracks.append({"ball_id": ball_id, "initial_cup_id": cup_id,
                       "association_event_id": event_id, "first_supported_frame": 10,
                       "source_frame_range_of_initial_visible_association": [10, 12],
                       "association_evidence_frames": 3})
        m8_frame_tracks.append({"ball_id": ball_id, "state": "OCCLUDED",
                                "current_position_observed": False, "current_observation": None,
                                "decision_reason": "hidden under cup", "decision_evidence": {"no_position": True}})
        final_results.append({"cup_id": cup_id, "result_status": final_status,
                              "screen_position": ({"center_xy": [100 + i, 200], "bbox_xywh": [90, 180, 20, 40]}
                                                  if final_status == "CONFIRMED" else None)})
    return dict(
        cup_summary={"processed_frame_range": [0, 20], "processing_fps": 10},
        m6_records=[{"frame_index": 2, "timestamp_seconds": .2, "frame_state": m6_state,
                     "visible_sphere_count": 1 if m6_state == "VISIBLE" else None,
                     "detections": [{"state": "VISIBLE"}] if m6_state == "VISIBLE" else []}],
        m6_summary={"frame_range": {"start_frame": 0, "end_frame": 20}, "unresolved_frames": []},
        m7={"accepted_associations": accepted, "association_events": event_rows},
        m8_summary={"source_video": {"path": "source.mp4", "fps": 21, "frame_count": 21},
                    "frame_range": [0, 20], "ball_tracks": tracks,
                    "unresolved_identity_intervals": []},
        m8_records=[{"frame_index": 20, "timestamp_seconds": 20 / 21, "tracks": m8_frame_tracks}],
        m9={"final_frame_index": 20, "final_timestamp_seconds": 20 / 21,
            "results": final_results},
        input_paths=PATHS,
    )


class AnalysisEngineTests(unittest.TestCase):
    def test_variable_ball_counts_and_hidden_ball_positions(self):
        for count in (1, 3):
            cup_ids = tuple(f"CUP_{i}" for i in range(count))
            report = build_analysis_report(**inputs(cup_ids))
            self.assertEqual(len(report["persistent_ball_results"]), count)
            self.assertEqual(report["sphere_observations"]["persistent_ball_identity_count_from_m8"], count)
            for result in report["persistent_ball_results"]:
                self.assertEqual(result["ball_visibility"]["state"], "OCCLUDED")
                self.assertIsNone(result["ball_visibility"]["position"])

    def test_conflicting_m7_m8_event_withholds_final_cup_position(self):
        report = build_analysis_report(**inputs(("CUP_X",), conflict=True))
        result = report["persistent_ball_results"][0]
        self.assertEqual(result["original_cup_association"]["status"], "UNCERTAIN")
        self.assertEqual(result["final_associated_cup"]["status"], "UNCERTAIN")
        self.assertIsNone(result["final_associated_cup"]["screen_position"])
        self.assertEqual(report["overall_analysis_status"], "UNCERTAIN")

    def test_missing_final_cup_is_unknown(self):
        data = inputs(("CUP_X",))
        data["m9"]["results"] = []
        report = build_analysis_report(**data)
        result = report["persistent_ball_results"][0]
        self.assertEqual(result["final_associated_cup"]["status"], "UNKNOWN")
        self.assertEqual(report["overall_analysis_status"], "UNCERTAIN")

    def test_uncertain_final_cup_is_not_reported_as_confirmed(self):
        report = build_analysis_report(**inputs(("CUP_X",), final_status="UNCERTAIN"))
        result = report["persistent_ball_results"][0]
        self.assertEqual(result["final_associated_cup"]["status"], "UNCERTAIN")
        self.assertIsNone(result["final_associated_cup"]["screen_position"])

    def test_uncertain_m6_count_and_total_game_count_remain_unknown(self):
        report = build_analysis_report(**inputs(("CUP_X",), m6_state="UNCERTAIN"))
        self.assertIsNone(report["sphere_observations"]["total_game_sphere_count"])
        self.assertIsNone(report["sphere_observations"]["maximum_visible_spheres_in_a_resolved_m6_frame"])


if __name__ == "__main__":
    unittest.main()
