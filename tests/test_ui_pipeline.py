import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.ui.desktop import report_overview_text, report_table_rows
from app.ui.pipeline import discover_previous_runs, inspect_upload, stage_upload


def make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (96, 72))
    for index in range(4):
        frame = np.full((72, 96, 3), 20 + index * 25, dtype=np.uint8)
        writer.write(frame)
    writer.release()


class UiPipelineTests(unittest.TestCase):
    def test_valid_video_upload_is_validated_and_staged_without_changing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "clip.avi"
            make_video(source)
            before = source.read_bytes()
            run_dir, staged, metadata = stage_upload(source, root / "runs")
            self.assertTrue(staged.is_file())
            self.assertTrue(staged.is_relative_to(run_dir))
            self.assertEqual(metadata["frame_count"], 4)
            self.assertEqual(staged.read_bytes(), before)
            self.assertEqual(source.read_bytes(), before)
            second_run, second_staged, _ = stage_upload(source, root / "runs")
            self.assertNotEqual(run_dir, second_run)
            self.assertNotEqual(staged, second_staged)
            self.assertEqual(second_staged.read_bytes(), before)

    def test_invalid_and_unsupported_video_uploads_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_ext = root / "clip.txt"
            bad_ext.write_text("not video")
            with self.assertRaises(ValueError):
                inspect_upload(bad_ext)
            bad_content = root / "broken.mp4"
            bad_content.write_text("not a movie")
            with self.assertRaises(ValueError):
                inspect_upload(bad_content)

    def test_report_rendering_preserves_uncertainty_and_hidden_ball_state(self):
        report = {
            "overall_analysis_status": "UNCERTAIN",
            "overall_status_reason": "hidden sphere and unresolved interval",
            "sphere_observations": {"visible_sphere_count_histogram_in_m6_window": {"1": 2},
                                    "maximum_visible_spheres_in_a_resolved_m6_frame": 1,
                                    "persistent_ball_identity_count_from_m8": 1},
            "cup_results": [{"cup_id": "CUP_A", "result_status": "CONFIRMED",
                             "screen_position": {"screen_region": "center"}}],
            "persistent_ball_results": [{"ball_identity": {"ball_id": "BALL_001"},
                "original_cup_association": {"cup_id": "CUP_A", "status": "CONFIRMED",
                    "m7_evidence": {"evidence_frames": [8, 9], "evidence_timestamps_seconds": [.8, .9]}},
                "final_associated_cup": {"cup_id": "CUP_A", "status": "CONFIRMED", "screen_position": {"screen_region": "center"}},
                "ball_visibility": {"state": "OCCLUDED", "position": None}}],
            "uncertain_and_unavailable_results": {"m6_unresolved_detection_frames": [{"frame_index": 7}],
                                                    "m8_unresolved_identity_intervals": [{"start_frame": 20}]},
        }
        row = report_table_rows(report)[0]
        self.assertEqual(row[:5], ("CUP_A", "BALL_001", "center", "OCCLUDED", "CONFIRMED"))
        overview = report_overview_text(report)
        self.assertIn("UNKNOWN", overview)
        self.assertIn("OCCLUDED", overview)
        self.assertIn("evidence frames: [8, 9]", overview)

    def test_previous_run_discovery_resolves_video_inside_run_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run-01"
            (run / "analysis").mkdir(parents=True)
            (run / "annotated_video").mkdir()
            report = {"overall_analysis_status": "UNCERTAIN",
                      "game_video_metadata": {"path": "/incoming/game.mp4"}}
            report_path = run / "analysis/analysis_report.json"
            report_path.write_text(json.dumps(report))
            video = run / "annotated_video/thimble_ai_annotated.mp4"
            video.write_bytes(b"placeholder")
            items = discover_previous_runs(Path(tmp))
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["video_path"], video)
            self.assertEqual(items[0]["source_filename"], "game.mp4")

    def test_partial_run_without_final_report_is_not_marked_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run-interrupted"
            (run / "analysis").mkdir(parents=True)
            (run / "analysis/analysis_summary.json").write_text('{"status":"CONFIRMED"}')
            self.assertEqual(discover_previous_runs(Path(tmp)), [])


if __name__ == "__main__":
    unittest.main()
