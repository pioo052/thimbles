"""Tests for permanent cup IDs and Milestone 2 initialization."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.tracking.identity_registry import CUP_COLORS, CUP_IDS, CupIdentity, CupIdentityRegistry
from app.tracking.initializer import build_initialization_data, initialize_tracks


def make_track(cup_id: str, bbox: tuple[int, int, int, int]) -> CupIdentity:
    color = CUP_COLORS[cup_id]
    x, y, width, height = bbox
    return CupIdentity(cup_id, bbox, (x + width // 2, y + height // 2), color["name"], color["hex"])


def sample_detection_report() -> dict:
    return {
        "video": {"path": "/tmp/game.mp4", "filename": "game.mp4", "width": 588, "height": 1280,
                  "fps": 21.0, "frame_count": 100, "duration_seconds": 100 / 21},
        "detector": {"stable_window_frames": [50, 54, 58, 62, 66],
                     "stable_window_timestamps_seconds": [50 / 21, 54 / 21, 58 / 21, 62 / 21, 66 / 21]},
        "automatic_proposals": [
            {"candidate_id": "CANDIDATE_1", "bbox": [100, 500, 40, 80], "center": [120, 540]},
            {"candidate_id": "CANDIDATE_2", "bbox": [250, 500, 40, 80], "center": [270, 540]},
            {"candidate_id": "CANDIDATE_3", "bbox": [400, 500, 40, 80], "center": [420, 540]},
        ],
        "manual_corrections": [],
    }


class CupIdentityTests(unittest.TestCase):
    def test_exactly_three_unique_ids_and_fixed_colors(self) -> None:
        registry = CupIdentityRegistry([make_track(cup_id, (index * 10, 10, 20, 30))
                                        for index, cup_id in enumerate(CUP_IDS)])
        self.assertEqual(tuple(track.cup_id for track in registry.tracks), CUP_IDS)
        self.assertEqual({track.cup_id: track.color_name for track in registry.tracks},
                         {"CUP_A": "green", "CUP_B": "blue", "CUP_C": "orange"})
        self.assertEqual({track.cup_id: track.color_hex for track in registry.tracks},
                         {"CUP_A": "#00FF00", "CUP_B": "#0080FF", "CUP_C": "#FFA500"})

    def test_box_updates_keep_identity_and_color_when_positions_change(self) -> None:
        registry = CupIdentityRegistry([make_track(cup_id, (index * 100, 10, 20, 30))
                                        for index, cup_id in enumerate(CUP_IDS)])
        registry.update_geometry("CUP_A", (450, 200, 20, 30))
        registry.update_geometry("CUP_B", (20, 200, 20, 30))
        self.assertEqual(registry.get("CUP_A").bbox, (450, 200, 20, 30))
        self.assertEqual(registry.get("CUP_A").color_name, "green")
        self.assertEqual(registry.get("CUP_B").bbox, (20, 200, 20, 30))
        self.assertEqual(registry.get("CUP_B").color_name, "blue")
        self.assertEqual(tuple(track.cup_id for track in registry.tracks), CUP_IDS)

    def test_invalid_or_duplicate_ids_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CupIdentityRegistry([make_track("CUP_A", (0, 0, 10, 10))] * 3)
        with self.assertRaises(ValueError):
            CupIdentityRegistry([make_track("CUP_A", (0, 0, 10, 10)),
                                 make_track("CUP_B", (20, 0, 10, 10)),
                                 CupIdentity("CUP_X", (40, 0, 10, 10), (45, 5), "unknown", "#000000")])

    def test_initialization_maps_confirmed_candidates_and_uses_final_evidence_frame(self) -> None:
        data = build_initialization_data(sample_detection_report(), detection_report_path="report.json",
                                         correction_template_path="template.json",
                                         confirmation_note="Confirmed by user")
        self.assertEqual([track["id"] for track in data["tracks"]], list(CUP_IDS))
        self.assertEqual(data["initialization"]["frame_index"], 66)
        self.assertEqual(data["tracks"][0]["bbox_source"], "automatic_detection_user_confirmed")

    def test_source_detection_and_template_files_remain_unchanged(self) -> None:
        def digest(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "detection.json"
            template_path = root / "template.json"
            report_path.write_text(json.dumps(sample_detection_report()), encoding="utf-8")
            template_path.write_text(json.dumps({"video": "game.mp4", "corrections": {}}), encoding="utf-8")
            before = digest(report_path), digest(template_path)
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
            build_initialization_data(loaded, detection_report_path=report_path,
                                      correction_template_path=template_path,
                                      confirmation_note="Confirmed by user")
            self.assertEqual(before, (digest(report_path), digest(template_path)))

    def test_initializer_writes_separate_files_and_preserves_inputs(self) -> None:
        def digest(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_path = root / "game.avi"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (588, 1280))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(20):
                    writer.write(np.full((1280, 588, 3), (70, 42, 18), dtype=np.uint8))
            finally:
                writer.release()
            report = sample_detection_report()
            report["video"].update({"path": str(video_path), "filename": "game.avi", "fps": 10.0,
                                    "frame_count": 20, "duration_seconds": 2.0})
            report["detector"]["stable_window_frames"] = [4, 5, 6, 7, 8]
            report["detector"]["stable_window_timestamps_seconds"] = [0.4, 0.5, 0.6, 0.7, 0.8]
            report_path = root / "detection.json"
            template_path = root / "template.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            template_path.write_text(json.dumps({"video": "game.avi", "corrections": {}}), encoding="utf-8")
            before = digest(report_path), digest(template_path)
            output_dir = root / "cup_tracking"
            result = initialize_tracks(report_path, template_path, output_dir,
                                       confirmation_note="Confirmed by user")
            self.assertTrue((output_dir / "initial_tracks.json").is_file())
            self.assertTrue((output_dir / "initialization_preview.jpg").is_file())
            self.assertEqual(result["initialization"]["frame_index"], 8)
            self.assertEqual(before, (digest(report_path), digest(template_path)))


if __name__ == "__main__":
    unittest.main()
