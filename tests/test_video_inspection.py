"""Standard-library tests for the video inspection engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.video import VideoOpenError, extract_frames, inspect_video, read_video_info


def make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (96, 64))
    if not writer.isOpened():
        raise RuntimeError("OpenCV MJPG VideoWriter is unavailable in this environment")
    try:
        for index in range(20):
            color = (20, 20, 220) if index < 10 else (220, 20, 20)
            frame = np.full((64, 96, 3), color, dtype=np.uint8)
            cv2.circle(frame, (index * 4 % 96, 32), 5, (255, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()


class VideoInspectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = self.root / "synthetic.avi"
        make_video(self.video)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_metadata_reports_stream_properties(self) -> None:
        info = read_video_info(self.video)
        self.assertEqual((info.width, info.height), (96, 64))
        self.assertEqual(info.fps, 10.0)
        self.assertEqual(info.frame_count, 20)
        self.assertAlmostEqual(info.duration_seconds, 2.0)

    def test_sampling_preserves_frame_indices_and_timestamps(self) -> None:
        samples = list(extract_frames(self.video, interval_seconds=0.5, max_width=48))
        self.assertEqual([sample.index for sample in samples], [0, 5, 10, 15])
        self.assertEqual([sample.timestamp_seconds for sample in samples], [0.0, 0.5, 1.0, 1.5])
        self.assertEqual(samples[0].image.shape[:2], (32, 48))

    def test_inspection_writes_contact_sheet_and_json_with_scene_change(self) -> None:
        output = self.root / "inspection"
        report = inspect_video(self.video, output, interval_seconds=0.5)
        self.assertTrue((output / "contact_sheet.jpg").is_file())
        self.assertTrue((output / "inspection.json").is_file())
        saved = json.loads((output / "inspection.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["sampling"]["sampled_frame_count"], 4)
        self.assertTrue(report["scene_change_detection"]["events"])

    def test_rejects_missing_and_unsupported_files(self) -> None:
        with self.assertRaises(VideoOpenError):
            read_video_info(self.root / "missing.mp4")
        unsupported = self.root / "notes.txt"
        unsupported.write_text("not a video", encoding="utf-8")
        with self.assertRaises(VideoOpenError):
            read_video_info(unsupported)

    def test_rejects_nonpositive_sampling_interval(self) -> None:
        with self.assertRaises(ValueError):
            list(extract_frames(self.video, interval_seconds=0))


if __name__ == "__main__":
    unittest.main()
