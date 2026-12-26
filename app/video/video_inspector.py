"""Create compact inspection artifacts from a video without full-video buffering."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .frame_extractor import SampledFrame, extract_frames
from .video_loader import read_video_info


def _scene_change(previous: np.ndarray | None, current: np.ndarray) -> tuple[float | None, bool]:
    if previous is None:
        return None, False
    prev_small = cv2.resize(previous, (64, 36), interpolation=cv2.INTER_AREA)
    curr_small = cv2.resize(current, (64, 36), interpolation=cv2.INTER_AREA)
    difference = cv2.absdiff(prev_small, curr_small)
    score = float(np.mean(cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)) / 255.0)
    return score, score >= 0.22


def _write_contact_sheet(frames: list[SampledFrame], destination: Path, columns: int, thumb_width: int) -> None:
    if not frames:
        raise ValueError("No frames were decoded; cannot create a contact sheet")
    first_h, first_w = frames[0].image.shape[:2]
    thumb_h = max(1, round(first_h * thumb_width / first_w))
    label_h, padding = 26, 8
    rows = math.ceil(len(frames) / columns)
    sheet = np.full(
        (rows * (thumb_h + label_h + padding) + padding, columns * (thumb_width + padding) + padding, 3),
        28, dtype=np.uint8,
    )
    for position, sample in enumerate(frames):
        x = padding + (position % columns) * (thumb_width + padding)
        y = padding + (position // columns) * (thumb_h + label_h + padding)
        thumb = cv2.resize(sample.image, (thumb_width, thumb_h), interpolation=cv2.INTER_AREA)
        sheet[y:y + thumb_h, x:x + thumb_width] = thumb
        cv2.putText(sheet, f"{sample.timestamp_seconds:.2f}s  frame {sample.index}", (x, y + thumb_h + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(destination), sheet):
        raise OSError(f"Could not write contact sheet: {destination}")


def inspect_video(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    interval_seconds: float = 1.0,
    max_frames: int = 120,
    columns: int = 4,
    thumb_width: int = 320,
    scene_threshold: float = 0.22,
) -> dict[str, Any]:
    """Inspect a video and write a contact sheet and JSON metadata report."""
    if max_frames < 1 or columns < 1 or thumb_width < 1:
        raise ValueError("max_frames, columns, and thumb_width must be positive")
    if scene_threshold < 0 or scene_threshold > 1:
        raise ValueError("scene_threshold must be between 0 and 1")
    info = read_video_info(video_path)
    output = Path(output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    samples: list[SampledFrame] = []
    previous: np.ndarray | None = None
    scene_changes: list[dict[str, Any]] = []
    for sample in extract_frames(video_path, interval_seconds):
        if len(samples) >= max_frames:
            break
        score, changed = _scene_change(previous, sample.image)
        if changed and score is not None and score >= scene_threshold:
            scene_changes.append({
                "frame_index": sample.index,
                "timestamp_seconds": sample.timestamp_seconds,
                "difference_score": score,
            })
        samples.append(sample)
        previous = sample.image
    if not samples:
        raise ValueError("No frames could be decoded from the video")

    contact_sheet_path = output / "contact_sheet.jpg"
    metadata_path = output / "inspection.json"
    _write_contact_sheet(samples, contact_sheet_path, columns, thumb_width)
    report: dict[str, Any] = {
        "application": "THIMBLE AI",
        "inspection_created_at": datetime.now(timezone.utc).isoformat(),
        "video": info.to_dict(),
        "sampling": {
            "requested_interval_seconds": interval_seconds,
            "effective_interval_seconds": max(1, round(interval_seconds * info.fps)) / info.fps,
            "sampled_frame_count": len(samples),
            "max_frames": max_frames,
            "truncated_by_max_frames": len(samples) == max_frames and samples[-1].index < info.frame_count - 1,
            "sampled_frames": [
                {"frame_index": frame.index, "timestamp_seconds": frame.timestamp_seconds}
                for frame in samples
            ],
        },
        "scene_change_detection": {
            "method": "mean normalized grayscale absolute difference on 64x36 sampled frames",
            "threshold": scene_threshold,
            "events": scene_changes,
            "note": "Scene-change flags are visual-change cues, not verified shot boundaries.",
        },
        "artifacts": {"contact_sheet": str(contact_sheet_path.resolve()), "metadata": str(metadata_path.resolve())},
        "limitations": [
            "Scene changes are estimated only between sampled frames.",
            "No cup, ball, identity, or game outcome detection is performed in this milestone.",
        ],
    }
    metadata_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
