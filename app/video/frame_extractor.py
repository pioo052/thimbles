"""Frame sampling and resizing helpers that keep memory use bounded."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .video_loader import VideoOpenError, open_video


@dataclass(frozen=True)
class SampledFrame:
    index: int
    timestamp_seconds: float
    image: np.ndarray


def resize_frame(frame: np.ndarray, max_width: int | None = None, max_height: int | None = None) -> np.ndarray:
    """Resize while preserving aspect ratio; return the input if already small enough."""
    if max_width is None and max_height is None:
        return frame
    height, width = frame.shape[:2]
    scale = min(
        max_width / width if max_width else 1.0,
        max_height / height if max_height else 1.0,
        1.0,
    )
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)


def extract_frames(
    path: str | Path,
    interval_seconds: float = 1.0,
    *,
    max_width: int | None = 640,
    max_height: int | None = 480,
) -> Iterator[SampledFrame]:
    """Yield one decoded frame per interval, with source-index timestamps.

    Only one source frame and one output sample are held at a time. Sampling uses
    sequential decoding, which works for variable codec seek behavior.
    """
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be greater than zero")
    capture = open_video(path)
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        capture.release()
        raise VideoOpenError(f"Video reports an invalid frame rate: {path}")
    stride = max(1, round(interval_seconds * fps))
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                yield SampledFrame(
                    index=frame_index,
                    timestamp_seconds=frame_index / fps,
                    image=resize_frame(frame, max_width, max_height),
                )
            frame_index += 1
    finally:
        capture.release()
