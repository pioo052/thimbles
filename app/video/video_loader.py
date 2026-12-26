"""Validated, memory-efficient access to video files through OpenCV."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2


SUPPORTED_EXTENSIONS = {
    ".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".wmv", ".webm",
}


class VideoOpenError(ValueError):
    """Raised when a video cannot be opened or has unusable metadata."""


@dataclass(frozen=True)
class VideoInfo:
    path: str
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    codec: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def open_video(path: str | Path) -> cv2.VideoCapture:
    """Open a local video or raise a useful error; caller must release it."""
    video_path = Path(path).expanduser()
    if not video_path.exists() or not video_path.is_file():
        raise VideoOpenError(f"Video file does not exist: {video_path}")
    if video_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise VideoOpenError(
            f"Unsupported file extension {video_path.suffix or '(none)'!r}; "
            f"supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise VideoOpenError(f"OpenCV could not decode video: {video_path}")
    return capture


def read_video_info(path: str | Path) -> VideoInfo:
    """Read basic stream metadata without loading video frames into memory."""
    video_path = Path(path).expanduser().resolve()
    capture = open_video(video_path)
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0 or frame_count <= 0:
            raise VideoOpenError(f"Video has invalid dimensions or frame count: {video_path}")
        if fps <= 0:
            raise VideoOpenError(f"Video reports an invalid frame rate: {video_path}")
        codec_value = int(capture.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((codec_value >> (8 * index)) & 0xFF) for index in range(4)).strip("\x00 ")
        return VideoInfo(
            path=str(video_path), filename=video_path.name, width=width, height=height,
            fps=fps, frame_count=frame_count, duration_seconds=frame_count / fps,
            codec=codec or None,
        )
    finally:
        capture.release()
