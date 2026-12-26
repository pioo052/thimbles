"""Run the sequential hybrid cup tracking engine."""

from __future__ import annotations

import argparse
import json
import sys

from app.tracking.hybrid_tracker import track_video
from app.video.video_loader import VideoOpenError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track CUP_A/B/C with conservative OpenCV-only association.")
    parser.add_argument("--initialization", default="output/cup_tracking/initial_tracks.json")
    parser.add_argument("--output", default="output/cup_tracking/run_m3")
    parser.add_argument("--max-frames", type=int, help="Optional frame cap for a short diagnostic run")
    args = parser.parse_args(argv)
    try:
        summary = track_video(args.initialization, args.output, max_frames=args.max_frames)
    except (OSError, ValueError, VideoOpenError, json.JSONDecodeError) as exc:
        print(f"Tracking failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: summary[key] for key in (
        "processed_frame_range", "frames_processed", "processing_fps", "elapsed_seconds",
        "process_cpu_seconds", "process_cpu_percent_of_one_core", "peak_rss_kib",
        "per_track_state_counts", "artifacts",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
