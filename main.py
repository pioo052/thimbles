"""Command-line entry point for the THIMBLE AI video inspection engine."""

from __future__ import annotations

import argparse
import json
import sys

from app.video import VideoOpenError, inspect_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect a video and create sampled-frame artifacts.")
    parser.add_argument("video", help="Path to an input video supported by the installed OpenCV codecs")
    parser.add_argument("--output", default="output/inspection", help="Directory for contact sheet and JSON report")
    parser.add_argument("--interval", type=float, default=1.0, help="Requested sampling interval in seconds (default: 1)")
    parser.add_argument("--max-frames", type=int, default=120, help="Maximum sampled frames to inspect (default: 120)")
    parser.add_argument("--scene-threshold", type=float, default=0.22, help="Normalized change threshold from 0 to 1")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.interval <= 0 or args.max_frames < 1:
        parser.error("--interval must be positive and --max-frames must be at least 1")
    try:
        report = inspect_video(args.video, args.output, interval_seconds=args.interval,
                               max_frames=args.max_frames, scene_threshold=args.scene_threshold)
    except (VideoOpenError, OSError, ValueError) as exc:
        print(f"Inspection failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"video": report["video"], "sampling": report["sampling"],
                      "scene_change_count": len(report["scene_change_detection"]["events"]),
                      "artifacts": report["artifacts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
