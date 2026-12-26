"""CLI for multi-frame initial cup detection and manual box correction."""

from __future__ import annotations

import argparse
import json
import sys

from app.detection import detect_initial_cups
from app.video.video_loader import VideoOpenError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Propose three anonymous initial cup regions for manual review.")
    parser.add_argument("video", help="Input video path")
    parser.add_argument("--output", default="output/cup_detection", help="Review artifacts directory")
    parser.add_argument("--scan-start", type=float, default=2.5, help="Earliest initialization time in seconds")
    parser.add_argument("--scan-end", type=float, default=15.0, help="Latest initialization time in seconds")
    parser.add_argument("--sample-interval", type=float, default=0.2, help="Interval between initialization samples")
    parser.add_argument("--corrections", help="Edited cup_corrections.template.json with corrected bounding boxes")
    args = parser.parse_args(argv)
    try:
        report = detect_initial_cups(args.video, args.output, scan_start_seconds=args.scan_start,
                                     scan_end_seconds=args.scan_end, sample_interval_seconds=args.sample_interval,
                                     correction_path=args.corrections)
    except (VideoOpenError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Cup initialization failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": report["confirmation_status"], "proposals": report["automatic_proposals"],
                      "resources": report["resources"], "artifacts": report["artifacts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
