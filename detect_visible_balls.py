"""Run the Product 2, Milestone 6 visible sphere detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.detection.ball_detector import run_visible_ball_detection


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="/home/cyberpierre/Desktop/thimbles_trick(720p).mp4")
    parser.add_argument("--output-dir", default="output/ball_detection")
    parser.add_argument("--reference", default="output/ball_detection/ball_reference_set.json")
    parser.add_argument("--start-frame", type=int, default=68)
    parser.add_argument("--end-frame", type=int, default=190)
    args = parser.parse_args()
    report = run_visible_ball_detection(args.video, args.output_dir, args.reference,
                                        start_frame=args.start_frame, end_frame=args.end_frame)
    print(json.dumps({
        "detections": report["artifacts"]["detections_jsonl"],
        "review": report["artifacts"]["review_image"],
        "summary": str((Path(args.output_dir).resolve() / "ball_detection_summary.json")),
        "frames_processed": report["frame_range"]["frames_processed"],
        "manual_metrics": report["manual_reference_validation"],
        "performance": report["performance"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
