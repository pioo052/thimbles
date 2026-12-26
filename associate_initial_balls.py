"""Run the Product 2, Milestone 7 initial association engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.tracking.ball_association import run_initial_ball_association


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="/home/cyberpierre/Desktop/thimbles_trick(720p).mp4")
    parser.add_argument("--initial-tracks", default="output/cup_tracking/initial_tracks.json")
    parser.add_argument("--ball-detections", default="output/ball_detection/ball_detections.jsonl")
    parser.add_argument("--ball-reference", default="output/ball_detection/ball_reference_set.json")
    parser.add_argument("--manual-review", default="output/ball_detection/association_manual_review.json")
    parser.add_argument("--cup-tracking", default="output/cup_tracking/run_m4/tracking.jsonl")
    parser.add_argument("--output-dir", default="output/ball_detection")
    parser.add_argument("--persistence-frames", type=int, default=5)
    args = parser.parse_args()
    report = run_initial_ball_association(
        args.video, args.initial_tracks, args.ball_detections, args.ball_reference,
        args.manual_review, args.cup_tracking, args.output_dir,
        min_persistence_frames=args.persistence_frames,
    )
    print(json.dumps({
        "summary": str((Path(args.output_dir).resolve() / "association_summary.json")),
        "associations": str((Path(args.output_dir).resolve() / "initial_ball_associations.json")),
        "review": str((Path(args.output_dir).resolve() / "association_review.jpg")),
        "confirmed_links": report["accepted_frame_level_association_count"],
        "unresolved_links": report["unresolved_detection_association_count"],
        "performance": report["performance"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
