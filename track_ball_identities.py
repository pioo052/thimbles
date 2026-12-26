"""Run Product 2, Milestone 8 ball identity state tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.tracking.ball_identity_tracker import run_ball_identity_tracking


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default="/home/cyberpierre/Desktop/thimbles_trick(720p).mp4")
    parser.add_argument("--initial-tracks", default="output/cup_tracking/initial_tracks.json")
    parser.add_argument("--cup-tracking", default="output/cup_tracking/run_m4/tracking.jsonl")
    parser.add_argument("--ball-detections", default="output/ball_detection/ball_detections.jsonl")
    parser.add_argument("--initial-associations", default="output/ball_detection/initial_ball_associations.json")
    parser.add_argument("--manual-review", default="output/ball_identity_m8/ball_identity_manual_review.json")
    parser.add_argument("--output-dir", default="output/ball_identity_m8")
    parser.add_argument("--recovery-frames", type=int, default=3)
    parser.add_argument("--lost-after-missing-carrier-frames", type=int, default=30)
    args = parser.parse_args()
    report = run_ball_identity_tracking(
        args.video, args.initial_tracks, args.cup_tracking, args.ball_detections,
        args.initial_associations, args.manual_review, args.output_dir,
        recovery_confirmation_frames=args.recovery_frames,
        lost_after_missing_carrier_frames=args.lost_after_missing_carrier_frames,
    )
    print(json.dumps({
        "frame_level_tracking": str(Path(args.output_dir).resolve() / "ball_identity_tracking.jsonl"),
        "summary": str(Path(args.output_dir).resolve() / "ball_identity_summary.json"),
        "review": str(Path(args.output_dir).resolve() / "ball_identity_review.jpg"),
        "ball_tracks": report["ball_tracks"],
        "state_counts": report["state_counts"],
        "performance": report["performance"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
