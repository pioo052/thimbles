"""Create permanent cup IDs from the user-confirmed Milestone 1 detections."""

from __future__ import annotations

import argparse
import json
import sys

from app.tracking.initializer import initialize_tracks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bind confirmed initial cup candidates to permanent IDs.")
    parser.add_argument("--detection-report", default="output/cup_detection/cup_detection_review.json")
    parser.add_argument("--correction-template", default="output/cup_detection/cup_corrections.template.json")
    parser.add_argument("--output", default="output/cup_tracking")
    parser.add_argument("--confirm", action="store_true", help="Confirm the reviewed Milestone 1 regions")
    args = parser.parse_args(argv)
    if not args.confirm:
        parser.error("--confirm is required; permanent IDs are not created from unconfirmed detections")
    try:
        data = initialize_tracks(
            args.detection_report,
            args.correction_template,
            args.output,
            confirmation_note="User visually confirmed all three Milestone 1 cup boxes.",
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Cup initialization failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"initialization": data["initialization"], "tracks": data["tracks"],
                      "execution": data["execution"], "artifacts": data["artifacts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
