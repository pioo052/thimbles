"""Export the Milestone 4 tracker records as a separate annotated video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.video.export_tracking import export_annotated_tracking


def main() -> int:
    parser = argparse.ArgumentParser(description="Export an annotated clip from Milestone 4 frame-level records.")
    parser.add_argument("--run", default="output/cup_tracking/run_m4")
    parser.add_argument("--output", default="output/cup_tracking/final")
    args = parser.parse_args()
    try:
        result = export_annotated_tracking(args.run, args.output)
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"Annotated export failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"video": result["export"]["path"],
                      "report": str(Path(args.output).resolve() / "final_tracking_report.json"),
                      "frames": result["export"]["frame_count_written"],
                      "audio_preserved": result["export"]["audio_preserved"],
                      "processing_fps": result["export"]["processing_fps"],
                      "peak_rss_kib": result["export"]["peak_rss_kib"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
