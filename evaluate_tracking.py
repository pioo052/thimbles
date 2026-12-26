"""Score JSONL tracking records against a separate manually reviewed set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.tracking.evaluation import evaluate_manual_review


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate tracking against manually reviewed boxes and IDs.")
    parser.add_argument("--records", default="output/cup_tracking/run_m3/tracking.jsonl")
    parser.add_argument("--review", default="output/cup_tracking/run_m3/manual_review_set.json")
    parser.add_argument("--output", default="output/cup_tracking/run_m3/evaluation_results.json")
    args = parser.parse_args()
    result = evaluate_manual_review(args.records, args.review)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"identity_agreement": result["identity_agreement"],
                      "bounding_box_iou": result["bounding_box_iou"],
                      "unresolved_manual_reference_count": result["unresolved_manual_reference_count"],
                      "output": str(Path(args.output).resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
