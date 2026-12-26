"""Score tracking records against a small separate manual review set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def box_iou(first: list[int], second: list[int]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def evaluate_manual_review(records_path: str | Path, review_path: str | Path) -> dict[str, Any]:
    records: dict[int, dict[str, dict[str, Any]]] = {}
    with Path(records_path).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            records.setdefault(int(record["frame_index"]), {})[record["cup_id"]] = record
    review = json.loads(Path(review_path).read_text(encoding="utf-8"))
    ious: list[float] = []
    correct = resolved = abstained = provisional = identity_swaps = 0
    unresolved_references = 0
    frame_results: list[dict[str, Any]] = []
    for frame in review["reviewed_frames"]:
        frame_index = int(frame["frame_index"])
        predictions = records.get(frame_index, {})
        frame_ious: list[float] = []
        frame_matches = 0
        for reference in frame.get("tracks", []):
            if not reference.get("identity_resolved", False):
                unresolved_references += 1
                continue
            cup_id = reference["cup_id"]
            prediction = predictions.get(cup_id)
            if prediction is None:
                continue
            iou = box_iou(reference["bbox_xywh"], prediction["bbox_xywh"])
            competing = {other_id: box_iou(reference["bbox_xywh"], other["bbox_xywh"])
                         for other_id, other in predictions.items()}
            best_id = max(competing, key=competing.get) if competing else None
            if prediction["uncertainty_status"] == "UNCERTAIN":
                abstained += 1
            else:
                resolved += 1
                provisional += int(prediction["uncertainty_status"] == "provisional")
                frame_matches += int(best_id == cup_id)
                correct += int(best_id == cup_id)
                identity_swaps += int(best_id is not None and best_id != cup_id)
            ious.append(iou)
            frame_ious.append(iou)
        frame_results.append({
            "frame_index": frame_index,
            "event": frame["event"],
            "manual_resolved_references": len(frame_ious),
            "identity_matches": frame_matches,
            "prediction_abstentions": sum(
                1 for reference in frame.get("tracks", [])
                if reference.get("identity_resolved", False)
                and reference["cup_id"] in predictions
                and predictions[reference["cup_id"]]["uncertainty_status"] == "UNCERTAIN"
            ),
            "mean_box_iou": round(sum(frame_ious) / len(frame_ious), 4) if frame_ious else None,
            "unresolved_reference_ids": frame.get("unresolved_cup_ids", []),
            "predicted_states_for_unresolved_ids": {
                cup_id: predictions[cup_id]["uncertainty_status"]
                for cup_id in frame.get("unresolved_cup_ids", []) if cup_id in predictions
            },
        })
        unresolved_references += len(frame.get("unresolved_cup_ids", []))
    recovery_frames = [item for item in frame_results if "recovery" in item["event"]]
    recovery_successes = sum(
        item["identity_matches"] == item["manual_resolved_references"]
        and item["prediction_abstentions"] == 0
        for item in recovery_frames
    )
    return {
        "manual_review_file": str(Path(review_path).resolve()),
        "identity_agreement": {"correct": correct, "resolved_predictions": resolved,
                               "percent": round(100 * correct / resolved, 2) if resolved else None,
                               "identity_swaps_observed": identity_swaps,
                               "provisional_predictions_included": provisional,
                               "abstentions_on_resolved_references": abstained},
        "bounding_box_iou": {"evaluated_boxes": len(ious),
                             "mean": round(sum(ious) / len(ious), 4) if ious else None,
                             "minimum": round(min(ious), 4) if ious else None},
        "unresolved_manual_reference_count": unresolved_references,
        "manually_reviewed_frame_count": len(review["reviewed_frames"]),
        "manual_recovery_samples": {"attempted": len(recovery_frames), "successful": recovery_successes,
                                    "percent": round(100 * recovery_successes / len(recovery_frames), 2) if recovery_frames else None},
        "frame_results": frame_results,
        "scope_note": "These are nine manually reviewed frames, not a statistically representative accuracy estimate. Crossing/occlusion references are excluded where the original pixels do not establish identity.",
    }
