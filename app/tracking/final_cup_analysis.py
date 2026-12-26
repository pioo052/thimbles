"""Milestone 9: resolve final cup positions from confirmed Product 1 records."""

from __future__ import annotations

import hashlib
import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[2]
SOURCE_VIDEO = Path("/home/cyberpierre/Desktop/thimbles_trick(720p).mp4")
CUP_TRACKING = ROOT / "output/cup_tracking/run_m4/tracking.jsonl"
M7_ASSOCIATIONS = ROOT / "output/ball_detection/initial_ball_associations.json"
M8_SUMMARY = ROOT / "output/ball_identity_m8/ball_identity_summary.json"
OUT_DIR = ROOT / "output/final_analysis"
COLORS_BGR = {"CUP_A": (0, 255, 0), "CUP_B": (255, 128, 0), "CUP_C": (0, 165, 255)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _association_map(m7: dict[str, Any], m8: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return ball IDs indexed by cup, requiring M7 and M8 to agree."""
    m7_by_cup: dict[str, set[str]] = {}
    for item in m7.get("accepted_associations", []):
        if item.get("association_status") == "CONFIRMED" and item.get("cup_id"):
            m7_by_cup.setdefault(item["cup_id"], set()).add(item["cup_id"])
    # M7 stores frame-level accepted evidence; M8 creates one permanent ball track
    # per supported M7 event. Keep the fixed association declared by M8, and
    # cross-check that M7 has a confirmed event for the same cup.
    result: dict[str, list[dict[str, Any]]] = {}
    for track in m8.get("ball_tracks", []):
        cup_id = track.get("initial_cup_id")
        if cup_id not in m7_by_cup:
            raise ValueError(f"M8 association {track.get('ball_id')} -> {cup_id} lacks confirmed M7 evidence")
        result.setdefault(cup_id, []).append({
            "ball_id": track["ball_id"],
            "association_event_id": track.get("association_event_id"),
            "initial_association_frames": track.get("source_frame_range_of_initial_visible_association"),
            "initial_association_evidence_frames": track.get("association_evidence_frames"),
        })
    return result


def build_final_results(
    cup_records: list[dict[str, Any]],
    associations_by_cup: dict[str, list[dict[str, Any]]],
    final_frame: int | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Use only records at the last input frame; never substitute screen order."""
    if not cup_records:
        raise ValueError("No cup tracking records supplied")
    frame = max(int(record["frame_index"]) for record in cup_records) if final_frame is None else final_frame
    final_by_id = {
        record["cup_id"]: record for record in cup_records
        if int(record["frame_index"]) == frame
    }
    cups = []
    for cup_id in ("CUP_A", "CUP_B", "CUP_C"):
        record = final_by_id.get(cup_id)
        common: dict[str, Any] = {
            "cup_id": cup_id,
            "associated_balls": associations_by_cup.get(cup_id, []),
        }
        if record is None:
            cups.append({**common, "result_status": "UNAVAILABLE", "reason": "no_tracking_record_at_final_frame"})
            continue
        if record.get("uncertainty_status") != "confirmed" or record.get("visibility_state") != "visible":
            cups.append({
                **common,
                "result_status": "UNCERTAIN",
                "reason": "final_frame_cup_record_is_not_confirmed_and_visible",
                "record_status": record.get("uncertainty_status"),
                "visibility_state": record.get("visibility_state"),
                "uncertainty_reasons": record.get("uncertainty_reasons", []),
                "last_confirmed_frame": record.get("last_confirmed_frame"),
            })
            continue
        cups.append({
            **common,
            "result_status": "CONFIRMED",
            "screen_position": {
                "bbox_xywh": record["bbox_xywh"],
                "center_xy": record["center_xy"],
                "coordinate_origin": "top_left",
                "screen_region": _screen_region(record["center_xy"]),
            },
            "evidence": {
                "frame_index": frame,
                "timestamp_seconds": record["timestamp_seconds"],
                "uncertainty_status": record["uncertainty_status"],
                "visibility_state": record["visibility_state"],
                "identity_confidence": record.get("identity_confidence"),
                "confidence_basis": record.get("confidence_basis"),
                "tracking_method": record.get("tracking_method"),
                "assignment_decision": record.get("assignment_decision"),
                "evidence_source": str(CUP_TRACKING),
            },
        })
    return frame, cups


def _screen_region(center: list[float] | tuple[float, float]) -> str:
    """Descriptive geometry only; never used to assign identities."""
    x = float(center[0])
    return "left" if x < 588 / 3 else "center" if x < 2 * 588 / 3 else "right"


def _annotate(frame: Any, frame_index: int, cups: list[dict[str, Any]], ball_states: dict[str, str]) -> Any:
    image = frame.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1] - 1, 39), (16, 16, 16), -1)
    cv2.putText(image, f"FINAL CUP IDENTIFICATION  |  frame {frame_index}", (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
    for cup in cups:
        if cup["result_status"] != "CONFIRMED":
            continue
        cup_id = cup["cup_id"]
        x, y, w, h = (int(v) for v in cup["screen_position"]["bbox_xywh"])
        cx, cy = (int(round(v)) for v in cup["screen_position"]["center_xy"])
        color = COLORS_BGR[cup_id]
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)
        label = cup_id
        label_width = 84
        cv2.rectangle(image, (x, max(40, y - 27)), (min(image.shape[1] - 1, x + label_width), y), color, -1)
        cv2.putText(image, label, (x + 4, max(58, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(image, (cx, cy), color, cv2.MARKER_CROSS, 18, 3)
    # Product 2 explicitly has no observed sphere position after it is covered.
    state_text = "BALL STATES: " + " | ".join(f"{ball}: {state}" for ball, state in sorted(ball_states.items()))
    cv2.rectangle(image, (7, image.shape[0] - 39), (image.shape[1] - 7, image.shape[0] - 7), (20, 20, 20), -1)
    cv2.putText(image, state_text, (13, image.shape[0] - 17), cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (240, 240, 240), 1, cv2.LINE_AA)
    return image


def run_analysis() -> dict[str, Any]:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cup_records = _load_jsonl(CUP_TRACKING)
    m7 = json.loads(M7_ASSOCIATIONS.read_text(encoding="utf-8"))
    m8 = json.loads(M8_SUMMARY.read_text(encoding="utf-8"))
    associations = _association_map(m7, m8)
    final_frame, cups = build_final_results(cup_records, associations)
    source_hash_before = _sha256(SOURCE_VIDEO)
    video = cv2.VideoCapture(str(SOURCE_VIDEO))
    if not video.isOpened():
        raise RuntimeError(f"Could not open source video: {SOURCE_VIDEO}")
    video.set(cv2.CAP_PROP_POS_FRAMES, final_frame)
    ok, frame = video.read()
    video.release()
    if not ok:
        raise RuntimeError(f"Could not decode source frame {final_frame}")
    # M8 states are informational only. They never supply cup geometry.
    m8_records = _load_jsonl(ROOT / "output/ball_identity_m8/ball_identity_tracking.jsonl")
    m8_final = next((r for r in reversed(m8_records) if r["frame_index"] == final_frame), None)
    ball_states = {t["ball_id"]: t["state"] for t in (m8_final or {}).get("tracks", [])}
    preview_path = OUT_DIR / "final_cup_review.jpg"
    if not cv2.imwrite(str(preview_path), _annotate(frame, final_frame, cups, ball_states)):
        raise RuntimeError("Could not write final review image")
    source_hash_after = _sha256(SOURCE_VIDEO)
    elapsed = time.perf_counter() - started
    results_path = OUT_DIR / "final_cup_results.json"
    results = {
        "schema_version": 1,
        "application": "THIMBLE AI",
        "milestone": "9 - final cup identification",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_video": str(SOURCE_VIDEO),
        "final_frame_index": final_frame,
        "final_timestamp_seconds": next((c["evidence"]["timestamp_seconds"] for c in cups if c["result_status"] == "CONFIRMED"), None),
        "identity_sources": {
            "permanent_cup_records": str(CUP_TRACKING),
            "initial_ball_associations": str(M7_ASSOCIATIONS),
            "ball_identity_summary": str(M8_SUMMARY),
        },
        "ball_to_original_cup_associations": [
            {"ball_id": item["ball_id"], "cup_id": cup_id, "source": "M7 confirmed association cross-checked with M8"}
            for cup_id, items in sorted(associations.items()) for item in items
        ],
        "results": cups,
        "ball_visibility_at_final_frame": {
            "states": ball_states,
            "visible_ball_coordinates_reported": False,
            "interpretation": "Cup position comes from confirmed cup tracking. Ball visibility state is separate; hidden balls are not positioned from inference.",
        },
        "source_video_sha256_before": source_hash_before,
        "source_video_sha256_after": source_hash_after,
        "source_video_unchanged": source_hash_before == source_hash_after,
        "review_image": str(preview_path),
    }
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    statuses = {state: sum(c["result_status"] == state for c in cups) for state in ("CONFIRMED", "UNCERTAIN", "UNAVAILABLE")}
    summary = {
        "application": "THIMBLE AI",
        "milestone": "9 - final cup identification",
        "source_video": str(SOURCE_VIDEO),
        "final_frame_index": final_frame,
        "final_timestamp_seconds": results["final_timestamp_seconds"],
        "result_counts": statuses,
        "confirmed_cup_ids": [c["cup_id"] for c in cups if c["result_status"] == "CONFIRMED"],
        "uncertain_cup_ids": [c["cup_id"] for c in cups if c["result_status"] == "UNCERTAIN"],
        "unavailable_cup_ids": [c["cup_id"] for c in cups if c["result_status"] == "UNAVAILABLE"],
        "ball_to_cup_associations_preserved": results["ball_to_original_cup_associations"],
        "ball_positions_inferred": False,
        "runtime_seconds": round(elapsed, 6),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "source_video_unchanged": results["source_video_unchanged"],
        "results_file": str(results_path),
        "review_image": str(preview_path),
    }
    (OUT_DIR / "final_analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_analysis(), indent=2))
