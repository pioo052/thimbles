"""Milestone 10 evidence synthesis across existing THIMBLE AI outputs."""

from __future__ import annotations

import json
import resource
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "cup_tracking_jsonl": ROOT / "output/cup_tracking/run_m4/tracking.jsonl",
    "cup_tracking_summary": ROOT / "output/cup_tracking/run_m4/tracking_summary.json",
    "ball_detection_jsonl": ROOT / "output/ball_detection/ball_detections.jsonl",
    "ball_detection_summary": ROOT / "output/ball_detection/ball_detection_summary.json",
    "initial_associations": ROOT / "output/ball_detection/initial_ball_associations.json",
    "ball_identity_jsonl": ROOT / "output/ball_identity_m8/ball_identity_tracking.jsonl",
    "ball_identity_summary": ROOT / "output/ball_identity_m8/ball_identity_summary.json",
    "final_cup_results": ROOT / "output/final_analysis/final_cup_results.json",
}
OUT_DIR = ROOT / "output/analysis"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _source(path: Path, frames: list[int] | None = None, timestamps: list[float] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"record": str(path)}
    if frames is not None:
        result["frame_indices"] = frames
    if timestamps is not None:
        result["timestamps_seconds"] = timestamps
    return result


def _m7_evidence_by_cup(m7: dict[str, Any]) -> dict[str, dict[str, Any]]:
    accepted: dict[str, list[dict[str, Any]]] = {}
    for row in m7.get("accepted_associations", []):
        cup_id = row.get("cup_id")
        if row.get("association_status") == "CONFIRMED" and cup_id:
            accepted.setdefault(str(cup_id), []).append(row)
    events = {str(e.get("association_event_id")): e for e in m7.get("association_events", [])}
    events_by_cup: dict[str, list[dict[str, Any]]] = {}
    for event in events.values():
        if event.get("cup_id"):
            events_by_cup.setdefault(str(event["cup_id"]), []).append(event)
    result = {}
    for cup_id, rows in accepted.items():
        frames = sorted({int(row["source_frame_index"]) for row in rows if row.get("source_frame_index") is not None})
        timestamps = sorted({float(row["timestamp_seconds"]) for row in rows if row.get("timestamp_seconds") is not None})
        # The M7 frame-level accepted rows do not carry event IDs; events are
        # separately indexed by cup in the M7 event table.
        event_rows = events_by_cup.get(cup_id, [])
        event_ids = sorted(str(event["association_event_id"]) for event in event_rows if event.get("association_event_id"))
        result[cup_id] = {
            "confirmed": bool(rows),
            "confirmed_detection_count": len(rows),
            "evidence_frames": frames,
            "evidence_timestamps_seconds": timestamps,
            "event_ids": event_ids,
            "events": event_rows,
            "source": str(INPUTS["initial_associations"]),
        }
    return result


def _final_ball_records(records: list[dict[str, Any]], ball_ids: set[str]) -> tuple[int | None, float | None, dict[str, dict[str, Any]]]:
    if not records:
        return None, None, {}
    final_frame = max(int(row.get("frame_index", -1)) for row in records)
    final_record = next((row for row in reversed(records) if int(row.get("frame_index", -1)) == final_frame), {})
    by_ball = {str(t.get("ball_id")): t for t in final_record.get("tracks", []) if t.get("ball_id")}
    return final_frame, final_record.get("timestamp_seconds"), {ball_id: by_ball[ball_id] for ball_id in ball_ids if ball_id in by_ball}


def build_analysis_report(
    *,
    cup_summary: dict[str, Any],
    m6_records: list[dict[str, Any]],
    m6_summary: dict[str, Any],
    m7: dict[str, Any],
    m8_summary: dict[str, Any],
    m8_records: list[dict[str, Any]],
    m9: dict[str, Any],
    input_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Build evidence-linked decisions without inferring hidden ball positions."""
    paths = input_paths or INPUTS
    m7_by_cup = _m7_evidence_by_cup(m7)
    m8_tracks = m8_summary.get("ball_tracks") or []
    m8_by_id = {str(track.get("ball_id")): track for track in m8_tracks if track.get("ball_id")}
    final_m8_frame, final_m8_timestamp, final_states = _final_ball_records(m8_records, set(m8_by_id))
    final_cups = {str(row.get("cup_id")): row for row in m9.get("results", []) if row.get("cup_id")}

    # M6 is only a visible-count observation window. Do not treat it as a game total.
    hist: Counter[str] = Counter()
    m6_states: Counter[str] = Counter()
    max_visible: int | None = None
    visible_records = 0
    uncertain_candidates = 0
    for row in m6_records:
        state = str(row.get("frame_state", "UNKNOWN"))
        m6_states[state] += 1
        if state in {"VISIBLE", "NOT_VISIBLE"} and isinstance(row.get("visible_sphere_count"), int):
            count = int(row["visible_sphere_count"])
            hist[str(count)] += 1
            max_visible = count if max_visible is None else max(max_visible, count)
        for detection in row.get("detections", []):
            if detection.get("state") == "VISIBLE":
                visible_records += 1
            elif detection.get("state") == "UNCERTAIN":
                uncertain_candidates += 1

    cup_results = m9.get("results", [])
    final_cup_frame = m9.get("final_frame_index")
    cup_tracking_frame_range = cup_summary.get("processed_frame_range")
    m7_events = {str(event.get("association_event_id")): event for event in m7.get("association_events", [])}
    ball_results: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for ball_id, track in m8_by_id.items():
        cup_id = track.get("initial_cup_id")
        cup_id = str(cup_id) if cup_id is not None else None
        m7_evidence = m7_by_cup.get(cup_id or "")
        event_id = track.get("association_event_id")
        event_match = bool(event_id and event_id in m7_events and m7_events[event_id].get("cup_id") == cup_id
                           and m7_evidence and event_id in m7_evidence.get("event_ids", []))
        association_status = "CONFIRMED" if m7_evidence and event_match else "UNCERTAIN" if m7_evidence or event_id else "UNKNOWN"
        if m7_evidence and not event_match:
            conflicts.append({"ball_id": ball_id, "m8_cup_id": cup_id, "m8_event_id": event_id,
                              "reason": "M8 event does not match a confirmed M7 event for the same cup"})
        if not m7_evidence:
            conflicts.append({"ball_id": ball_id, "m8_cup_id": cup_id, "m8_event_id": event_id,
                              "reason": "no confirmed M7 association evidence for M8 original cup"})

        cup_result = final_cups.get(cup_id or "")
        if association_status != "CONFIRMED":
            final_cup_status = "UNKNOWN" if cup_result is None else "UNCERTAIN"
            final_position = None
            final_cup_reason = "withheld because the original ball-to-cup association is not corroborated by matching M7 and M8 evidence"
        elif cup_result is None or cup_result.get("result_status") in {"UNAVAILABLE", "UNKNOWN"}:
            final_cup_status, final_position = "UNKNOWN", None
            final_cup_reason = "no final cup result is available for the confirmed original cup identity"
        elif cup_result.get("result_status") != "CONFIRMED" or not cup_result.get("screen_position"):
            final_cup_status, final_position = "UNCERTAIN", None
            final_cup_reason = "M9 does not contain a confirmed final screen position for this cup"
        else:
            final_cup_status = "CONFIRMED"
            final_position = cup_result["screen_position"]
            final_cup_reason = "accepted from the confirmed M9 final-frame record for the original associated cup ID"

        current_track = final_states.get(ball_id)
        if current_track is None:
            visibility = {"state": "UNKNOWN", "current_position_observed": False, "position": None,
                          "reason": "no M8 state record exists at the last processed M8 frame"}
        else:
            state = str(current_track.get("state", "UNKNOWN")).upper()
            visibility = {
                "state": state if state in {"VISIBLE", "OCCLUDED", "UNCERTAIN", "LOST"} else "UNKNOWN",
                "current_position_observed": bool(current_track.get("current_position_observed", False)),
                "position": current_track.get("current_observation") if current_track.get("current_position_observed") else None,
                "reason": current_track.get("decision_reason"),
                "evidence": current_track.get("decision_evidence"),
                "frame_index": final_m8_frame,
                "timestamp_seconds": final_m8_timestamp,
                "source": str(paths["ball_identity_jsonl"]),
            }
        ball_status = "CONFIRMED" if association_status == "CONFIRMED" and final_cup_status == "CONFIRMED" else (
            "UNKNOWN" if association_status == "UNKNOWN" or final_cup_status == "UNKNOWN" else "UNCERTAIN")
        ball_results.append({
            "ball_identity": {
                "ball_id": ball_id,
                "status": "CONFIRMED",
                "evidence": {
                    "first_supported_frame": track.get("first_supported_frame"),
                    "association_frame_range": track.get("source_frame_range_of_initial_visible_association"),
                    "evidence_frame_count": track.get("association_evidence_frames"),
                    "source": str(paths["ball_identity_summary"]),
                },
            },
            "original_cup_association": {
                "cup_id": cup_id,
                "status": association_status,
                "association_event_id": event_id,
                "m7_evidence": m7_evidence,
                "m8_evidence": {"source": str(paths["ball_identity_summary"]), "track": track},
                "decision": "accepted: matching confirmed M7 event and M8 persistent track" if association_status == "CONFIRMED" else "withheld: cross-milestone association evidence is incomplete or conflicting",
            },
            "final_associated_cup": {
                "cup_id": cup_id,
                "status": final_cup_status,
                "screen_position": final_position,
                "evidence": cup_result,
                "source": str(paths["final_cup_results"]),
                "decision": final_cup_reason,
            },
            "ball_visibility": visibility,
            "result_status": ball_status,
            "result_reason": "cup result describes the final position of the associated cup; ball visibility remains a separate state and no hidden ball position is inferred.",
        })

    unresolved_m6 = list(m6_summary.get("unresolved_frames", []))
    m8_unresolved = m8_summary.get("unresolved_identity_intervals", [])
    unresolved_count = len(m8_unresolved) if isinstance(m8_unresolved, list) else m8_summary.get("unresolved_interval_count")
    final_cup_counts = Counter(row.get("result_status", "UNKNOWN") for row in cup_results)
    if conflicts or unresolved_m6 or unresolved_count or any(row["result_status"] != "CONFIRMED" for row in ball_results):
        overall_status = "UNCERTAIN"
        overall_reason = "one or more detection, identity, or tracking intervals remain unresolved; confirmed final cup positions are reported separately"
    elif not ball_results:
        overall_status = "UNKNOWN"
        overall_reason = "no persistent ball identities are available in the supplied M8 records"
    else:
        overall_status = "CONFIRMED"
        overall_reason = "all available cross-milestone associations and final cup positions are confirmed"

    metadata = m8_summary.get("source_video", {})
    observed_counts = {
        "visible_sphere_count_histogram_in_m6_window": dict(sorted(hist.items(), key=lambda item: int(item[0]))),
        "maximum_visible_spheres_in_a_resolved_m6_frame": max_visible,
        "visible_detection_records_in_m6_window": visible_records,
        "uncertain_detection_candidates_in_m6_window": uncertain_candidates,
        "m6_frame_state_counts": dict(m6_states),
        "total_game_sphere_count": None,
        "persistent_ball_identity_count_from_m8": len(m8_by_id),
        "explanation": "M6 counts visible spheres only within its processed reveal window. Hidden or unobserved spheres are not counted; total game sphere count remains unknown.",
    }
    processing_stats = {
        "analysis_elapsed_seconds": None,
        "analysis_peak_rss_kib": None,
        "source_stage_metrics": {
            "cup_tracking": {key: cup_summary.get(key) for key in (
                "frames_processed", "processing_fps", "elapsed_seconds", "peak_rss_kib",
                "confirmed_track_frames", "uncertain_track_frames")},
            "ball_detection": m6_summary.get("performance"),
            "ball_identity": m8_summary.get("performance"),
        },
        "m8_unresolved_interval_count": unresolved_count,
        "m6_unresolved_frame_count": len(unresolved_m6),
    }
    return {
        "schema_version": 1,
        "application": "THIMBLE AI",
        "milestone": "10 - analysis and decision engine",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "overall_analysis_status": overall_status,
        "overall_status_reason": overall_reason,
        "game_video_metadata": {
            "path": metadata.get("path", m9.get("source_video")),
            "width": metadata.get("width"), "height": metadata.get("height"),
            "fps": metadata.get("fps"), "frame_count": metadata.get("frame_count"),
            "analysis_frame_range": m8_summary.get("frame_range"),
            "final_frame_index": final_cup_frame,
            "final_timestamp_seconds": m9.get("final_timestamp_seconds"),
        },
        "sphere_observations": observed_counts,
        "persistent_ball_results": ball_results,
        "cup_results": cup_results,
        "uncertain_and_unavailable_results": {
            "association_conflicts": conflicts,
            "m6_unresolved_detection_frames": unresolved_m6,
            "m8_unresolved_identity_intervals": m8_unresolved,
            "final_cup_result_counts": dict(final_cup_counts),
        },
        "evidence_sources": {name: str(path) for name, path in paths.items()},
        "processing_statistics": processing_stats,
        "limitations": [
            "M6 ball detection covers only its recorded initial reveal window and does not establish the total sphere count for the game.",
            "A hidden ball has no observed current position in this report.",
            "Final cup screen positions are cup-track results; they are not direct visual confirmation that a ball is inside a cup.",
            "Relative tracker confidence values retain their original meaning and are not probabilities.",
        ],
    }


def _draw_review(base: Any, report: dict[str, Any]) -> Any:
    image = base.copy()
    status = report["overall_analysis_status"]
    color = (0, 165, 255) if status == "UNCERTAIN" else (0, 255, 0) if status == "CONFIRMED" else (0, 0, 255)
    cv2.rectangle(image, (5, 5), (image.shape[1] - 5, 58), (18, 18, 18), -1)
    cv2.putText(image, f"ANALYSIS: {status}  |  {len(report['persistent_ball_results'])} persistent balls",
                (13, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    states = [f"{row['ball_identity']['ball_id']}: {row['ball_visibility']['state']}"
              for row in report["persistent_ball_results"]]
    text = "BALL VISIBILITY: " + (" | ".join(states) if states else "UNKNOWN")
    cv2.putText(image, text[:92], (13, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 240), 1, cv2.LINE_AA)
    return image


def run_analysis() -> dict[str, Any]:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inputs = {name: path for name, path in INPUTS.items()}
    report = build_analysis_report(
        cup_summary=_read_json(inputs["cup_tracking_summary"]),
        m6_records=_read_jsonl(inputs["ball_detection_jsonl"]),
        m6_summary=_read_json(inputs["ball_detection_summary"]),
        m7=_read_json(inputs["initial_associations"]),
        m8_summary=_read_json(inputs["ball_identity_summary"]),
        m8_records=_read_jsonl(inputs["ball_identity_jsonl"]),
        m9=_read_json(inputs["final_cup_results"]),
        input_paths=inputs,
    )
    elapsed = time.perf_counter() - started
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["processing_statistics"]["analysis_elapsed_seconds"] = round(elapsed, 6)
    report["processing_statistics"]["analysis_peak_rss_kib"] = peak_rss
    report_path = OUT_DIR / "analysis_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    preview_path = OUT_DIR / "analysis_review.jpg"
    m9_image = Path(str(_read_json(inputs["final_cup_results"]).get("review_image", "")))
    if not m9_image.is_file():
        raise RuntimeError("Milestone 9 review image is unavailable")
    image = cv2.imread(str(m9_image))
    if image is None or not cv2.imwrite(str(preview_path), _draw_review(image, report)):
        raise RuntimeError("Could not create the Milestone 10 review image")
    summary = {
        "application": "THIMBLE AI",
        "milestone": "10 - analysis and decision engine",
        "overall_analysis_status": report["overall_analysis_status"],
        "overall_status_reason": report["overall_status_reason"],
        "persistent_ball_count": len(report["persistent_ball_results"]),
        "observed_visible_sphere_count_max": report["sphere_observations"]["maximum_visible_spheres_in_a_resolved_m6_frame"],
        "total_game_sphere_count": None,
        "final_cup_counts": report["uncertain_and_unavailable_results"]["final_cup_result_counts"],
        "association_conflict_count": len(report["uncertain_and_unavailable_results"]["association_conflicts"]),
        "analysis_elapsed_seconds": report["processing_statistics"]["analysis_elapsed_seconds"],
        "analysis_peak_rss_kib": peak_rss,
        "report_file": str(report_path),
        "review_image": str(preview_path),
    }
    (OUT_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_analysis(), indent=2))
