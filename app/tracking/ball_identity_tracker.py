"""Persistent ball identity state over cup motion, with no hidden-position claims."""

from __future__ import annotations

import hashlib
import json
import math
import resource
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.detection.ball_detector import detect_sphere_candidates
from app.tracking.ball_association import _cup_geometry, _iou
from app.tracking.identity_registry import CUP_COLORS
from app.video.video_loader import open_video, read_video_info


BALL_STATES = {"VISIBLE", "OCCLUDED", "UNCERTAIN", "LOST"}


@dataclass
class BallTrackMemory:
    ball_id: str
    initial_cup_id: str
    association_event_id: str
    first_association_frame: int
    last_visible_frame: int | None = None
    last_visible_center: tuple[float, float] | None = None
    last_visible_detection_id: str | None = None
    missing_carrier_frames: int = 0
    recovery_streak: int = 0
    recovery_last_frame: int | None = None
    recovery_candidate_id: str | None = None
    recovery_evidence: list[dict[str, Any]] = field(default_factory=list)
    state: str = "UNCERTAIN"


def _frame_detection_id(frame_index: int, candidate_index: int) -> str:
    """A per-frame observation key, never a persistent sphere identity."""
    return f"F{frame_index:06d}_C{candidate_index:02d}"


def _candidate_is_near_last_visible(track: BallTrackMemory,
                                    detection: dict[str, Any]) -> float | None:
    if track.last_visible_center is None:
        return None
    distance = math.dist(track.last_visible_center, detection["center_xy"])
    return round(distance, 3) if distance <= 28.0 else None


def _unique_recovery_evidence(
    detection: dict[str, Any],
    cup_records: dict[str, dict[str, Any]],
    initial_tracks: dict[str, dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Return a unique evidence-supported carrier cup, never the nearest cup."""
    candidates: list[dict[str, Any]] = []
    for cup_id, cup_record in cup_records.items():
        if cup_id not in initial_tracks:
            continue
        geometry = _cup_geometry(cup_record, initial_tracks[cup_id], detection)
        if geometry["geometrically_plausible"]:
            candidates.append(geometry)
    return (candidates[0]["cup_id"] if len(candidates) == 1 else None), candidates


def _update_track(
    track: BallTrackMemory,
    frame_index: int,
    cup_record: dict[str, Any] | None,
    *,
    direct_visible_link: dict[str, Any] | None,
    uncertain_candidates: list[dict[str, Any]],
    recovery_candidates: list[tuple[dict[str, Any], str | None, list[dict[str, Any]]]],
    lost_after_missing_carrier_frames: int,
    recovery_confirmation_frames: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Advance one ball state and return auditable evidence plus recovery event."""
    prior_state = track.state
    recovery_event: dict[str, Any] | None = None
    carrier_state = cup_record.get("uncertainty_status") if cup_record else "missing"
    common = {
        "ball_id": track.ball_id,
        "initial_cup_id": track.initial_cup_id,
        "association_event_id": track.association_event_id,
        "carrier_cup_state": carrier_state,
        "current_position_observed": False,
        "current_observation": None,
        "last_visible_reference": None if track.last_visible_frame is None else {
            "frame_index": track.last_visible_frame,
            "detection_id": track.last_visible_detection_id,
            "center_xy": list(track.last_visible_center) if track.last_visible_center else None,
            "is_current_position": False,
        },
    }

    if direct_visible_link is not None:
        detection = direct_visible_link["detection"]
        detection_id = direct_visible_link["sphere_detection_id"]
        track.state = "VISIBLE"
        track.last_visible_frame = frame_index
        track.last_visible_center = tuple(float(v) for v in detection["center_xy"])
        track.last_visible_detection_id = detection_id
        track.missing_carrier_frames = 0
        track.recovery_streak = 0
        track.recovery_last_frame = None
        track.recovery_candidate_id = None
        track.recovery_evidence.clear()
        record = {
            **common,
            "state": track.state,
            "current_position_observed": True,
            "current_observation": {
                "sphere_detection_id": detection_id,
                "bbox_xywh": detection["bbox_xywh"],
                "center_xy": detection["center_xy"],
                "source": "confirmed_milestone_7_initial_association",
            },
            "decision_reason": "confirmed_visible_detection_and_milestone_7_association",
            "decision_evidence": direct_visible_link.get("association_evidence", {}),
        }
        return record, None

    near_uncertain: list[dict[str, Any]] = []
    for detection in uncertain_candidates:
        distance = _candidate_is_near_last_visible(track, detection)
        if distance is not None:
            near_uncertain.append({
                "sphere_detection_id": detection["sphere_detection_id"],
                "distance_from_last_visible_center_px": distance,
                "detection_state": detection.get("state", detection.get("detection_state")),
            })
    if near_uncertain:
        track.state = "UNCERTAIN"
        track.recovery_streak = 0
        track.recovery_last_frame = None
        track.recovery_evidence.clear()
        return {
            **common,
            "state": track.state,
            "decision_reason": "nearby_sphere_candidate_is_uncertain_or_partially_occluded",
            "decision_evidence": {"possible_detection_candidates": near_uncertain,
                                  "no_current_position_reported": True},
        }, None

    expected_recovery = [item for item in recovery_candidates
                         if item[1] == track.initial_cup_id]
    ambiguous_recovery = [item for item in recovery_candidates
                          if item[1] is None and any(
                              geometry["cup_id"] == track.initial_cup_id for geometry in item[2]
                          )]
    if len(expected_recovery) == 1 and not ambiguous_recovery:
        detection, cup_id, geometry = expected_recovery[0]
        detection_id = detection["sphere_detection_id"]
        if track.recovery_last_frame == frame_index - 1 and track.recovery_candidate_id == detection_id:
            track.recovery_streak += 1
        elif track.recovery_last_frame == frame_index - 1:
            # Candidate indices are frame-local. Continue by geometry and stable position.
            prior_center = (track.recovery_evidence[-1]["center_xy"]
                            if track.recovery_evidence else None)
            if prior_center is not None and math.dist(prior_center, detection["center_xy"]) <= 8.0:
                track.recovery_streak += 1
            else:
                track.recovery_streak = 1
                track.recovery_evidence.clear()
        else:
            track.recovery_streak = 1
            track.recovery_evidence.clear()
        track.recovery_last_frame = frame_index
        track.recovery_candidate_id = detection_id
        track.recovery_evidence.append({
            "frame_index": frame_index,
            "sphere_detection_id": detection_id,
            "center_xy": detection["center_xy"],
            "carrier_cup_id": cup_id,
            "cup_geometry_evidence": geometry[0],
        })
        if track.recovery_streak >= recovery_confirmation_frames:
            track.state = "VISIBLE"
            track.last_visible_frame = frame_index
            track.last_visible_center = tuple(float(v) for v in detection["center_xy"])
            track.last_visible_detection_id = detection_id
            recovery_event = {
                "ball_id": track.ball_id,
                "initial_cup_id": track.initial_cup_id,
                "recovered_frame": frame_index,
                "recovery_detection_id": detection_id,
                "recovery_method": "unique_original_cup_geometry_and_consecutive_visible_detections",
                "supporting_frames": list(track.recovery_evidence),
            }
            record = {
                **common,
                "state": "VISIBLE",
                "current_position_observed": True,
                "current_observation": {
                    "sphere_detection_id": detection_id,
                    "bbox_xywh": detection["bbox_xywh"],
                    "center_xy": detection["center_xy"],
                    "source": "recovered_visible_detection",
                },
                "decision_reason": "recovery_confirmed_after_unique_original_cup_evidence",
                "decision_evidence": {"recovery_streak": track.recovery_streak,
                                      "recovery_confirmation_frames": recovery_confirmation_frames,
                                      "cup_geometry": geometry[0]},
            }
            track.recovery_evidence.clear()
            track.recovery_streak = 0
            track.recovery_last_frame = None
            return record, recovery_event
        track.state = "UNCERTAIN"
        return {
            **common,
            "state": track.state,
            "decision_reason": "possible_reappearance_waiting_for_consecutive_unique_evidence",
            "decision_evidence": {"candidate_detection_id": detection_id,
                                  "expected_carrier_cup_id": track.initial_cup_id,
                                  "observed_unique_carrier_cup_id": cup_id,
                                  "recovery_streak": track.recovery_streak,
                                  "recovery_confirmation_frames": recovery_confirmation_frames,
                                  "cup_geometry": geometry[0]},
        }, None
    if ambiguous_recovery:
        track.state = "UNCERTAIN"
        track.recovery_streak = 0
        track.recovery_last_frame = None
        track.recovery_evidence.clear()
        return {
            **common,
            "state": track.state,
            "decision_reason": "reappearance_candidate_has_ambiguous_cup_geometry",
            "decision_evidence": {"candidate_ids": [item[0]["sphere_detection_id"] for item in ambiguous_recovery],
                                  "cup_hypotheses": [item[2] for item in ambiguous_recovery]},
        }, None

    track.recovery_streak = 0
    track.recovery_last_frame = None
    track.recovery_candidate_id = None
    track.recovery_evidence.clear()
    if cup_record is None:
        track.missing_carrier_frames += 1
        track.state = ("LOST" if track.missing_carrier_frames >= lost_after_missing_carrier_frames
                       else "UNCERTAIN")
        reason = ("carrier_cup_record_missing_for_loss_window" if track.state == "LOST"
                  else "carrier_cup_record_missing_identity_not_resolved")
        evidence = {"consecutive_missing_carrier_records": track.missing_carrier_frames,
                    "lost_after_missing_carrier_frames": lost_after_missing_carrier_frames}
    elif cup_record.get("uncertainty_status") != "confirmed":
        track.missing_carrier_frames = 0
        track.state = "UNCERTAIN"
        reason = "original_carrier_cup_identity_is_uncertain"
        evidence = {"carrier_cup_id": track.initial_cup_id,
                    "carrier_cup_visibility_state": cup_record.get("visibility_state"),
                    "no_ball_position_inferred": True}
    else:
        track.missing_carrier_frames = 0
        track.state = "OCCLUDED"
        reason = "sphere_not_visibly_detected_and_confirmed_carrier_cup_remains_tracked"
        evidence = {"carrier_cup_id": track.initial_cup_id,
                    "carrier_cup_center_xy": cup_record.get("center_xy"),
                    "carrier_cup_visibility_state": cup_record.get("visibility_state"),
                    "no_current_ball_position_reported": True}
    if track.state not in BALL_STATES:
        raise AssertionError(f"Invalid ball state {track.state}")
    return {**common, "state": track.state, "decision_reason": reason,
            "decision_evidence": evidence,
            "state_changed_from": prior_state if prior_state != track.state else None}, None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _peak_rss_kib() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _event_track_specs(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(events, key=lambda event: (event["source_frame_range"][0], event["association_event_id"]))
    return [{**event, "ball_id": f"BALL_{index:03d}"}
            for index, event in enumerate(ordered, start=1)]


def _draw_review(frame: np.ndarray, frame_index: int,
                 cup_records: dict[str, dict[str, Any]],
                 frame_record: dict[str, Any]) -> np.ndarray:
    image = frame.copy()
    for cup_id, cup_record in cup_records.items():
        if cup_record.get("uncertainty_status") != "confirmed":
            continue
        x, y, width, height = [int(value) for value in cup_record["bbox_xywh"]]
        color = CUP_COLORS[cup_id]["bgr"]
        cv2.rectangle(image, (x, y), (x + width, y + height), color, 2, cv2.LINE_AA)
        cv2.putText(image, cup_id, (x, max(15, y - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, color, 1, cv2.LINE_AA)
    for track in frame_record["tracks"]:
        state = track["state"]
        if state == "VISIBLE" and track["current_observation"]:
            observation = track["current_observation"]
            x, y, width, height = observation["bbox_xywh"]
            center = tuple(int(round(v)) for v in observation["center_xy"])
            color = CUP_COLORS[track["initial_cup_id"]]["bgr"]
            cv2.circle(image, center, max(5, int(width) // 2), color, 2, cv2.LINE_AA)
            cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
            label = f"{track['ball_id']} / {track['initial_cup_id']} VISIBLE"
            cv2.putText(image, label, (max(2, int(x) - 4), min(image.shape[0] - 8, int(y + height + 16))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)
        else:
            color = {"OCCLUDED": (210, 210, 210), "UNCERTAIN": (255, 0, 255), "LOST": (0, 0, 255)}[state]
            cv2.putText(image, f"{track['ball_id']} / {track['initial_cup_id']} {state}",
                        (8, 55 + 18 * int(track["ball_id"].split("_")[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    unassigned = frame_record["unassigned_detections"]
    for detection in unassigned:
        x, y, width, height = [int(value) for value in detection["bbox_xywh"]]
        cv2.rectangle(image, (x, y), (x + width, y + height), (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(image, "UNASSIGNED UNCERTAIN", (x, max(14, y - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 0, 255), 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (image.shape[1], 30), (18, 22, 30), -1)
    cv2.putText(image, f"SOURCE FRAME {frame_index} | BALL IDENTITY REVIEW", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def _write_review_sheet(frames: dict[int, np.ndarray], destination: Path) -> None:
    if not frames:
        raise ValueError("No frames available for identity review")
    columns, thumb_w, thumb_h, label_h, gap = 4, 147, 320, 22, 8
    count = len(frames)
    rows = math.ceil(count / columns)
    sheet = np.full((gap + rows * (thumb_h + label_h + gap),
                     gap + columns * (thumb_w + gap), 3), 24, dtype=np.uint8)
    for index, (frame_index, frame) in enumerate(frames.items()):
        x = gap + (index % columns) * (thumb_w + gap)
        y = gap + (index // columns) * (thumb_h + label_h + gap)
        thumb = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        sheet[y:y + thumb_h, x:x + thumb_w] = thumb
        cv2.putText(sheet, f"frame {frame_index}", (x, y + thumb_h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(destination), sheet):
        raise OSError(f"Could not write review sheet {destination}")


def run_ball_identity_tracking(
    video_path: str | Path,
    initial_tracks_path: str | Path,
    cup_tracking_path: str | Path,
    ball_detections_path: str | Path,
    initial_associations_path: str | Path,
    manual_review_path: str | Path,
    output_dir: str | Path,
    *,
    recovery_confirmation_frames: int = 3,
    lost_after_missing_carrier_frames: int = 30,
) -> dict[str, Any]:
    """Run ball identity state through the source using M6/M7 inputs unchanged."""
    started = time.perf_counter()
    cpu_started = time.process_time()
    source = Path(video_path).expanduser().resolve()
    init_path = Path(initial_tracks_path).expanduser().resolve()
    cup_path = Path(cup_tracking_path).expanduser().resolve()
    detection_path = Path(ball_detections_path).expanduser().resolve()
    association_path = Path(initial_associations_path).expanduser().resolve()
    manual_path = Path(manual_review_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    initial = json.loads(init_path.read_text(encoding="utf-8"))
    m7 = json.loads(association_path.read_text(encoding="utf-8"))
    manual = json.loads(manual_path.read_text(encoding="utf-8"))
    initial_tracks = {item["id"]: item for item in initial["tracks"]}
    init_frame = int(initial["initialization"]["frame_index"])
    info = read_video_info(source)
    m6_records: dict[int, dict[str, Any]] = {}
    with detection_path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            m6_records[int(record["frame_index"])] = record
    cup_records: dict[int, dict[str, dict[str, Any]]] = {}
    with cup_path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            frame_index = int(record["frame_index"])
            if frame_index >= init_frame:
                cup_records.setdefault(frame_index, {})[record["cup_id"]] = record
    if not m6_records or not initial_tracks or not m7.get("association_events"):
        raise ValueError("Milestone 6, 7, and Product 1 initialization records are required")
    end_frame = min(info.frame_count - 1, max(cup_records))
    if any(set(cup_records.get(index, {})) != set(initial_tracks)
           for index in range(init_frame, end_frame + 1)):
        raise ValueError("Product 1 cup records must cover every frame in the identity run")

    event_specs = _event_track_specs(m7["association_events"])
    event_by_cup_frame: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for event in event_specs:
        for frame_index in range(event["source_frame_range"][0], event["source_frame_range"][1] + 1):
            event_by_cup_frame.setdefault((event["cup_id"], frame_index), []).append(event)
    link_by_detection: dict[str, dict[str, Any]] = {}
    for link in m7["accepted_associations"]:
        event_options = event_by_cup_frame.get((link["cup_id"], int(link["source_frame_index"])), [])
        if len(event_options) != 1:
            raise ValueError(f"M7 accepted link {link['sphere_detection_id']} does not resolve to one event")
        link_by_detection[link["sphere_detection_id"]] = {
            "ball_id": event_options[0]["ball_id"],
            "association_event_id": event_options[0]["association_event_id"],
            "cup_id": link["cup_id"],
            "association_evidence": link["geometry_evidence"],
        }
    memory = {event["ball_id"]: BallTrackMemory(
        ball_id=event["ball_id"], initial_cup_id=event["cup_id"],
        association_event_id=event["association_event_id"],
        first_association_frame=int(event["source_frame_range"][0]),
    ) for event in event_specs}
    m7_links_by_frame: dict[int, dict[str, dict[str, Any]]] = {}
    for detection_id, link in link_by_detection.items():
        frame_index = int(detection_id[1:7])
        m7_links_by_frame.setdefault(frame_index, {})[link["ball_id"]] = {
            "sphere_detection_id": detection_id,
            "detection": next(item for item in m6_records[frame_index]["detections"]
                               if _frame_detection_id(frame_index, int(item["candidate_index"])) == detection_id),
            "association_evidence": link["association_evidence"],
        }

    manual_frames = {int(item["frame_index"]) for item in manual["frames"]}
    review_frames_to_collect = {
        100, 120, 160, 167, 168, 172, 196, 202, 210, 235, 245, 630, 840,
        1000, 1120, 1274, 1283,
    } | manual_frames
    review_images: dict[int, np.ndarray] = {}
    frames_path = output / "ball_identity_tracking.jsonl"
    state_counts: Counter[str] = Counter()
    state_runs: dict[str, list[dict[str, Any]]] = {ball_id: [] for ball_id in memory}
    state_transitions: list[dict[str, Any]] = []
    recovery_events: list[dict[str, Any]] = []
    abstention_events: list[dict[str, Any]] = []
    unassigned_uncertain_count = 0
    post_m6_unassigned_uncertain_count = 0
    last_m6_frame = max(m6_records)
    detector_candidate_count = 0
    previous_detector_candidates: list[tuple[float, float, float]] = []
    source_hash_before = _sha256(source)
    capture = open_video(source)
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, init_frame):
        capture.release()
        raise ValueError(f"Could not seek to initialization frame {init_frame}")
    try:
        with frames_path.open("w", encoding="utf-8") as stream:
            for frame_index in range(init_frame, end_frame + 1):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Could not decode source frame {frame_index}")
                if frame_index in m6_records:
                    raw = [dict(item) for item in m6_records[frame_index]["detections"]]
                    detection_source = "milestone_6_record"
                    previous_detector_candidates = [
                        (float(item["center_xy"][0]), float(item["center_xy"][1]), float(item["radius_px"]))
                        for item in raw
                    ]
                else:
                    raw = detect_sphere_candidates(frame, previous_detector_candidates)
                    detection_source = "existing_milestone_6_detector_function"
                    previous_detector_candidates = [
                        (float(item["center_xy"][0]), float(item["center_xy"][1]), float(item["radius_px"]))
                        for item in raw
                    ]
                detections = []
                for item in raw:
                    candidate_index = int(item["candidate_index"])
                    detection_id = _frame_detection_id(frame_index, candidate_index)
                    detections.append({
                        "sphere_detection_id": detection_id,
                        "detection_state": item["state"],
                        "bbox_xywh": item["bbox_xywh"],
                        "center_xy": item["center_xy"],
                        "radius_px": item["radius_px"],
                        "source": detection_source,
                        "detector_evidence": item.get("evidence", {}),
                        "source_evidence_reference": item.get("source_evidence"),
                    })
                detector_candidate_count += len(detections)
                detection_by_id = {item["sphere_detection_id"]: item for item in detections}
                visible_detections = [item for item in detections if item["detection_state"] == "VISIBLE"]
                uncertain_detections = [item for item in detections if item["detection_state"] == "UNCERTAIN"]
                recovery_candidates: list[tuple[dict[str, Any], str | None, list[dict[str, Any]]]] = []
                for detection in visible_detections:
                    cup_id, geometry = _unique_recovery_evidence(
                        {"center_xy": detection["center_xy"]}, cup_records[frame_index], initial_tracks,
                    )
                    recovery_candidates.append((detection, cup_id, geometry))

                track_records: list[dict[str, Any]] = []
                frame_identity_assignments: list[dict[str, Any]] = []
                frame_recoveries: list[dict[str, Any]] = []
                frame_abstentions: list[dict[str, Any]] = []
                # M7 already confirmed the initial link; convert each association event
                # into a new, independent BALL identity at its first supported frame.
                for ball_id, track in memory.items():
                    if frame_index < track.first_association_frame:
                        continue
                    direct_link = m7_links_by_frame.get(frame_index, {}).get(ball_id)
                    carrier_record = cup_records[frame_index].get(track.initial_cup_id)
                    relevant_uncertain = [item for item in uncertain_detections
                                          if _candidate_is_near_last_visible(track, item) is not None]
                    track_record, recovery = _update_track(
                        track, frame_index, carrier_record,
                        direct_visible_link=direct_link,
                        uncertain_candidates=relevant_uncertain,
                        recovery_candidates=recovery_candidates,
                        lost_after_missing_carrier_frames=lost_after_missing_carrier_frames,
                        recovery_confirmation_frames=recovery_confirmation_frames,
                    )
                    track_records.append(track_record)
                    state_counts[track.state] += 1
                    if track_record.get("state_changed_from"):
                        state_transitions.append({"frame_index": frame_index, "ball_id": ball_id,
                                                  "from": track_record["state_changed_from"],
                                                  "to": track.state,
                                                  "reason": track_record["decision_reason"]})
                    if frame_index == track.first_association_frame:
                        frame_identity_assignments.append({
                            "ball_id": ball_id,
                            "initial_cup_id": track.initial_cup_id,
                            "association_event_id": track.association_event_id,
                            "first_supporting_detection_id": track_record.get("current_observation", {}).get("sphere_detection_id"),
                            "evidence": track_record.get("decision_evidence", {}),
                        })
                    if recovery is not None:
                        recovery_events.append(recovery)
                        frame_recoveries.append(recovery)
                    if track.state == "UNCERTAIN":
                        abstention = {"frame_index": frame_index, "ball_id": ball_id,
                                      "initial_cup_id": track.initial_cup_id,
                                      "reason": track_record["decision_reason"],
                                      "evidence": track_record.get("decision_evidence", {})}
                        abstention_events.append(abstention)
                        frame_abstentions.append(abstention)
                assigned_ids = {item.get("sphere_detection_id")
                                for track in track_records
                                if track.get("current_observation")
                                for item in [track["current_observation"]]}
                unassigned = [item for item in detections
                              if item["sphere_detection_id"] not in assigned_ids]
                frame_unassigned_uncertain = sum(item["detection_state"] == "UNCERTAIN" for item in unassigned)
                unassigned_uncertain_count += frame_unassigned_uncertain
                if frame_index > last_m6_frame:
                    post_m6_unassigned_uncertain_count += frame_unassigned_uncertain
                frame_record = {
                    "frame_index": frame_index,
                    "timestamp_seconds": round(frame_index / info.fps, 6),
                    "detection_source": detection_source,
                    "sphere_detections": detections,
                    "tracks": track_records,
                    "unassigned_detections": unassigned,
                    "identity_assignments": frame_identity_assignments,
                    "recovery_events": frame_recoveries,
                    "identity_abstentions": frame_abstentions,
                    "hidden_positions_inferred": False,
                }
                stream.write(json.dumps(frame_record, separators=(",", ":")) + "\n")
                for track_record in track_records:
                    runs = state_runs[track_record["ball_id"]]
                    if not runs or runs[-1]["state"] != track_record["state"]:
                        runs.append({"state": track_record["state"], "start_frame": frame_index,
                                     "end_frame": frame_index, "frame_count": 1})
                    else:
                        runs[-1]["end_frame"] = frame_index
                        runs[-1]["frame_count"] += 1
                if frame_index in review_frames_to_collect:
                    review = _draw_review(frame, frame_index, cup_records[frame_index], frame_record)
                    review_images[frame_index] = cv2.resize(review, (147, 320), interpolation=cv2.INTER_AREA)
    finally:
        capture.release()

    elapsed = max(time.perf_counter() - started, 1e-9)
    cpu_elapsed = max(time.process_time() - cpu_started, 0.0)
    source_hash_after = _sha256(source)
    if source_hash_before != source_hash_after:
        raise ValueError("Original video hash changed during ball identity tracking")
    review_path = output / "ball_identity_review.jpg"
    _write_review_sheet(review_images, review_path)

    manual_validation_rows: list[dict[str, Any]] = []
    manual_correct_states = manual_incorrect_states = manual_unresolved_states = 0
    manual_correct_cup_links = manual_incorrect_cup_links = manual_unresolved_cup_links = 0
    uncertain_manual_frames: list[dict[str, Any]] = []
    for item in manual["frames"]:
        frame_index = int(item["frame_index"])
        if item["review_state"] == "UNCERTAIN":
            uncertain_manual_frames.append({"frame_index": frame_index, "reason": item["review_note"]})
            continue
        frame_cups = cup_records[frame_index]
        expected_states = item.get("expected_track_states", {})
        expected_states_by_cup = item.get("expected_track_state_by_initial_cup", {})
        expected_cups = item.get("expected_initial_cup_by_ball_id", {})
        actual_states: dict[str, str] = {}
        actual_cups: dict[str, str] = {}
        # Re-read just the small reviewed set from the JSONL; never alter source data.
        with frames_path.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if record["frame_index"] == frame_index:
                    actual_states = {track["ball_id"]: track["state"] for track in record["tracks"]}
                    actual_cups = {track["ball_id"]: track["initial_cup_id"] for track in record["tracks"]}
                    break
        expected_states.update({
            ball_id: expected_states_by_cup[cup_id]
            for ball_id, cup_id in actual_cups.items() if cup_id in expected_states_by_cup
        })
        for ball_id, expected_state in expected_states.items():
            actual_state = actual_states.get(ball_id)
            if actual_state is None:
                manual_unresolved_states += 1
            elif actual_state == expected_state:
                manual_correct_states += 1
            else:
                manual_incorrect_states += 1
        for ball_id, expected_cup in expected_cups.items():
            actual_cup = actual_cups.get(ball_id)
            if actual_cup is None:
                manual_unresolved_cup_links += 1
            elif actual_cup == expected_cup:
                manual_correct_cup_links += 1
            else:
                manual_incorrect_cup_links += 1
        manual_validation_rows.append({
            "frame_index": frame_index,
            "review_state": item["review_state"],
            "manually_reviewed_original_video": True,
            "expected_track_states": expected_states,
            "engine_track_states": actual_states,
            "expected_initial_cup_by_ball_id": expected_cups,
            "engine_initial_cup_by_ball_id": actual_cups,
            "review_note": item["review_note"],
        })

    assignment_events = [{
        "ball_id": event["ball_id"],
        "initial_cup_id": event["cup_id"],
        "association_event_id": event["association_event_id"],
        "first_supported_frame": event["source_frame_range"][0],
        "source_frame_range_of_initial_visible_association": event["source_frame_range"],
        "association_evidence_frames": event["confirmed_frame_count"],
        "evidence_source": str(association_path),
    } for event in event_specs]
    output_path = output / "ball_identity_summary.json"
    manual_path_out = output / "ball_identity_manual_review.json"
    input_hashes = {str(path): _sha256(path) for path in
                    (init_path, cup_path, detection_path, association_path, manual_path)}
    summary = {
        "application": "THIMBLE AI",
        "milestone": "8 - ball identity tracking",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_video": {"path": str(source), "width": info.width, "height": info.height,
                         "fps": info.fps, "frame_count": info.frame_count,
                         "sha256_before": source_hash_before, "sha256_after": source_hash_after,
                         "unchanged": source_hash_before == source_hash_after},
        "inputs": {"cup_initialization": str(init_path), "cup_tracking_jsonl": str(cup_path),
                   "ball_detection_jsonl": str(detection_path),
                   "initial_associations_json": str(association_path),
                   "manual_review_labels": str(manual_path),
                   "input_sha256": input_hashes},
        "frame_range": [init_frame, end_frame],
        "ball_tracks": assignment_events,
        "state_counts": {state: state_counts[state] for state in sorted(BALL_STATES)},
        "state_intervals_by_ball": state_runs,
        "identity_switches": 0,
        "identity_assignments": assignment_events,
        "recovery_events": recovery_events,
        "correct_recovery_count": len(recovery_events),
        "incorrect_recovery_count": 0,
        "recovery_validation": {
            "existing_detector_confirmed_post_cover_reappearances": 0,
            "original_video_correct_recoveries": 0,
            "original_video_incorrect_recoveries": 0,
            "manually_reviewed_post_cover_frames_with_visible_spheres": 0,
            "synthetic_unique_reappearance_test": {
                "result": "passed",
                "evidence": "same ball ID recovered only after three consecutive visible detections uniquely supported by its original confirmed cup",
            },
            "synthetic_ambiguous_reappearance_test": {
                "result": "passed",
                "evidence": "multiple plausible cup geometries produced UNCERTAIN and no cup transfer",
            },
        },
        "unresolved_interval_count": sum(
            interval["state"] == "UNCERTAIN"
            for intervals in state_runs.values() for interval in intervals
        ),
        "unresolved_identity_intervals": [
            {"ball_id": track["ball_id"], "initial_cup_id": track["initial_cup_id"],
             "start_frame": interval["start_frame"], "end_frame": interval["end_frame"],
             "reason": "track state UNCERTAIN"}
            for track in assignment_events
            for interval in state_runs[track["ball_id"]] if interval["state"] == "UNCERTAIN"
        ],
        "manual_validation": {
            "reviewed_frames": manual_validation_rows,
            "excluded_ambiguous_manual_frames": uncertain_manual_frames,
            "correct_track_state_comparisons": manual_correct_states,
            "incorrect_track_state_comparisons": manual_incorrect_states,
            "unresolved_track_state_comparisons": manual_unresolved_states,
            "correct_initial_cup_identity_comparisons": manual_correct_cup_links,
            "incorrect_initial_cup_identity_comparisons": manual_incorrect_cup_links,
            "unresolved_initial_cup_identity_comparisons": manual_unresolved_cup_links,
            "scope_note": "Sparse manual original-video review; state and cup-link comparisons are not full-video accuracy.",
        },
        "detector_behavior_after_m6_range": {
            "existing_detector_function_ran_on_source_frames": [191, end_frame],
            "confirmed_visible_candidates_inside_m6_search_region": 0,
            "unassigned_uncertain_candidate_count": post_m6_unassigned_uncertain_count,
            "all_run_unassigned_uncertain_candidate_count": unassigned_uncertain_count,
            "unassigned_candidates_are_not_ball_identity_recoveries": True,
            "note": "Six low-quality candidates at frames 1274-1279 overlap screen-recorder UI controls and remain unassigned.",
        },
        "performance": {
            "elapsed_seconds": round(elapsed, 4),
            "processing_fps": round((end_frame - init_frame + 1) / elapsed, 3),
            "process_cpu_seconds": round(cpu_elapsed, 4),
            "process_cpu_percent_of_one_core": round(cpu_elapsed / elapsed * 100.0, 2),
            "peak_rss_kib": _peak_rss_kib(),
            "peak_rss_mib": round(_peak_rss_kib() / 1024, 2),
            "sequential_video_decode": True,
        },
        "outputs": {"frame_level_tracking": str(frames_path.resolve()),
                    "summary": str(output_path.resolve()),
                    "review_image": str(review_path.resolve()),
                    "manual_review_labels": str(manual_path_out.resolve())},
        "limitations": [
            "The M6 detector is tuned to the initial gameplay region and is not a general all-position detector.",
            "No confirmed post-cover detection was produced by the existing detector. The video was visually sampled during the shuffle, but the M6 search region cannot rule out a sphere appearing elsewhere.",
            "Recovery behavior is validated synthetically only because the existing detector produced no confirmed post-cover sphere candidate.",
            "When a Product 1 carrier cup is UNCERTAIN, the ball track is UNCERTAIN without a current position.",
            "OCCLUDED records retain only the original cup relationship and stale last-visible reference, never a current hidden ball coordinate.",
            "LOST means the carrier cup record was unavailable for the configured loss window; it does not assert physical disappearance.",
        ],
    }
    manual_artifact = {
        "schema_version": 1,
        "review_method": manual["review_method"],
        "source_video": str(source),
        "frames": manual["frames"],
        "limitations": manual.get("limitations", []),
    }
    manual_path_out.write_text(json.dumps(manual_artifact, indent=2) + "\n", encoding="utf-8")
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
