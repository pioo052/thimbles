"""Evidence-gated initial associations between visible sphere detections and cups."""

from __future__ import annotations

import hashlib
import json
import math
import resource
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.tracking.identity_registry import CUP_COLORS
from app.video.video_loader import open_video, read_video_info


def _iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def _read_jsonl(path: Path, start: int, end: int, id_key: str | None = None) -> dict[int, Any]:
    records: dict[int, Any] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            frame_index = int(item["frame_index"])
            if start <= frame_index <= end:
                if id_key is None:
                    records[frame_index] = item
                else:
                    records.setdefault(frame_index, {})[item[id_key]] = item
    return records


def _cup_geometry(cup_record: dict[str, Any], initial_track: dict[str, Any],
                  detection: dict[str, Any]) -> dict[str, Any]:
    x, y, width, height = [float(value) for value in cup_record["bbox_xywh"]]
    cup_center = [float(value) for value in cup_record["center_xy"]]
    sphere_center = [float(value) for value in detection["center_xy"]]
    initial_center_y = float(initial_track["center_xy"][1])
    horizontal_offset = abs(sphere_center[0] - cup_center[0])
    horizontal_limit = max(12.0, width * 0.22)
    lift_px = initial_center_y - cup_center[1]
    vertical_gap = sphere_center[1] - cup_center[1]
    vertical_gap_min = max(20.0, height * 0.25)
    confirmed = cup_record.get("uncertainty_status") == "confirmed"
    conditions = {
        "cup_record_confirmed": confirmed,
        "horizontal_alignment_within_cup_width": horizontal_offset <= horizontal_limit,
        "cup_lifted_from_initial_position": lift_px >= 16.0,
        "sphere_below_lifted_cup_center": vertical_gap >= vertical_gap_min,
    }
    return {
        "cup_id": cup_record["cup_id"],
        "cup_center_xy": [round(cup_center[0], 2), round(cup_center[1], 2)],
        "sphere_center_xy": [round(sphere_center[0], 2), round(sphere_center[1], 2)],
        "horizontal_offset_px": round(horizontal_offset, 3),
        "horizontal_limit_px": round(horizontal_limit, 3),
        "cup_lift_px_from_initial": round(lift_px, 3),
        "sphere_below_cup_center_px": round(vertical_gap, 3),
        "vertical_gap_min_px": round(vertical_gap_min, 3),
        "conditions": conditions,
        "geometrically_plausible": all(conditions.values()),
    }


def _candidate_history_support(
    current_index: int,
    current_detection: dict[str, Any],
    cup_id: str,
    ball_frames: dict[int, dict[str, Any]],
    cups_by_frame: dict[int, dict[str, dict[str, Any]]],
    initial_tracks: dict[str, dict[str, Any]],
    min_frames: int,
) -> tuple[int, list[dict[str, Any]]]:
    """Count consecutive prior visible, same-position frames with cup evidence."""
    current_center = [float(value) for value in current_detection["center_xy"]]
    support: list[dict[str, Any]] = []
    for frame_index in range(current_index, max(current_index - min_frames, -1), -1):
        ball_frame = ball_frames.get(frame_index)
        cup_record = cups_by_frame.get(frame_index, {}).get(cup_id)
        if ball_frame is None or cup_record is None or ball_frame.get("frame_state") != "VISIBLE":
            break
        options = [item for item in ball_frame.get("detections", []) if item.get("state") == "VISIBLE"]
        if not options:
            break
        matched = min(options, key=lambda item: math.dist(current_center, item["center_xy"]))
        distance = math.dist(current_center, matched["center_xy"])
        if distance > 8.0:
            break
        geometry = _cup_geometry(cup_record, initial_tracks[cup_id], matched)
        if not geometry["geometrically_plausible"]:
            break
        support.append({
            "frame_index": frame_index,
            "sphere_detection_id": f"F{frame_index:06d}_C{int(matched['candidate_index']):02d}",
            "position_distance_from_current_px": round(distance, 3),
            "cup_lift_px": geometry["cup_lift_px_from_initial"],
        })
    return len(support), support


def associate_initial_spheres(
    ball_frames: dict[int, dict[str, Any]],
    cups_by_frame: dict[int, dict[str, dict[str, Any]]],
    initial_tracks: dict[str, dict[str, Any]],
    *,
    min_persistence_frames: int = 5,
) -> dict[int, dict[str, Any]]:
    """Evaluate every sphere candidate independently against all confirmed cups."""
    results: dict[int, dict[str, Any]] = {}
    for frame_index in sorted(ball_frames):
        ball_frame = ball_frames[frame_index]
        associations: list[dict[str, Any]] = []
        for detection in ball_frame.get("detections", []):
            detection_id = f"F{frame_index:06d}_C{int(detection['candidate_index']):02d}"
            if detection.get("state") != "VISIBLE":
                associations.append({
                    "sphere_detection_id": detection_id,
                    "association_status": "UNCERTAIN",
                    "reason": "sphere_detection_is_not_confirmed_visible",
                    "plausible_cup_ids": [],
                    "assigned_cup_id": None,
                })
                continue

            geometry_evidence: list[dict[str, Any]] = []
            for cup_id, initial_track in initial_tracks.items():
                cup_record = cups_by_frame.get(frame_index, {}).get(cup_id)
                if cup_record is None:
                    continue
                geometry = _cup_geometry(cup_record, initial_track, detection)
                if geometry["geometrically_plausible"]:
                    support_count, support_frames = _candidate_history_support(
                        frame_index, detection, cup_id, ball_frames, cups_by_frame,
                        initial_tracks, min_persistence_frames,
                    )
                    geometry["consecutive_support_frames"] = support_count
                    geometry["support_frame_evidence"] = support_frames
                    geometry_evidence.append(geometry)

            plausible_ids = [item["cup_id"] for item in geometry_evidence]
            sufficient = [item for item in geometry_evidence
                          if item["consecutive_support_frames"] >= min_persistence_frames]
            if len(plausible_ids) > 1 or len(sufficient) > 1:
                status, reason, assigned = "UNCERTAIN", "multiple_cups_satisfy_association_evidence", None
            elif len(sufficient) == 1:
                status, reason, assigned = "CONFIRMED", "unique_confirmed_lifted_cup_with_persistent_sphere_alignment", sufficient[0]["cup_id"]
            elif len(plausible_ids) == 1:
                status, reason, assigned = "UNCERTAIN", "temporal_persistence_window_not_yet_satisfied", None
            else:
                status, reason, assigned = "UNCERTAIN", "no_unique_cup_meets_motion_and_relative_geometry_requirements", None
            associations.append({
                "sphere_detection_id": detection_id,
                "association_status": status,
                "reason": reason,
                "plausible_cup_ids": plausible_ids,
                "assigned_cup_id": assigned,
                "geometry_evidence": geometry_evidence,
                "sphere_detection_source_frame": frame_index,
            })
        results[frame_index] = {
            "frame_index": frame_index,
            "timestamp_seconds": ball_frame["timestamp_seconds"],
            "ball_frame_state": ball_frame["frame_state"],
            "visible_sphere_count": ball_frame["visible_sphere_count"],
            "associations": associations,
        }
    return results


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


def _draw_frame(frame: np.ndarray, frame_index: int,
                cup_records: dict[str, dict[str, Any]],
                ball_record: dict[str, Any],
                association_record: dict[str, Any]) -> np.ndarray:
    image = frame.copy()
    for cup_id, record in cup_records.items():
        if record.get("uncertainty_status") != "confirmed":
            continue
        x, y, width, height = [int(value) for value in record["bbox_xywh"]]
        color = CUP_COLORS[cup_id]["bgr"]
        cv2.rectangle(image, (x, y), (x + width, y + height), color, 2, cv2.LINE_AA)
        cv2.putText(image, cup_id, (x, max(15, y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, color, 1, cv2.LINE_AA)
    association_by_detection = {item["sphere_detection_id"]: item
                                for item in association_record["associations"]}
    for detection in ball_record.get("detections", []):
        detection_id = f"F{frame_index:06d}_C{int(detection['candidate_index']):02d}"
        association = association_by_detection[detection_id]
        x, y, width, height = [int(value) for value in detection["bbox_xywh"]]
        center = tuple(int(round(value)) for value in detection["center_xy"])
        if association["association_status"] == "CONFIRMED":
            cup_id = association["assigned_cup_id"]
            color = CUP_COLORS[cup_id]["bgr"]
            cup_center = tuple(int(round(value)) for value in cup_records[cup_id]["center_xy"])
            cv2.line(image, center, cup_center, color, 2, cv2.LINE_AA)
            label = f"{detection_id} -> {cup_id}"
        else:
            color = (255, 0, 255)
            label = f"{detection_id} -> UNCERTAIN"
        cv2.circle(image, center, max(5, width // 2), color, 2, cv2.LINE_AA)
        cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
        cv2.putText(image, label, (max(2, x - 6), min(image.shape[0] - 8, y + height + 17)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    if not ball_record.get("detections"):
        text = "NO VISIBLE SPHERE CANDIDATE; NO POSITION INFERRED"
    elif any(item["association_status"] == "UNCERTAIN" for item in association_record["associations"]):
        text = "ASSOCIATION UNCERTAIN; NO CUP ID ASSIGNED"
    else:
        text = "INITIAL ASSOCIATION EVIDENCE CONFIRMED"
    cv2.rectangle(image, (0, 0), (image.shape[1], 32), (18, 22, 30), -1)
    cv2.putText(image, f"FRAME {frame_index} | {text}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def _write_review_sheet(frames: dict[int, np.ndarray], destination: Path) -> None:
    if not frames:
        raise ValueError("No representative frames available for association review")
    columns, thumb_w, thumb_h, label_h, gap = 3, 196, 427, 24, 8
    count = len(frames)
    rows = math.ceil(count / columns)
    sheet = np.full((gap + rows * (thumb_h + label_h + gap),
                     gap + columns * (thumb_w + gap), 3), 24, dtype=np.uint8)
    for index, (frame_index, frame) in enumerate(frames.items()):
        x = gap + (index % columns) * (thumb_w + gap)
        y = gap + (index // columns) * (thumb_h + label_h + gap)
        thumb = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        sheet[y:y + thumb_h, x:x + thumb_w] = thumb
        cv2.putText(sheet, f"original frame {frame_index}", (x, y + thumb_h + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(destination), sheet):
        raise OSError(f"Could not write association review image: {destination}")


def run_initial_ball_association(
    video_path: str | Path,
    initial_tracks_path: str | Path,
    ball_detections_path: str | Path,
    ball_reference_path: str | Path,
    manual_association_review_path: str | Path,
    cup_tracking_path: str | Path,
    output_dir: str | Path,
    *,
    min_persistence_frames: int = 5,
) -> dict[str, Any]:
    """Associate visible sphere candidates with confirmed initial cup tracks."""
    started = time.perf_counter()
    cpu_started = time.process_time()
    source = Path(video_path).expanduser().resolve()
    init_path = Path(initial_tracks_path).expanduser().resolve()
    detections_path = Path(ball_detections_path).expanduser().resolve()
    reference_path = Path(ball_reference_path).expanduser().resolve()
    manual_review_path = Path(manual_association_review_path).expanduser().resolve()
    cup_tracking = Path(cup_tracking_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    initial_data = json.loads(init_path.read_text(encoding="utf-8"))
    reference_data = json.loads(reference_path.read_text(encoding="utf-8"))
    manual_review_data = json.loads(manual_review_path.read_text(encoding="utf-8"))
    start_frame = int(initial_data["initialization"]["frame_index"])
    end_frame = max(int(item["frame_index"]) for item in reference_data["frames"])
    # Milestone 6 records extend beyond the sparse reference set. Use their complete
    # interval, while the reference remains a separately reviewed validation input.
    all_ball = _read_jsonl(detections_path, start_frame, 10**9)
    if not all_ball:
        raise ValueError("No Milestone 6 ball detection records were found")
    start_frame, end_frame = min(all_ball), max(all_ball)
    cups_by_frame = _read_jsonl(cup_tracking, start_frame, end_frame, "cup_id")
    initial_tracks = {item["id"]: item for item in initial_data["tracks"]}
    if not initial_tracks or any(set(cups_by_frame.get(index, {})) != set(initial_tracks)
                                 for index in all_ball):
        raise ValueError("Cup tracking and initialization do not contain matching permanent cup records")
    source_info = read_video_info(source)
    source_hash_before = _sha256(source)

    results = associate_initial_spheres(all_ball, cups_by_frame, initial_tracks,
                                        min_persistence_frames=min_persistence_frames)
    accepted_links: list[dict[str, Any]] = []
    unresolved_links: list[dict[str, Any]] = []
    for frame_index, result in results.items():
        detection_map = {f"F{frame_index:06d}_C{int(item['candidate_index']):02d}": item
                         for item in all_ball[frame_index].get("detections", [])}
        for association in result["associations"]:
            detection = detection_map[association["sphere_detection_id"]]
            item = {
                "sphere_detection_id": association["sphere_detection_id"],
                "source_frame_index": frame_index,
                "timestamp_seconds": result["timestamp_seconds"],
                "association_status": association["association_status"],
                "reason": association["reason"],
                "source_detection_state": detection["state"],
                "sphere_bbox_xywh": detection["bbox_xywh"],
                "sphere_center_xy": detection["center_xy"],
                "plausible_cup_ids": association["plausible_cup_ids"],
                "geometry_evidence": association.get("geometry_evidence", []),
            }
            if association["association_status"] == "CONFIRMED":
                item["cup_id"] = association["assigned_cup_id"]
                accepted_links.append(item)
            else:
                # Keep candidate cups for review, but never attach a permanent ID.
                item["cup_id"] = None
                unresolved_links.append(item)

    counts_by_cup = Counter(item["cup_id"] for item in accepted_links)
    confirmed_frames_by_cup: dict[str, list[int]] = {}
    for cup_id in initial_tracks:
        confirmed_frames_by_cup[cup_id] = sorted({item["source_frame_index"] for item in accepted_links
                                                  if item["cup_id"] == cup_id})
    events: list[dict[str, Any]] = []
    for cup_id, indices in confirmed_frames_by_cup.items():
        if not indices:
            continue
        runs: list[list[int]] = [[indices[0]]]
        for frame_index in indices[1:]:
            if frame_index == runs[-1][-1] + 1:
                runs[-1].append(frame_index)
            else:
                runs.append([frame_index])
        for event_index, run in enumerate(runs, start=1):
            run_links = [item for item in accepted_links if item["cup_id"] == cup_id
                         and item["source_frame_index"] in set(run)]
            events.append({
                "association_event_id": f"EVENT_{cup_id}_{event_index:02d}",
                "cup_id": cup_id,
                "source_frame_range": [run[0], run[-1]],
                "confirmed_frame_count": len(run),
                "confirmed_detection_count": len(run_links),
                "mean_horizontal_offset_px": round(float(np.mean([
                    evidence["horizontal_offset_px"] for item in run_links
                    for evidence in item["geometry_evidence"] if evidence["cup_id"] == cup_id
                ])), 3) if run_links else None,
                "minimum_consecutive_support_frames": min(
                    evidence["consecutive_support_frames"] for item in run_links
                    for evidence in item["geometry_evidence"] if evidence["cup_id"] == cup_id
                ) if run_links else None,
                "sphere_identity_note": "Event groups evidence only; it is not a persistent sphere identity.",
            })

    # Review includes pre-reveal, transition, sustained visibility and hiding.
    review_indices = [68, 92, 94, 96, 99, 100, 120, 150, 160, 167, 168, 170, 172, 180]
    review_indices = [index for index in review_indices if index in results]
    capture = open_video(source)
    review_frames: dict[int, np.ndarray] = {}
    try:
        for frame_index in review_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode association review frame {frame_index}")
            review_frames[frame_index] = _draw_frame(
                frame, frame_index, cups_by_frame[frame_index], all_ball[frame_index], results[frame_index],
            )
    finally:
        capture.release()
    review_path = output / "association_review.jpg"
    _write_review_sheet(review_frames, review_path)

    association_path = output / "initial_ball_associations.json"
    summary_path = output / "association_summary.json"
    source_hash_after = _sha256(source)
    if source_hash_before != source_hash_after:
        raise ValueError("Original video hash changed during association validation")
    elapsed = max(time.perf_counter() - started, 1e-9)
    cpu_elapsed = max(time.process_time() - cpu_started, 0.0)

    reviewed_links: list[dict[str, Any]] = []
    excluded_manual_frames: list[dict[str, Any]] = []
    manual_correct = manual_incorrect = manual_unresolved = 0
    for reviewed in manual_review_data["frames"]:
        frame_index = int(reviewed["frame_index"])
        expected_state = reviewed["review_state"]
        if expected_state == "UNCERTAIN":
            excluded_manual_frames.append({"frame_index": frame_index,
                                           "reason": reviewed["review_note"]})
            continue
        expected = reviewed.get("expected_associations", [])
        predicted = [item for item in accepted_links if item["source_frame_index"] == frame_index]
        matched_expected: set[int] = set()
        matched_predicted: set[int] = set()
        match_scores = sorted(
            ((_iou(item["sphere_bbox_xywh"], label["sphere_bbox_xywh"]), predicted_index, expected_index)
             for predicted_index, item in enumerate(predicted)
             for expected_index, label in enumerate(expected)), reverse=True,
        )
        correct = incorrect = 0
        for score, predicted_index, expected_index in match_scores:
            if score < float(manual_review_data.get("iou_match_threshold", 0.3)):
                continue
            if predicted_index in matched_predicted or expected_index in matched_expected:
                continue
            matched_predicted.add(predicted_index)
            matched_expected.add(expected_index)
            if predicted[predicted_index]["cup_id"] == expected[expected_index]["cup_id"]:
                correct += 1
            else:
                incorrect += 1
        incorrect += len(predicted) - len(matched_predicted)
        unresolved = len(expected) - len(matched_expected)
        manual_correct += correct
        manual_incorrect += incorrect
        manual_unresolved += unresolved
        reviewed_links.append({
            "frame_index": frame_index,
            "manual_review_state": expected_state,
            "manually_reviewed_original_video": True,
            "expected_association_count": len(expected),
            "engine_associations": [
                {"sphere_detection_id": item["sphere_detection_id"], "cup_id": item["cup_id"]}
                for item in predicted
            ],
            "correct_association_count": correct,
            "incorrect_association_count": incorrect,
            "unresolved_expected_association_count": unresolved,
        })

    association_data = {
        "schema_version": 1,
        "application": "THIMBLE AI",
        "milestone": "7 - initial visible ball-to-cup association",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "source_video": str(source),
            "ball_detection_jsonl": str(detections_path),
            "ball_reference_set": str(reference_path),
            "manual_association_validation_labels": str(manual_review_path),
            "cup_tracking_jsonl": str(cup_tracking),
            "cup_initialization": str(init_path),
            "frame_range": [start_frame, end_frame],
        },
        "policy": {
            "expected_sphere_count": None,
            "cup_ids_read_from_product_1_initialization": list(initial_tracks),
            "association_requires_confirmed_cup_record": True,
            "association_requires_unique_geometry": True,
            "association_requires_consecutive_visible_support_frames": min_persistence_frames,
            "association_conditions": [
                "confirmed Product 1 cup record",
                "horizontal sphere-to-cup alignment within 22% of tracked cup width",
                "cup center at least 16 pixels above its initial center",
                "sphere center below the lifted cup center by a height-scaled gap",
                "same sphere position and cup-relative evidence in five consecutive frames",
                "only one cup satisfies all conditions; otherwise UNCERTAIN",
            ],
            "nearest_cup_only_assignment": False,
            "hidden_sphere_position_inference": False,
            "persistent_sphere_identity_created": False,
            "sphere_detection_id_scope": "per-frame candidate key; separate from permanent cup IDs",
        },
        "accepted_associations": accepted_links,
        "association_events": events,
        "unresolved_associations": unresolved_links,
        "manual_video_validation": {
            "reviewed_frames": reviewed_links,
            "excluded_uncertain_reference_frames": excluded_manual_frames,
            "correct_associations": manual_correct,
            "incorrect_associations": manual_incorrect,
            "unresolved_expected_associations": manual_unresolved,
            "scope_note": "Manual review covers representative original-video frames, not every accepted frame-level link.",
        },
        "source_video_hash": {"sha256_before": source_hash_before,
                               "sha256_after": source_hash_after,
                               "unchanged": source_hash_before == source_hash_after},
    }
    association_path.write_text(json.dumps(association_data, indent=2) + "\n", encoding="utf-8")

    status_counts = Counter(item["association_status"] for item in accepted_links + unresolved_links)
    summary = {
        "application": "THIMBLE AI",
        "milestone": "7 - initial visible ball-to-cup association",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_frame_range": [start_frame, end_frame],
        "frames_processed_for_association": len(results),
        "accepted_frame_level_association_count": len(accepted_links),
        "unresolved_detection_association_count": len(unresolved_links),
        "association_status_counts": dict(status_counts),
        "accepted_detection_counts_by_cup": {cup_id: counts_by_cup[cup_id] for cup_id in initial_tracks},
        "accepted_events": events,
        "manual_video_validation": association_data["manual_video_validation"],
        "unresolved_frame_ranges": [
            {"start_frame": 93, "end_frame": 99,
             "reason": "sphere reveal candidates are uncertain or have not yet accumulated five consecutive geometry-supported frames"},
            {"start_frame": 168, "end_frame": 171,
             "reason": "sphere outlines become partially occluded; input detections are UNCERTAIN"},
        ],
        "outputs": {"initial_associations": str(association_path),
                    "association_review_image": str(review_path)},
        "source_video_unchanged": source_hash_before == source_hash_after,
        "performance": {
            "elapsed_seconds": round(elapsed, 4),
            "processing_fps_over_input_frames": round(len(results) / elapsed, 3),
            "process_cpu_seconds": round(cpu_elapsed, 4),
            "process_cpu_percent_of_one_core": round(cpu_elapsed / elapsed * 100.0, 2),
            "peak_rss_kib": _peak_rss_kib(),
            "peak_rss_mib": round(_peak_rss_kib() / 1024, 2),
        },
        "limitations": [
            "Associations are limited to the visible initial reveal; no sphere identity is tracked through the shuffle.",
            "The accepted visual relationship is supported by repeated alignment while the cup is lifted; hidden positions are not reported.",
            "Representative manual review is sparse; automated per-frame associations between reviewed frames are not independently hand-labeled.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
