"""Sequential OpenCV/NumPy cup tracking with conservative identity assignment."""

from __future__ import annotations

import itertools
import json
import resource
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.detection.cup_detector import Candidate, detect_frame_candidates
from app.tracking.identity_registry import CUP_COLORS, CUP_IDS
from app.video.video_loader import open_video


def _center(box: tuple[int, int, int, int] | list[int]) -> tuple[float, float]:
    x, y, width, height = box
    return x + width / 2.0, y + height / 2.0


def _appearance(gray: np.ndarray, frame: np.ndarray, box: tuple[int, int, int, int] | list[int]) -> np.ndarray:
    x, y, width, height = [int(value) for value in box]
    crop = frame[y:y + height, x:x + width]
    if crop.size == 0:
        return np.full((16, 1), 1 / 16, dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 105], np.uint8), np.array([179, 105, 255], np.uint8))
    crop_gray = gray[y:y + height, x:x + width]
    hist = cv2.calcHist([crop_gray], [0], mask, [16], [0, 256]).astype(np.float32)
    if float(hist.sum()) <= 0:
        hist = cv2.calcHist([crop_gray], [0], None, [16], [0, 256]).astype(np.float32)
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def _features(gray: np.ndarray, frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    x, y, width, height = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(gray.shape[1], x + width), min(gray.shape[0], y + height)
    if x1 <= x0 or y1 <= y0:
        return None
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    local_mask = cv2.inRange(hsv, np.array([0, 0, 105], np.uint8), np.array([179, 105, 255], np.uint8))
    points = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], maxCorners=36, qualityLevel=0.01,
                                     minDistance=3, mask=local_mask, blockSize=3)
    if points is None or len(points) < 3:
        points = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], maxCorners=36, qualityLevel=0.01,
                                         minDistance=3, blockSize=3)
    if points is None:
        return None
    points[:, 0, 0] += x0
    points[:, 0, 1] += y0
    return points.astype(np.float32)


def _flow(previous_gray: np.ndarray, current_gray: np.ndarray, points: np.ndarray | None) -> dict[str, Any]:
    if points is None or len(points) < 3:
        return {"available": False, "dx": 0.0, "dy": 0.0, "consistency": 0.0,
                "tracked_points": 0, "valid_points": 0, "median_fb_error": None}
    current, status, error = cv2.calcOpticalFlowPyrLK(
        previous_gray, current_gray, points, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if current is None or status is None:
        return {"available": False, "dx": 0.0, "dy": 0.0, "consistency": 0.0,
                "tracked_points": int(len(points)), "valid_points": 0, "median_fb_error": None}
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(
        current_gray, previous_gray, current, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    good = status.reshape(-1).astype(bool)
    if back is None or back_status is None:
        good[:] = False
        fb_error = np.full(len(points), np.inf)
    else:
        fb_error = np.linalg.norm(back.reshape(-1, 2) - points.reshape(-1, 2), axis=1)
        good &= back_status.reshape(-1).astype(bool) & (fb_error <= 1.5)
        if error is not None:
            good &= error.reshape(-1) <= 40.0
        good &= np.isfinite(current.reshape(-1, 2)).all(axis=1)
        good &= np.isfinite(back.reshape(-1, 2)).all(axis=1)
    vectors = current.reshape(-1, 2)[good] - points.reshape(-1, 2)[good]
    valid_count = int(len(vectors))
    if valid_count < 3:
        return {"available": False, "dx": 0.0, "dy": 0.0,
                "consistency": valid_count / max(1, len(points)), "tracked_points": int(len(points)),
                "valid_points": valid_count, "median_fb_error": float(np.median(fb_error[good])) if valid_count else None}
    median = np.median(vectors, axis=0)
    residuals = np.linalg.norm(vectors - median, axis=1)
    inliers = residuals <= 2.0
    if int(inliers.sum()) < 3:
        return {"available": False, "dx": 0.0, "dy": 0.0,
                "consistency": float(inliers.sum() / max(1, len(points))),
                "tracked_points": int(len(points)), "valid_points": int(inliers.sum()),
                "median_fb_error": float(np.median(fb_error[good])) if np.any(good) else None}
    displacement = np.median(vectors[inliers], axis=0)
    return {
        "available": int(inliers.sum()) >= 3,
        "dx": float(displacement[0]),
        "dy": float(displacement[1]),
        "consistency": float(inliers.sum() / max(1, len(points))),
        "tracked_points": int(len(points)),
        "valid_points": int(inliers.sum()),
        "median_fb_error": float(np.median(fb_error[good])),
    }


def _new_filter(center: tuple[float, float], fps: float) -> cv2.KalmanFilter:
    kalman = cv2.KalmanFilter(4, 2, 0, cv2.CV_32F)
    dt = 1.0 / fps
    kalman.transitionMatrix = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
    kalman.errorCovPost = np.eye(4, dtype=np.float32) * 10.0
    kalman.statePost = np.array([[center[0]], [center[1]], [0], [0]], np.float32)
    return kalman


class _Track:
    def __init__(self, data: dict[str, Any], fps: float, gray: np.ndarray, frame: np.ndarray):
        self.cup_id = data["id"]
        self.bbox = tuple(int(v) for v in data["bbox_xywh"])
        self.center = tuple(float(v) for v in data["center_xy"])
        self.kalman = _new_filter(self.center, fps)
        self.hist = _appearance(gray, frame, self.bbox)
        self.points = _features(gray, frame, self.bbox)
        self.history: deque[tuple[int, float, float]] = deque(maxlen=64)
        self.history.append((int(data["initialization_frame_index"]), *self.center))
        self.uncertain_start: tuple[int, float] | None = None
        self.uncertainty_reasons: Counter[str] = Counter()
        self.last_confirmed_frame = int(data["initialization_frame_index"])


def _box_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = width * height
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _shifted_box(track: _Track, flow: dict[str, Any], prediction: dict[str, Any]) -> tuple[int, int, int, int]:
    if flow["available"]:
        center = (track.center[0] + flow["dx"], track.center[1] + flow["dy"])
    else:
        center = prediction["center"]
    return (int(round(center[0] - track.bbox[2] / 2)),
            int(round(center[1] - track.bbox[3] / 2)), track.bbox[2], track.bbox[3])


def _flow_continuity_supported(flow: dict[str, Any], prediction_error: float | None,
                               competing_overlap_iou: float) -> bool:
    """Only confirm flow-only continuity with strong, isolated evidence."""
    return bool(
        flow["available"]
        and flow["consistency"] >= 0.65
        and flow["valid_points"] >= 8
        and prediction_error is not None
        and prediction_error <= 0.35
        and competing_overlap_iou <= 0.02
    )


def _assignment_costs(tracks: list[_Track], candidates: list[Candidate], predictions: list[dict[str, Any]],
                      flows: list[dict[str, Any]], gray: np.ndarray, frame: np.ndarray) -> tuple[list[tuple[float, tuple[int, ...]]], list[list[dict[str, float]]]]:
    pair_data: list[list[dict[str, float]]] = []
    for track_index, track in enumerate(tracks):
        pred = predictions[track_index]
        flow = flows[track_index]
        flow_center = (track.center[0] + flow["dx"], track.center[1] + flow["dy"])
        diagonal = max(1.0, float(np.hypot(track.bbox[2], track.bbox[3])))
        row: list[dict[str, float]] = []
        for candidate in candidates:
            cand_center = _center(candidate.bbox)
            flow_error = float(np.linalg.norm(np.subtract(cand_center, flow_center)) / diagonal) if flow["available"] else 1.0
            kalman_error = float(np.linalg.norm(np.subtract(cand_center, pred["center"]) / diagonal))
            cand_hist = _appearance(gray, frame, candidate.bbox)
            appearance_distance = float(cv2.compareHist(track.hist, cand_hist, cv2.HISTCMP_BHATTACHARYYA))
            size_error = float((abs(candidate.bbox[2] - track.bbox[2]) / max(1, track.bbox[2])
                                + abs(candidate.bbox[3] - track.bbox[3]) / max(1, track.bbox[3])) / 2)
            # Equal contributions keep the formula inspectable. The result is a
            # relative assignment cost, never a calibrated probability.
            cost = (flow_error + kalman_error + appearance_distance + size_error) / 4.0
            row.append({"cost": cost, "flow_error_box_diagonals": flow_error,
                        "prediction_error_box_diagonals": kalman_error,
                        "appearance_distance_bhattacharyya": appearance_distance,
                        "size_error_relative": size_error})
        pair_data.append(row)
    ranked: list[tuple[float, tuple[int, ...]]] = []
    for permutation in itertools.permutations(range(len(candidates)), len(tracks)):
        ranked.append((sum(pair_data[i][candidate_index]["cost"] for i, candidate_index in enumerate(permutation)),
                       tuple(permutation)))
    ranked.sort(key=lambda item: item[0])
    return ranked, pair_data


def _resource_peak_kib() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _update_appearance(track: _Track, current: np.ndarray, alpha: float = 0.08) -> None:
    track.hist = cv2.normalize((1.0 - alpha) * track.hist + alpha * current, None,
                               alpha=1.0, norm_type=cv2.NORM_L1)


def track_video(
    initialization_path: str | Path,
    output_dir: str | Path,
    *,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Track initialized IDs sequentially and emit JSONL plus a summary JSON."""
    init_path = Path(initialization_path).expanduser()
    init = json.loads(init_path.read_text(encoding="utf-8"))
    if [track.get("id") for track in init.get("tracks", [])] != list(CUP_IDS):
        raise ValueError("Initialization file must contain CUP_A, CUP_B, CUP_C in that order")
    video = init["video"]
    fps = float(video["fps"])
    init_frame_index = int(init["initialization"]["frame_index"])
    source = init["sources"]["video"]
    capture = open_video(source)
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / "tracking.jsonl"
    summary_path = out / "tracking_summary.json"
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    counts: dict[str, Counter[str]] = {cup_id: Counter() for cup_id in CUP_IDS}
    uncertainty_events: list[dict[str, Any]] = []
    uncertainty_reason_counts: Counter[str] = Counter()
    tracks: list[_Track] = []
    previous_gray: np.ndarray | None = None
    frame_index = 0
    processed = 0
    try:
        with records_path.open("w", encoding="utf-8") as records:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                current_index = frame_index
                frame_index += 1
                if current_index < init_frame_index:
                    continue
                if max_frames is not None and processed >= max_frames:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if not tracks:
                    if current_index != init_frame_index:
                        continue
                    tracks = [_Track(data, fps, gray, frame) for data in init["tracks"]]
                    for track in tracks:
                        records.write(json.dumps({"frame_index": current_index,
                                                  "timestamp_seconds": current_index / fps,
                                                  "cup_id": track.cup_id, "bbox_xywh": list(track.bbox),
                                                  "center_xy": [round(track.center[0], 2), round(track.center[1], 2)],
                                                  "visibility_state": "visible", "detection_confidence": None,
                                                  "identity_confidence": None,
                                                  "confidence_basis": "user-confirmed initialization; numeric confidence not inferred",
                                                  "tracking_method": "initialization", "uncertainty_status": "confirmed"}) + "\n")
                        counts[track.cup_id]["confirmed_detection"] += 1
                    previous_gray = gray
                    processed += 1
                    continue

                assert previous_gray is not None
                predictions: list[dict[str, Any]] = []
                flows: list[dict[str, Any]] = []
                for track in tracks:
                    prediction = track.kalman.predict().reshape(-1)
                    predictions.append({"center": (float(prediction[0]), float(prediction[1]))})
                    flows.append(_flow(previous_gray, gray, track.points))
                candidates = detect_frame_candidates(frame)
                assignment: tuple[int, ...] | None = None
                assignment_margin: float | None = None
                best_total_cost: float | None = None
                second_total_cost: float | None = None
                max_pair_cost: float | None = None
                assignment_rejection: str | None = None
                pair_data: list[list[dict[str, float]]] = []
                if len(candidates) == len(tracks):
                    ranked, pair_data = _assignment_costs(tracks, candidates, predictions, flows, gray, frame)
                    best_cost, best_assignment = ranked[0]
                    second_cost = ranked[1][0] if len(ranked) > 1 else float("inf")
                    assignment_margin = (second_cost - best_cost) / max(second_cost, 1e-6)
                    best_total_cost, second_total_cost = best_cost, second_cost
                    max_pair_cost = max(pair_data[i][candidate_index]["cost"]
                                        for i, candidate_index in enumerate(best_assignment))
                    if max_pair_cost <= 0.72 and assignment_margin >= 0.12:
                        assignment = best_assignment
                    elif assignment_margin < 0.12:
                        assignment_rejection = "relative_assignment_margin_below_gate"
                    else:
                        assignment_rejection = "best_pair_cost_above_gate"

                flow_boxes = [_shifted_box(track, flow, prediction)
                              for track, flow, prediction in zip(tracks, flows, predictions)]
                overlap_iou_by_track: list[float] = []
                for index, box in enumerate(flow_boxes):
                    overlap_iou_by_track.append(max(
                        (_box_iou(box, other) for other_index, other in enumerate(flow_boxes) if other_index != index),
                        default=0.0,
                    ))
                flow_prediction_errors: list[float | None] = []
                for track, flow, prediction in zip(tracks, flows, predictions):
                    if not flow["available"]:
                        flow_prediction_errors.append(None)
                        continue
                    flow_center = (track.center[0] + flow["dx"], track.center[1] + flow["dy"])
                    diagonal = max(1.0, float(np.hypot(track.bbox[2], track.bbox[3])))
                    flow_prediction_errors.append(float(np.linalg.norm(
                        np.subtract(flow_center, prediction["center"])) / diagonal))

                frame_records: list[dict[str, Any]] = []
                frame_uncertainty_reasons: Counter[str] = Counter()
                for track_index, track in enumerate(tracks):
                    flow = flows[track_index]
                    previous_box = track.bbox
                    previous_center = track.center
                    candidate: Candidate | None = candidates[assignment[track_index]] if assignment else None
                    per_track_margin = assignment_margin
                    overlap_iou = overlap_iou_by_track[track_index]
                    prediction_error = flow_prediction_errors[track_index]
                    flow_continuity = bool(candidate is None and _flow_continuity_supported(
                        flow, prediction_error, overlap_iou))
                    if candidate is not None:
                        box = tuple(int(value) for value in candidate.bbox)
                        center = _center(box)
                        track.kalman.correct(np.array([[center[0]], [center[1]]], np.float32))
                        hist = _appearance(gray, frame, box)
                        _update_appearance(track, hist)
                        track.bbox, track.center = box, center
                        track.points = _features(gray, frame, box)
                        track.last_confirmed_frame = current_index
                        state = "visible"
                        method = "detection+kalman+optical_flow_assignment"
                        detection_confidence = float(candidate.box_fill_ratio)
                        identity_confidence = max(0.0, min(1.0, float(per_track_margin or 0.0)))
                        basis = "relative best-vs-second assignment-cost margin; not a probability"
                    elif flow_continuity:
                        box = flow_boxes[track_index]
                        moved_center = _center(box)
                        track.kalman.correct(np.array([[moved_center[0]], [moved_center[1]]], np.float32))
                        track.bbox, track.center = box, moved_center
                        track.points = _features(gray, frame, box)
                        track.last_confirmed_frame = current_index
                        state = "visible_flow_confirmed"
                        method = "lucas_kanade+kalman+nonoverlap_continuity"
                        detection_confidence = None
                        identity_confidence = float(flow["consistency"])
                        basis = "flow inlier fraction; track also passed motion-agreement and no-overlap gates; not a probability"
                    else:
                        if flow["available"] and flow["consistency"] >= 0.45:
                            box = flow_boxes[track_index]
                            moved_center = _center(box)
                            track.kalman.correct(np.array([[moved_center[0]], [moved_center[1]]], np.float32))
                            track.bbox, track.center = box, moved_center
                            track.points = _features(gray, frame, box)
                            state = "visible_provisional"
                            method = "lucas_kanade+kalman_provisional"
                        else:
                            state = "kalman_prediction_only"
                            method = "kalman_prediction_only"
                            track.bbox = previous_box
                            track.center = previous_center
                        detection_confidence = None
                        identity_confidence = float(flow["consistency"]) if flow["available"] else None
                        basis = "flow evidence is retained, but identity remains uncertain because a unique non-overlapping assignment was not established"

                    reasons: list[str] = []
                    if candidate is None and not flow_continuity:
                        if len(candidates) < len(tracks):
                            reasons.append("detection_failure")
                            reasons.append("merged_or_missing_candidate")
                        elif len(candidates) > len(tracks):
                            reasons.append("detection_failure")
                            reasons.append("extra_candidate_regions")
                        if overlap_iou > 0.02:
                            reasons.append("occlusion_or_overlapping_track_regions")
                        if (not flow["available"] or flow["consistency"] < 0.65
                                or flow["valid_points"] < 8):
                            reasons.append("optical_flow_failure")
                        if prediction_error is not None and prediction_error > 0.35:
                            reasons.append("motion_prediction_failure")
                        if len(candidates) == len(tracks):
                            if assignment_rejection == "relative_assignment_margin_below_gate":
                                reasons.append("ambiguous_identity_assignment")
                            if assignment_rejection == "best_pair_cost_above_gate":
                                reasons.append("motion_or_appearance_cost_above_gate")
                        if not reasons:
                            reasons.append("insufficient_combined_evidence")
                        frame_uncertainty_reasons.update(reasons)
                        if track.uncertain_start is None:
                            track.uncertain_start = (current_index, current_index / fps)
                            track.uncertainty_reasons.clear()
                        track.uncertainty_reasons.update(reasons)
                        counts[track.cup_id]["uncertain"] += 1
                    else:
                        count_key = "confirmed_detection" if candidate is not None else "confirmed_flow"
                        counts[track.cup_id][count_key] += 1
                        if track.uncertain_start is not None:
                            uncertainty_events.append({
                                "start_frame": track.uncertain_start[0],
                                "start_timestamp_seconds": track.uncertain_start[1],
                                "end_frame": current_index - 1,
                                "end_timestamp_seconds": (current_index - 1) / fps,
                                "affected_cup_ids": [track.cup_id],
                                "uncertainty_reasons": sorted(track.uncertainty_reasons),
                                "reason_frame_counts": dict(track.uncertainty_reasons),
                                "recovery_status": "recovered_by_detection" if candidate is not None else "recovered_by_flow_continuity",
                                "recovered_frame": current_index,
                                "recovery_evidence": {
                                    "method": method,
                                    "candidate_count": len(candidates),
                                    "relative_assignment_margin": round(float(assignment_margin), 4) if assignment_margin is not None else None,
                                    "best_total_assignment_cost": round(float(best_total_cost), 4) if best_total_cost is not None else None,
                                    "flow_consistency": round(float(flow["consistency"]), 4),
                                    "flow_prediction_error_box_diagonals": round(float(prediction_error), 4) if prediction_error is not None else None,
                                    "competing_track_overlap_iou": round(overlap_iou, 4),
                                },
                            })
                            track.uncertain_start = None
                            track.uncertainty_reasons.clear()

                    if state != "kalman_prediction_only":
                        track.history.append((current_index, track.center[0], track.center[1]))

                    match_evidence = pair_data[track_index][assignment[track_index]] if candidate is not None and pair_data else None
                    frame_records.append({
                        "frame_index": current_index,
                        "timestamp_seconds": current_index / fps,
                        "cup_id": track.cup_id,
                        "bbox_xywh": list(track.bbox),
                        "center_xy": [round(track.center[0], 2), round(track.center[1], 2)],
                        "visibility_state": state,
                        "detection_confidence": round(detection_confidence, 4) if detection_confidence is not None else None,
                        "identity_confidence": round(identity_confidence, 4) if identity_confidence is not None else None,
                        "confidence_basis": basis,
                        "tracking_method": method,
                        "uncertainty_status": "UNCERTAIN" if candidate is None and not flow_continuity else "confirmed",
                        "uncertainty_reasons": reasons if candidate is None and not flow_continuity else [],
                        "detection_candidate_count": len(candidates),
                        "assignment_decision": {
                            "accepted": candidate is not None,
                            "rejection_reason": assignment_rejection if candidate is None else None,
                            "relative_margin": round(float(assignment_margin), 4) if assignment_margin is not None else None,
                            "best_total_cost": round(float(best_total_cost), 4) if best_total_cost is not None else None,
                            "second_total_cost": round(float(second_total_cost), 4) if second_total_cost is not None and np.isfinite(second_total_cost) else None,
                            "max_pair_cost": round(float(max_pair_cost), 4) if max_pair_cost is not None else None,
                            "flow_prediction_error_box_diagonals": round(float(prediction_error), 4) if prediction_error is not None else None,
                            "competing_track_overlap_iou": round(overlap_iou, 4),
                            "flow_continuity_gate_passed": flow_continuity,
                        },
                        "flow_evidence": {key: (round(value, 4) if isinstance(value, float) else value)
                                          for key, value in flow.items()},
                        "assignment_evidence": match_evidence,
                        "last_confirmed_frame": track.last_confirmed_frame,
                    })
                # Candidates are never relabeled by screen x/y. Flow can preserve
                # a separated track; overlapping or weakly supported tracks stay uncertain.
                uncertainty_reason_counts.update(frame_uncertainty_reasons)
                for record in frame_records:
                    records.write(json.dumps(record, separators=(",", ":")) + "\n")
                previous_gray = gray
                processed += 1
    finally:
        capture.release()

    elapsed = max(time.perf_counter() - wall_start, 1e-9)
    cpu_elapsed = max(time.process_time() - cpu_start, 0.0)
    end_frame = (init_frame_index + processed - 1) if processed else init_frame_index - 1
    for track in tracks:
        if track.uncertain_start is not None:
            uncertainty_events.append({
                "start_frame": track.uncertain_start[0],
                "start_timestamp_seconds": track.uncertain_start[1],
                "end_frame": end_frame,
                "end_timestamp_seconds": end_frame / fps,
                "affected_cup_ids": [track.cup_id],
                "uncertainty_reasons": sorted(track.uncertainty_reasons),
                "reason_frame_counts": dict(track.uncertainty_reasons),
                "recovery_status": "unresolved_at_end",
                "recovered_frame": None,
                "recovery_evidence": None,
            })
    total_track_frames = processed * len(CUP_IDS)
    confirmed_frames = sum(counts[cup_id]["confirmed_detection"] + counts[cup_id]["confirmed_flow"]
                           for cup_id in CUP_IDS)
    uncertain_frames = sum(counts[cup_id]["uncertain"] for cup_id in CUP_IDS)
    recovered_intervals = sum(event["recovery_status"].startswith("recovered_by") for event in uncertainty_events)
    unresolved_intervals = len(uncertainty_events) - recovered_intervals
    summary = {
        "application": "THIMBLE AI",
        "milestone": "4 - occlusion handling and identity recovery",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_video": source,
        "initialization_file": str(init_path.resolve()),
        "processed_frame_range": [init_frame_index, end_frame],
        "frames_processed": processed,
        "fps_source": fps,
        "processing_fps": round(processed / elapsed, 3),
        "elapsed_seconds": round(elapsed, 4),
        "process_cpu_seconds": round(cpu_elapsed, 4),
        "process_cpu_percent_of_one_core": round(cpu_elapsed / elapsed * 100.0, 2),
        "peak_rss_kib": _resource_peak_kib(),
        "confirmed_track_frames": confirmed_frames,
        "uncertain_track_frames": uncertain_frames,
        "confirmed_frame_ratio": round(confirmed_frames / max(1, total_track_frames), 4),
        "uncertain_frame_ratio": round(uncertain_frames / max(1, total_track_frames), 4),
        "per_track_state_counts": {cup_id: dict(counts[cup_id]) for cup_id in CUP_IDS},
        "uncertainty_events": uncertainty_events,
        "uncertainty_reason_frame_counts": dict(uncertainty_reason_counts),
        "recovery_summary": {
            "recovered_intervals": recovered_intervals,
            "unresolved_intervals_at_video_end": unresolved_intervals,
            "recovery_rate": round(recovered_intervals / len(uncertainty_events), 4) if uncertainty_events else None,
        },
        "algorithm": {
            "methods": ["pyramidal Lucas-Kanade with forward-backward filtering", "per-track constant-velocity Kalman filter",
                        "Milestone 1 HSV contour cup detector", "grayscale histogram appearance distance",
                        "exhaustive three-cup assignment", "independent flow continuity when tracks are separated"],
            "assignment_cost": "equal mean of flow residual in box diagonals, Kalman prediction residual in box diagonals, Bhattacharyya appearance distance, and relative box-size error",
            "assignment_acceptance_gates": {"max_pair_cost": 0.72, "relative_best_second_margin": 0.12},
            "flow_continuity_gates": {"minimum_forward_backward_inlier_fraction": 0.65,
                                      "minimum_valid_points": 8,
                                      "maximum_flow_vs_kalman_error_box_diagonals": 0.35,
                                      "maximum_iou_with_competing_track_prediction": 0.02},
            "uncertainty_reason_definitions": {
                "detection_failure": "frame detector produced fewer or more than three candidate regions",
                "occlusion_or_overlapping_track_regions": "flow-predicted track boxes overlap above the measured IoU gate",
                "optical_flow_failure": "flow unavailable or below inlier/count gates",
                "motion_prediction_failure": "flow displacement disagreed with Kalman prediction above the error gate",
                "ambiguous_identity_assignment": "best and second-best global assignments were too close",
                "motion_or_appearance_cost_above_gate": "best global assignment cost exceeded its acceptance gate",
            },
            "confidence_note": "Identity confidence is a relative assignment margin or flow inlier fraction, not a calibrated probability. Thresholds are conservative engineering gates, not measured accuracy guarantees.",
            "detection_confidence_note": "For a matched detection, this is the detector contour-to-box fill ratio; it is a quality measurement, not a calibrated probability.",
        },
        "artifacts": {"frame_records_jsonl": str(records_path.resolve()), "summary_json": str(summary_path.resolve())},
        "limitations": [
            "Visually identical cups cannot be distinguished through a fully occluded symmetric exchange; affected records remain UNCERTAIN.",
            "This milestone has no annotated video exporter.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
