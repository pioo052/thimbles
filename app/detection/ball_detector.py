"""Classical visible-sphere proposals for the initial THIMBLE gameplay scene.

The detector emits independent per-frame candidates. It does not infer hidden
positions, assign persistent ball identities, or associate balls with cups.
"""

from __future__ import annotations

import hashlib
import json
import math
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.video.video_loader import open_video, read_video_info


def _search_roi(width: int, height: int) -> tuple[int, int, int, int]:
    """Lower gameplay band; excludes the screen-fixed orange control at right."""
    return (round(width * 0.07), round(height * 0.4375),
            round(width * 0.91), round(height * 0.5625))


def _pair_with_previous(circles: list[tuple[float, float, float]],
                        previous: list[tuple[float, float, float]],
                        max_distance: float = 8.0) -> list[float | None]:
    """Greedily pair distinct current/previous proposals without persistent IDs."""
    distances: list[float | None] = [None] * len(circles)
    pairs: list[tuple[float, int, int]] = []
    for current_index, current in enumerate(circles):
        for previous_index, old in enumerate(previous):
            distance = math.hypot(current[0] - old[0], current[1] - old[1])
            if distance <= max_distance:
                pairs.append((distance, current_index, previous_index))
    used_current: set[int] = set()
    used_previous: set[int] = set()
    for distance, current_index, previous_index in sorted(pairs):
        if current_index not in used_current and previous_index not in used_previous:
            distances[current_index] = round(distance, 3)
            used_current.add(current_index)
            used_previous.add(previous_index)
    return distances


def detect_sphere_candidates(
    frame: np.ndarray,
    previous_candidates: list[tuple[float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Return all circle proposals and evidence; no expected count is used."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = _search_roi(width, height)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    roi = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 1.2)
    min_radius = max(6, round(width * 0.024))
    max_radius = max(min_radius + 2, round(width * 0.041))
    found = cv2.HoughCircles(
        roi, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(12, round(width * 0.041)),
        param1=90, param2=24, minRadius=min_radius, maxRadius=max_radius,
    )
    if found is None:
        return []
    circles = sorted(
        [(float(x + x0), float(y + y0), float(radius)) for x, y, radius in found[0]],
        key=lambda item: (item[0], item[1]),
    )
    temporal = _pair_with_previous(circles, previous_candidates or [])
    edges = cv2.Canny(gray, 55, 120)
    yy, xx = np.ogrid[:height, :width]
    results: list[dict[str, Any]] = []
    for index, ((cx, cy, radius), previous_distance) in enumerate(zip(circles, temporal, strict=True), start=1):
        distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        inner = distance <= radius * 0.65
        outer = (distance >= radius * 1.18) & (distance <= radius * 1.50)
        ring = (distance >= radius - 2.0) & (distance <= radius + 2.0)
        inner_gray = float(np.mean(gray[inner])) if np.any(inner) else 0.0
        outer_gray = float(np.mean(gray[outer])) if np.any(outer) else 0.0
        inner_saturation = float(np.mean(hsv[:, :, 1][inner])) if np.any(inner) else 255.0
        edge_support = float(np.count_nonzero(edges[ring]) / max(1, int(np.count_nonzero(ring))))
        contrast = inner_gray - outer_gray
        bbox = [int(round(cx - radius)), int(round(cy - radius)),
                int(round(radius * 2)), int(round(radius * 2))]
        # Thresholds distinguish reviewed silver spheres from dark-blue ground;
        # incomplete circles remain explicit candidates with UNCERTAIN status.
        evidence_pass = (
            inner_gray >= 135.0 and contrast >= 90.0 and inner_saturation <= 35.0
            and previous_distance is not None
        )
        results.append({
            "candidate_index": index,
            "bbox_xywh": bbox,
            "center_xy": [round(cx, 2), round(cy, 2)],
            "radius_px": round(radius, 2),
            "state": "VISIBLE" if evidence_pass else "UNCERTAIN",
            "evidence": {
                "mean_inner_gray": round(inner_gray, 2),
                "mean_outer_gray": round(outer_gray, 2),
                "inner_to_outer_gray_contrast": round(contrast, 2),
                "mean_inner_hsv_saturation": round(inner_saturation, 2),
                "canny_ring_edge_fraction": round(edge_support, 4),
                "previous_frame_match_distance_px": previous_distance,
                "previous_frame_consistency": previous_distance is not None,
                "thresholds": {
                    "inner_gray_min": 135.0,
                    "contrast_min": 90.0,
                    "inner_saturation_max": 35.0,
                    "temporal_match_max_distance_px": 8.0,
                },
            },
        })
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


def _iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _evaluate_reference_set(reference: dict[str, Any], frame_records: dict[int, dict[str, Any]],
                            iou_threshold: float = 0.30) -> dict[str, Any]:
    tp = fp = fn = 0
    included_frames = 0
    unresolved: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for item in reference["frames"]:
        frame_index = int(item["frame_index"])
        expected_state = item["reference_state"]
        output = frame_records[frame_index]
        if expected_state == "UNCERTAIN":
            unresolved.append({"frame_index": frame_index, "reason": item.get("review_note", "manual reference uncertain")})
            continue
        included_frames += 1
        truth = item.get("visible_sphere_boxes_xywh", []) if expected_state == "VISIBLE" else []
        predictions = [record for record in output["detections"] if record["state"] == "VISIBLE"]
        matched_truth: set[int] = set()
        matched_predictions: set[int] = set()
        matches = sorted(
            ((_iou(pred["bbox_xywh"], box), pred_index, truth_index)
             for pred_index, pred in enumerate(predictions)
             for truth_index, box in enumerate(truth)), reverse=True,
        )
        for score, pred_index, truth_index in matches:
            if score >= iou_threshold and pred_index not in matched_predictions and truth_index not in matched_truth:
                matched_predictions.add(pred_index)
                matched_truth.add(truth_index)
        frame_tp = len(matched_truth)
        frame_fp = len(predictions) - len(matched_predictions)
        frame_fn = len(truth) - len(matched_truth)
        tp += frame_tp
        fp += frame_fp
        fn += frame_fn
        cases.append({"frame_index": frame_index, "reference_state": expected_state,
                      "true_positives": frame_tp, "false_positives": frame_fp,
                      "false_negatives": frame_fn,
                      "prediction_visible_count": output["visible_sphere_count"]})
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "method": "one-to-one IoU matching of per-frame visible detections to manually reviewed boxes",
        "iou_threshold": iou_threshold,
        "included_reference_frames": included_frames,
        "excluded_uncertain_reference_frames": unresolved,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "per_frame": cases,
        "scope_note": "Metrics cover only manually reviewed reference frames; they are not whole-video accuracy.",
    }


def _draw_review(frame: np.ndarray, detections: list[dict[str, Any]], frame_state: str,
                 visible_count: int | None, frame_index: int) -> np.ndarray:
    image = frame.copy()
    for detection in detections:
        x, y, width, height = detection["bbox_xywh"]
        color = (0, 220, 0) if detection["state"] == "VISIBLE" else (255, 0, 255)
        cv2.rectangle(image, (x, y), (x + width, y + height), color, 2, cv2.LINE_AA)
        cx, cy = [int(round(value)) for value in detection["center_xy"]]
        cv2.drawMarker(image, (cx, cy), color, cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
        cv2.putText(image, detection["state"], (x, max(14, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    count_text = "UNKNOWN" if visible_count is None else str(visible_count)
    cv2.rectangle(image, (0, 0), (image.shape[1], 34), (15, 22, 30), -1)
    cv2.putText(image, f"FRAME {frame_index} | {frame_state} | VISIBLE COUNT {count_text}",
                (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def _write_review_sheet(samples: dict[int, np.ndarray], path: Path) -> None:
    if not samples:
        raise ValueError("No reviewed frames available for the ball detection sheet")
    order = list(samples)
    thumb_w, thumb_h, label_h, gap, columns = 196, 427, 26, 8, 3
    rows = math.ceil(len(order) / columns)
    sheet = np.full((gap + rows * (thumb_h + label_h + gap),
                     gap + columns * (thumb_w + gap), 3), 24, dtype=np.uint8)
    for i, frame_index in enumerate(order):
        x = gap + (i % columns) * (thumb_w + gap)
        y = gap + (i // columns) * (thumb_h + label_h + gap)
        thumb = cv2.resize(samples[frame_index], (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        sheet[y:y + thumb_h, x:x + thumb_w] = thumb
        cv2.putText(sheet, f"source frame {frame_index}", (x, y + thumb_h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f"Could not write review image: {path}")


def run_visible_ball_detection(
    video_path: str | Path,
    output_dir: str | Path,
    reference_path: str | Path,
    *,
    start_frame: int = 68,
    end_frame: int = 190,
) -> dict[str, Any]:
    """Sequentially detect visible candidates and write auditable M6 outputs."""
    source = Path(video_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    evidence_dir = output / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    reference_file = Path(reference_path).expanduser().resolve()
    reference = json.loads(reference_file.read_text(encoding="utf-8"))
    info = read_video_info(source)
    if start_frame < 0 or end_frame < start_frame or end_frame >= info.frame_count:
        raise ValueError("Requested frame range is outside the source video")
    reviewed_indices = {int(item["frame_index"]) for item in reference["frames"]}
    capture = open_video(source)
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
        capture.release()
        raise ValueError(f"Could not seek to source frame {start_frame}")

    records_path = output / "ball_detections.jsonl"
    preview_frames: dict[int, np.ndarray] = {}
    frame_records: dict[int, dict[str, Any]] = {}
    prior: list[tuple[float, float, float]] = []
    state_counts = {"VISIBLE": 0, "NOT_VISIBLE": 0, "UNCERTAIN": 0}
    candidate_state_counts = {"VISIBLE": 0, "UNCERTAIN": 0}
    started = time.perf_counter()
    cpu_started = time.process_time()
    source_hash = _sha256(source)
    try:
        with records_path.open("w", encoding="utf-8") as stream:
            for frame_index in range(start_frame, end_frame + 1):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Could not decode source frame {frame_index}")
                candidates = detect_sphere_candidates(frame, prior)
                next_prior = [tuple(float(v) for v in [*item["center_xy"], item["radius_px"]])
                              for item in candidates]
                visible = sum(item["state"] == "VISIBLE" for item in candidates)
                uncertain = any(item["state"] == "UNCERTAIN" for item in candidates)
                frame_state = "UNCERTAIN" if uncertain else ("VISIBLE" if visible else "NOT_VISIBLE")
                visible_count = None if uncertain else int(visible)
                detections: list[dict[str, Any]] = []
                for item in candidates:
                    record = dict(item)
                    if record["state"] == "VISIBLE":
                        x, y, width, height = record["bbox_xywh"]
                        margin = 8
                        left, top = max(0, x - margin), max(0, y - margin)
                        right = min(info.width, x + width + margin)
                        bottom = min(info.height, y + height + margin)
                        crop = frame[top:bottom, left:right]
                        crop_path = evidence_dir / f"frame_{frame_index:06d}_candidate_{record['candidate_index']:02d}.png"
                        if not cv2.imwrite(str(crop_path), crop):
                            raise OSError(f"Could not write source evidence crop {crop_path}")
                        record["source_evidence"] = {
                            "source_frame_index": frame_index,
                            "source_timestamp_seconds": frame_index / info.fps,
                            "crop_path": str(crop_path.resolve()),
                            "crop_bbox_xywh": [left, top, right - left, bottom - top],
                            "crop_sha256": _sha256(crop_path),
                            "crop_is_unannotated_source_pixels": True,
                        }
                    detections.append(record)
                    candidate_state_counts[record["state"]] += 1
                output_record = {
                    "frame_index": frame_index,
                    "timestamp_seconds": round(frame_index / info.fps, 6),
                    "frame_state": frame_state,
                    "visible_sphere_count": visible_count,
                    "total_game_sphere_count": None,
                    "raw_candidate_count": len(candidates),
                    "detections": detections,
                    "count_definition": "visible count only; never an estimate of total or hidden sphere count",
                    "ball_identity_assignment": None,
                    "cup_association": None,
                }
                stream.write(json.dumps(output_record, separators=(",", ":")) + "\n")
                frame_records[frame_index] = output_record
                state_counts[frame_state] += 1
                if frame_index in reviewed_indices:
                    preview_frames[frame_index] = _draw_review(
                        frame, detections, frame_state, visible_count, frame_index,
                    )
                prior = next_prior
    finally:
        capture.release()

    elapsed = max(time.perf_counter() - started, 1e-9)
    cpu_elapsed = max(time.process_time() - cpu_started, 0.0)
    reference_metrics = _evaluate_reference_set(reference, frame_records)
    review_path = output / "ball_detection_review.jpg"
    _write_review_sheet(preview_frames, review_path)
    source_hash_after = _sha256(source)
    if source_hash != source_hash_after:
        raise ValueError("Original video hash changed during ball detection")
    visible_counts = [record["visible_sphere_count"] for record in frame_records.values()
                      if record["visible_sphere_count"] is not None]
    summary = {
        "application": "THIMBLE AI",
        "milestone": "6 - variable-count visible ball detection",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_video": {**info.to_dict(), "sha256_before": source_hash,
                         "sha256_after": source_hash_after, "unchanged": source_hash == source_hash_after},
        "frame_range": {"start_frame": start_frame, "end_frame": end_frame,
                        "frames_processed": len(frame_records)},
        "detection_method": {
            "method": "OpenCV Hough circle proposals with grayscale contrast, HSV saturation, brightness and prior-frame position evidence",
            "search_roi_xywh": list(_search_roi(info.width, info.height)),
            "radius_range_pixels": [max(6, round(info.width * 0.024)), max(6, round(info.width * 0.041))],
            "expected_sphere_count": None,
            "persistent_ball_ids_created": False,
            "cup_associations_created": False,
            "hidden_positions_inferred": False,
        },
        "observed_visible_count_summary": {
            "count_histogram_resolved_frames": {str(count): visible_counts.count(count)
                                                 for count in sorted(set(visible_counts))},
            "frames_by_state": state_counts,
            "candidate_records_by_state": candidate_state_counts,
            "interpretation": "Counts describe visible candidates only. total_game_sphere_count is unknown.",
        },
        "manual_reference_validation": reference_metrics,
        "unresolved_frames": [
            {"frame_index": index, "timestamp_seconds": round(index / info.fps, 6),
             "reason": record["frame_state"], "candidate_count": record["raw_candidate_count"]}
            for index, record in frame_records.items() if record["frame_state"] == "UNCERTAIN"
        ],
        "artifacts": {
            "detections_jsonl": str(records_path.resolve()),
            "review_image": str(review_path.resolve()),
            "reference_set": str(reference_file),
            "source_evidence_directory": str(evidence_dir.resolve()),
        },
        "performance": {
            "elapsed_seconds": round(elapsed, 4),
            "processing_fps": round(len(frame_records) / elapsed, 3),
            "process_cpu_seconds": round(cpu_elapsed, 4),
            "process_cpu_percent_of_one_core": round(cpu_elapsed / elapsed * 100.0, 2),
            "peak_rss_kib": _peak_rss_kib(),
            "peak_rss_mib": round(_peak_rss_kib() / 1024, 2),
            "sequential_frame_processing": True,
        },
        "limitations": [
            "This run covers the initial reveal and hiding interval only, not the complete video.",
            "A partially occluded circle proposal is UNCERTAIN; its visible count is not forced.",
            "A NOT_VISIBLE frame means no visible sphere candidate was detected; it says nothing about hidden spheres.",
            "Reference metrics cover only manually reviewed frames and are not whole-interval accuracy.",
            "No persistent ball identity or cup association is produced in Milestone 6.",
        ],
    }
    summary_path = output / "ball_detection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
