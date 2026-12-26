"""Multi-frame, classical OpenCV initialization for three silver cups.

This module proposes anonymous initial regions only. It does not assign cup
identities or track cups through a shuffle.
"""

from __future__ import annotations

import json
import os
import resource
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.video.video_loader import VideoOpenError, open_video, read_video_info


@dataclass(frozen=True)
class Candidate:
    bbox: tuple[int, int, int, int]
    contour_area: float
    box_fill_ratio: float
    mean_saturation: float
    mean_value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "contour_area_pixels": round(self.contour_area, 2),
            "box_fill_ratio": round(self.box_fill_ratio, 4),
            "mean_hsv_saturation": round(self.mean_saturation, 2),
            "mean_hsv_value": round(self.mean_value, 2),
        }


@dataclass(frozen=True)
class FrameCandidates:
    frame_index: int
    timestamp_seconds: float
    candidates: tuple[Candidate, ...]


def _play_roi(width: int, height: int) -> tuple[int, int, int, int]:
    """ROI measured from the supplied game clip's central playfield."""
    return (round(width * 0.07), round(height * 0.34), round(width * 0.91), round(height * 0.63))


def detect_frame_candidates(frame: np.ndarray) -> list[Candidate]:
    """Find bright, low-saturation cup silhouettes in the game's blue playfield."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = _play_roi(width, height)
    roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # The supplied clip has a dark, saturated blue playfield and silver cups.
    # These are explicit pixel gates; component evidence is retained in output.
    mask = cv2.inRange(hsv, np.array([0, 0, 105], dtype=np.uint8), np.array([179, 105, 255], dtype=np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    results: list[Candidate] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        bx, by, bw, bh = cv2.boundingRect(contour)
        full_box = (bx + x0, by + y0, bw, bh)
        aspect = bw / max(1, bh)
        if area < width * height * 0.004:
            continue
        if not (width * 0.055 <= bw <= width * 0.40):
            continue
        if not (height * 0.065 <= bh <= height * 0.24):
            continue
        if not (0.45 <= aspect <= 1.35):
            continue
        component = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(component, [contour], -1, 255, thickness=-1)
        pixels = hsv[component > 0]
        if pixels.size == 0:
            continue
        results.append(Candidate(
            bbox=full_box,
            contour_area=area,
            box_fill_ratio=area / max(1, bw * bh),
            mean_saturation=float(np.mean(pixels[:, 1])),
            mean_value=float(np.mean(pixels[:, 2])),
        ))
    return sorted(results, key=lambda item: item.bbox[0])


def _is_stable_window(window: tuple[FrameCandidates, ...]) -> bool:
    if len(window) < 5 or any(len(sample.candidates) != 3 for sample in window):
        return False
    boxes = np.asarray([[candidate.bbox for candidate in sample.candidates] for sample in window], dtype=np.float32)
    # Candidates are sorted by x only to form anonymous spatial proposals during
    # the stationary initialization interval. These are not permanent IDs.
    widths = np.maximum(1.0, np.median(boxes[:, :, 2], axis=0))
    heights = np.maximum(1.0, np.median(boxes[:, :, 3], axis=0))
    center_x = boxes[:, :, 0] + boxes[:, :, 2] / 2
    center_y = boxes[:, :, 1] + boxes[:, :, 3] / 2
    x_jitter = np.max(np.abs(center_x - np.median(center_x, axis=0)), axis=0) / widths
    y_jitter = np.max(np.abs(center_y - np.median(center_y, axis=0)), axis=0) / heights
    width_spread = np.ptp(boxes[:, :, 2], axis=0) / widths
    height_spread = np.ptp(boxes[:, :, 3], axis=0) / heights
    return bool(np.all(x_jitter <= 0.15) and np.all(y_jitter <= 0.15)
                and np.all(width_spread <= 0.15) and np.all(height_spread <= 0.15))


def _consensus_boxes(window: tuple[FrameCandidates, ...]) -> list[dict[str, Any]]:
    boxes = np.asarray([[candidate.bbox for candidate in sample.candidates] for sample in window], dtype=np.float32)
    medians = np.median(boxes, axis=0)
    proposals: list[dict[str, Any]] = []
    for rank, median_box in enumerate(medians, start=1):
        bbox = [int(round(value)) for value in median_box]
        observations = [sample.candidates[rank - 1] for sample in window]
        support = len(observations) / len(window)
        proposals.append({
            "candidate_id": f"CANDIDATE_{rank}",
            "bbox": bbox,
            "center": [bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2],
            "detection_confidence": round(support, 4),
            "confidence_definition": "fraction of initialization samples with a valid cup-shaped detection at this anonymous spatial rank",
            "evidence": {
                "supported_samples": len(observations),
                "total_initialization_samples": len(window),
                "median_contour_area_pixels": round(float(np.median([item.contour_area for item in observations])), 2),
                "median_box_fill_ratio": round(float(np.median([item.box_fill_ratio for item in observations])), 4),
                "median_hsv_saturation": round(float(np.median([item.mean_saturation for item in observations])), 2),
                "median_hsv_value": round(float(np.median([item.mean_value for item in observations])), 2),
                "max_center_deviation_widths": round(float(np.max(np.abs(
                    (boxes[:, rank - 1, 0] + boxes[:, rank - 1, 2] / 2)
                    - np.median(boxes[:, rank - 1, 0] + boxes[:, rank - 1, 2] / 2)
                ) / max(1.0, median_box[2]))), 4),
            },
        })
    return proposals


def _read_corrections(path: str | Path | None, proposals: list[dict[str, Any]], width: int, height: int) -> list[dict[str, Any]]:
    if path is None:
        return []
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    corrections = data.get("corrections")
    if not isinstance(corrections, dict):
        raise ValueError("Correction JSON must contain a 'corrections' object keyed by CANDIDATE_1..3")
    validated: list[dict[str, Any]] = []
    for proposal in proposals:
        candidate_id = proposal["candidate_id"]
        if candidate_id not in corrections:
            raise ValueError(f"Correction JSON is missing {candidate_id}")
        box = corrections[candidate_id].get("bbox") if isinstance(corrections[candidate_id], dict) else None
        if (not isinstance(box, list) or len(box) != 4
                or any(not isinstance(value, (int, float)) for value in box)):
            raise ValueError(f"{candidate_id}.bbox must be [x, y, width, height]")
        x, y, box_width, box_height = [int(round(value)) for value in box]
        if x < 0 or y < 0 or box_width <= 0 or box_height <= 0 or x + box_width > width or y + box_height > height:
            raise ValueError(f"{candidate_id}.bbox is outside the video frame")
        validated.append({"candidate_id": candidate_id, "bbox": [x, y, box_width, box_height],
                          "center": [x + box_width // 2, y + box_height // 2], "source": "manual_correction"})
    return validated


def _resource_snapshot() -> dict[str, float | int | None]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports ru_maxrss in KiB. Keep Linux proc peak as the preferred value.
    peak_kib: int | None = None
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                peak_kib = int(line.split()[1])
                break
    except OSError:
        pass
    if peak_kib is None:
        peak_kib = int(usage.ru_maxrss)
    return {"peak_rss_kib": peak_kib, "process_cpu_seconds": float(usage.ru_utime + usage.ru_stime)}


def _draw_review(frame: np.ndarray, proposals: list[dict[str, Any]], corrections: list[dict[str, Any]]) -> np.ndarray:
    review = frame.copy()
    corrected_by_id = {item["candidate_id"]: item for item in corrections}
    colors = [(0, 255, 0), (255, 0, 0), (0, 165, 255)]
    for index, proposal in enumerate(proposals):
        selected = corrected_by_id.get(proposal["candidate_id"], proposal)
        x, y, width, height = selected["bbox"]
        color = colors[index]
        cv2.rectangle(review, (x, y), (x + width, y + height), color, 3)
        cx, cy = selected["center"]
        cv2.drawMarker(review, (cx, cy), color, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
        label = f"{proposal['candidate_id']}" + (" MANUAL" if proposal["candidate_id"] in corrected_by_id else "")
        scale = 0.43 if len(label) < 16 else 0.34
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        label_y = max(text_height + 8, y - 5)
        cv2.rectangle(review, (x, label_y - text_height - 7),
                      (min(review.shape[1] - 1, x + text_width + 8), label_y + 3), (18, 24, 32), -1)
        cv2.putText(review, label, (x + 4, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, 1, cv2.LINE_AA)
    return review


def detect_initial_cups(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    scan_start_seconds: float = 2.5,
    scan_end_seconds: float = 15.0,
    sample_interval_seconds: float = 0.2,
    correction_path: str | Path | None = None,
) -> dict[str, Any]:
    """Find a temporally stable three-cup initialization and write review artifacts."""
    if sample_interval_seconds <= 0 or scan_start_seconds < 0 or scan_end_seconds <= scan_start_seconds:
        raise ValueError("Require positive sample interval and scan_end_seconds > scan_start_seconds >= 0")
    info = read_video_info(video_path)
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    start_clock = time.perf_counter()
    start_cpu = time.process_time()
    stride = max(1, round(sample_interval_seconds * info.fps))
    first_index = round(scan_start_seconds * info.fps)
    end_index = min(info.frame_count - 1, round(scan_end_seconds * info.fps))
    capture = open_video(video_path)
    capture.set(cv2.CAP_PROP_POS_FRAMES, first_index)
    window: deque[FrameCandidates] = deque(maxlen=5)
    reference_frame: np.ndarray | None = None
    chosen_window: tuple[FrameCandidates, ...] | None = None
    decoded = 0
    frame_index = first_index
    try:
        while frame_index <= end_index:
            ok, frame = capture.read()
            if not ok:
                break
            decoded += 1
            if (frame_index - first_index) % stride == 0:
                sample = FrameCandidates(frame_index, frame_index / info.fps,
                                         tuple(detect_frame_candidates(frame)))
                window.append(sample)
                if len(window) == window.maxlen and _is_stable_window(tuple(window)):
                    chosen_window = tuple(window)
                    reference_frame = frame.copy()
                    break
            frame_index += 1
    finally:
        capture.release()
    elapsed = max(time.perf_counter() - start_clock, 1e-9)
    cpu_elapsed = max(time.process_time() - start_cpu, 0.0)
    peak = _resource_snapshot()

    if chosen_window is None or reference_frame is None:
        raise ValueError(
            f"Could not find five consecutive stable samples with exactly three cup candidates "
            f"between {scan_start_seconds:.2f}s and {scan_end_seconds:.2f}s. "
            "No identities were assigned. Try reviewing a wider scan range or correcting the detector ROI."
        )
    proposals = _consensus_boxes(chosen_window)
    corrections = _read_corrections(correction_path, proposals, info.width, info.height)
    review_path = out / "cup_detection_review.jpg"
    report_path = out / "cup_detection_review.json"
    template_path = out / "cup_corrections.template.json"
    review = _draw_review(reference_frame, proposals, corrections)
    if not cv2.imwrite(str(review_path), review):
        raise OSError(f"Could not write detection review image: {review_path}")
    template = {
        "video": info.filename,
        "instructions": "Edit each bbox as [x, y, width, height], then rerun with --corrections PATH. These candidates are anonymous; no CUP_A/B/C identities are assigned in Milestone 1.",
        "corrections": {proposal["candidate_id"]: {"bbox": proposal["bbox"]} for proposal in proposals},
    }
    template_path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
    report: dict[str, Any] = {
        "application": "THIMBLE AI",
        "milestone": "1 - multi-frame automatic cup detection and manual correction",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "video": info.to_dict(),
        "detector": {
            "method": "HSV low-saturation/high-value segmentation restricted to the observed central blue playfield, contour geometry filters, and five-sample spatial stability consensus",
            "pixel_thresholds": {"hsv_saturation_max_inclusive": 105, "hsv_value_min_inclusive": 105},
            "contour_filters": {"area_min_fraction_of_frame": 0.004, "width_fraction_min": 0.055,
                                "width_fraction_max": 0.40, "height_fraction_min": 0.065,
                                "height_fraction_max": 0.24, "bbox_aspect_min": 0.45,
                                "bbox_aspect_max": 1.35},
            "machine_learning_used": False,
            "scan_start_seconds": scan_start_seconds,
            "scan_end_seconds": scan_end_seconds,
            "sample_interval_seconds": stride / info.fps,
            "stable_window_frames": [sample.frame_index for sample in chosen_window],
            "stable_window_timestamps_seconds": [sample.timestamp_seconds for sample in chosen_window],
            "roi_fraction_xyxy": [0.07, 0.34, 0.91, 0.63],
            "candidate_count": len(proposals),
        },
        "automatic_proposals": proposals,
        "manual_corrections": corrections,
        "confirmation_status": "manual_corrections_applied" if corrections else "needs_user_confirmation",
        "identity_assignment": "none; candidates are anonymous initial regions",
        "resources": {
            "elapsed_seconds": round(elapsed, 4),
            "frames_decoded": decoded,
            "sampled_frames_analyzed": len(chosen_window),
            "processing_frames_per_second": round(decoded / elapsed, 3),
            "process_cpu_seconds": round(cpu_elapsed, 4),
            "process_cpu_percent_of_one_core": round(cpu_elapsed / elapsed * 100.0, 2),
            "peak_rss_kib": peak["peak_rss_kib"],
        },
        "artifacts": {"review_image": str(review_path.resolve()), "report": str(report_path.resolve()),
                      "correction_template": str(template_path.resolve())},
        "limitations": [
            "This milestone detects and reviews initial cup regions only; it does not track identities or estimate identity confidence.",
            "Detection confidence is temporal support across the stable initialization samples, not a calibrated probability of correctness.",
            "The color and playfield thresholds are calibrated to the supplied video and may need review for other games or themes.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
