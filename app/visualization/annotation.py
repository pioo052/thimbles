"""Frame overlays for confirmed and uncertain cup tracking records."""

from __future__ import annotations

from collections import deque
from typing import Any

import cv2
import numpy as np

from app.tracking.identity_registry import CUP_COLORS, CUP_IDS


WARNING_BGR = (255, 0, 255)


def _dashed_rectangle(image: np.ndarray, box: list[int], color: tuple[int, int, int],
                      thickness: int = 3, dash: int = 12) -> None:
    x, y, width, height = [int(value) for value in box]
    x2, y2 = x + width, y + height
    for start in range(x, x2, dash * 2):
        cv2.line(image, (start, y), (min(start + dash, x2), y), color, thickness, cv2.LINE_AA)
        cv2.line(image, (start, y2), (min(start + dash, x2), y2), color, thickness, cv2.LINE_AA)
    for start in range(y, y2, dash * 2):
        cv2.line(image, (x, start), (x, min(start + dash, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(image, (x2, start), (x2, min(start + dash, y2)), color, thickness, cv2.LINE_AA)


def _label(image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int],
           scale: float = 0.48) -> None:
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    top = max(0, y - height - 9)
    left = max(0, min(x, image.shape[1] - width - 10))
    cv2.rectangle(image, (left, top), (left + width + 8, min(image.shape[0] - 1, top + height + 8)),
                  (17, 22, 30), -1)
    cv2.putText(image, text, (left + 4, min(image.shape[0] - 2, top + height + 2)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def annotate_tracking_frame(
    frame: np.ndarray,
    frame_index: int,
    timestamp_seconds: float,
    records: list[dict[str, Any]],
    trails: dict[str, deque[tuple[int, int]]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Annotate one frame and return an audit summary of the visible overlays."""
    annotated = frame.copy()
    by_id = {record["cup_id"]: record for record in records}
    if len(records) != 3 or set(by_id) != set(CUP_IDS):
        raise ValueError(f"Frame {frame_index} must have one record for each permanent cup ID")
    confirmed_ids: list[str] = []
    uncertain_boxes = 0
    any_uncertain = any(record["uncertainty_status"] == "UNCERTAIN" for record in records)

    for cup_id in CUP_IDS:
        record = by_id[cup_id]
        x, y, width, height = [int(value) for value in record["bbox_xywh"]]
        if width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > frame.shape[1] or y + height > frame.shape[0]:
            raise ValueError(f"Frame {frame_index} has an invalid box for {cup_id}")
        center = tuple(int(round(value)) for value in record["center_xy"])
        if record["uncertainty_status"] == "UNCERTAIN":
            # Coordinates may be provisional, so show only a generic warning.
            _dashed_rectangle(annotated, [x, y, width, height], WARNING_BGR)
            cv2.drawMarker(annotated, center, WARNING_BGR, cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
            _label(annotated, "UNCERTAIN", x, y, WARNING_BGR, 0.48)
            trails[cup_id].clear()
            uncertain_boxes += 1
            continue

        color = CUP_COLORS[cup_id]["bgr"]
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 3, cv2.LINE_AA)
        cv2.drawMarker(annotated, center, color, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
        state = str(record.get("visibility_state", "visible")).upper().replace("_", " ")
        confidence = record.get("identity_confidence")
        if confidence is None:
            evidence_text = "USER CONFIRMED"
        else:
            state_short = "FLOW" if "FLOW" in state else "VISIBLE"
            evidence_text = f"E{float(confidence):.2f} {state_short}"
        _label(annotated, cup_id, x, y, color, 0.48)
        _label(annotated, evidence_text, x + 2, y + 28, color, 0.30)
        if not trails[cup_id] or trails[cup_id][-1][0] != frame_index:
            trails[cup_id].append((frame_index, center[0], center[1]))
        points = np.asarray([(point[1], point[2]) for point in trails[cup_id]], dtype=np.int32)
        if len(points) >= 2:
            cv2.polylines(annotated, [points], False, color, 2, cv2.LINE_AA)
        confirmed_ids.append(cup_id)

    header = f"SOURCE FRAME {frame_index}  |  {timestamp_seconds:.3f}s"
    _label(annotated, header, 8, 34, (245, 245, 245), 0.52)
    if any_uncertain:
        warning = "UNCERTAIN: identity evidence insufficient; permanent labels hidden"
        cv2.rectangle(annotated, (0, 42), (frame.shape[1], 76), (42, 0, 52), -1)
        cv2.putText(annotated, warning, (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255, 210, 255), 1, cv2.LINE_AA)
    return annotated, {"confirmed_ids": confirmed_ids, "uncertain_box_count": uncertain_boxes,
                       "has_uncertainty": any_uncertain}
