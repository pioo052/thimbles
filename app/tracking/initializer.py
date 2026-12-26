"""Create a confirmed permanent-identity initialization from Milestone 1 output."""

from __future__ import annotations

import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from .identity_registry import CUP_COLORS, CUP_IDS, CupIdentity, CupIdentityRegistry


def build_initialization_data(
    detection_report: dict[str, Any],
    *,
    detection_report_path: str | Path,
    correction_template_path: str | Path,
    confirmation_note: str,
) -> dict[str, Any]:
    """Bind the confirmed anonymous candidates to permanent IDs exactly once."""
    if not confirmation_note.strip():
        raise ValueError("A user confirmation note is required before permanent IDs are created")
    proposals = detection_report.get("automatic_proposals")
    if not isinstance(proposals, list) or len(proposals) != 3:
        raise ValueError("Detection report must contain exactly three automatic proposals")
    if detection_report.get("video", {}).get("width", 0) <= 0:
        raise ValueError("Detection report is missing valid video metadata")
    frame_indices = detection_report.get("detector", {}).get("stable_window_frames", [])
    timestamps = detection_report.get("detector", {}).get("stable_window_timestamps_seconds", [])
    if not frame_indices or len(frame_indices) != len(timestamps):
        raise ValueError("Detection report is missing aligned initialization frames and timestamps")

    proposal_by_id = {proposal.get("candidate_id"): proposal for proposal in proposals}
    if len(proposal_by_id) != 3 or set(proposal_by_id) != {"CANDIDATE_1", "CANDIDATE_2", "CANDIDATE_3"}:
        raise ValueError("Detection candidates must be unique CANDIDATE_1 through CANDIDATE_3")

    manual_by_candidate = {
        item["candidate_id"]: item for item in detection_report.get("manual_corrections", [])
    }
    # Candidate names were assigned in the visually confirmed Milestone 1
    # initialization. This is a one-time binding; later box coordinates never
    # change an identity and no runtime position-based reassociation exists.
    tracks: list[dict[str, Any]] = []
    registry_tracks: list[CupIdentity] = []
    for candidate_number, cup_id in enumerate(CUP_IDS, start=1):
        candidate_id = f"CANDIDATE_{candidate_number}"
        proposal = proposal_by_id[candidate_id]
        correction = manual_by_candidate.get(candidate_id)
        selected = correction if correction is not None else proposal
        bbox = tuple(int(value) for value in selected["bbox"])
        x, y, width, height = bbox
        center = tuple(int(value) for value in selected.get("center", [x + width // 2, y + height // 2]))
        color = CUP_COLORS[cup_id]
        source = "manual_correction" if correction is not None else "automatic_detection_user_confirmed"
        tracks.append({
            "id": cup_id,
            "source_candidate_id": candidate_id,
            "color": {"name": color["name"], "hex": color["hex"], "bgr": list(color["bgr"])},
            "bbox_xywh": list(bbox),
            "center_xy": list(center),
            "initialization_frame_index": int(frame_indices[-1]),
            "initialization_timestamp_seconds": float(timestamps[-1]),
            "confirmation_status": "user_confirmed",
            "confirmation_note": confirmation_note,
            "bbox_source": source,
        })
        registry_tracks.append(CupIdentity(cup_id, bbox, center, color["name"], color["hex"]))

    # Validate the same permanent identities through the registry used for
    # future explicit-ID geometry updates.
    CupIdentityRegistry(registry_tracks)
    video = detection_report["video"]
    return {
        "schema_version": 1,
        "application": "THIMBLE AI",
        "milestone": "2 - permanent cup identities",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "identity_mapping": "CANDIDATE_1/2/3 from the user-confirmed initialization are bound once to CUP_A/B/C; IDs are track keys and do not derive from later screen position.",
        "confirmation": {"status": "user_confirmed", "note": confirmation_note},
        "sources": {
            "detection_report": str(Path(detection_report_path).resolve()),
            "correction_template": str(Path(correction_template_path).resolve()),
            "video": video["path"],
        },
        "video": {
            "filename": video["filename"],
            "width": int(video["width"]),
            "height": int(video["height"]),
            "fps": float(video["fps"]),
            "frame_count": int(video["frame_count"]),
            "duration_seconds": float(video["duration_seconds"]),
        },
        "initialization": {
            "frame_index": int(frame_indices[-1]),
            "timestamp_seconds": float(timestamps[-1]),
            "evidence_frames": [int(index) for index in frame_indices],
            "evidence_timestamps_seconds": [float(timestamp) for timestamp in timestamps],
        },
        "tracks": tracks,
        "tracking_started": False,
        "limitations": [
            "Permanent IDs are initialized only; no movement, crossing, or occlusion tracking is implemented in Milestone 2.",
            "The one-time candidate-to-ID mapping is not evidence of visual distinction between the otherwise similar cups.",
        ],
    }


def _read_frame(video_path: str | Path, frame_index: int) -> Any:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open source video for preview: {video_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not read initialization frame {frame_index}")
        return frame
    finally:
        capture.release()


def render_initialization_preview(frame: Any, tracks: list[dict[str, Any]]) -> Any:
    preview = frame.copy()
    for track in tracks:
        x, y, width, height = track["bbox_xywh"]
        color = tuple(track["color"]["bgr"])
        cv2.rectangle(preview, (x, y), (x + width, y + height), color, 4)
        center = tuple(track["center_xy"])
        cv2.drawMarker(preview, center, color, cv2.MARKER_CROSS, 22, 3, cv2.LINE_AA)
        label = track["id"]
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        label_y = max(text_height + 10, y - 8)
        cv2.rectangle(preview, (x, label_y - text_height - 10),
                      (x + text_width + 14, label_y + 5), (18, 24, 32), -1)
        cv2.putText(preview, label, (x + 7, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2, cv2.LINE_AA)
    return preview


def initialize_tracks(
    detection_report_path: str | Path,
    correction_template_path: str | Path,
    output_dir: str | Path,
    *,
    confirmation_note: str,
) -> dict[str, Any]:
    """Write initial_tracks.json and a color-coded one-frame preview."""
    started = time.perf_counter()
    started_cpu = time.process_time()
    report_path = Path(detection_report_path).expanduser()
    template_path = Path(correction_template_path).expanduser()
    detection_report = json.loads(report_path.read_text(encoding="utf-8"))
    # Read the correction template as a source artifact and validate it belongs
    # to the same video. Never write into either Milestone 1 input file.
    correction_template = json.loads(template_path.read_text(encoding="utf-8"))
    if correction_template.get("video") != detection_report.get("video", {}).get("filename"):
        raise ValueError("Correction template and detection report refer to different videos")
    data = build_initialization_data(
        detection_report,
        detection_report_path=report_path,
        correction_template_path=template_path,
        confirmation_note=confirmation_note,
    )
    video_path = data["sources"]["video"]
    frame = _read_frame(video_path, data["initialization"]["frame_index"])
    preview = render_initialization_preview(frame, data["tracks"])
    output = Path(output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    preview_path = output / "initialization_preview.jpg"
    init_path = output / "initial_tracks.json"
    if not cv2.imwrite(str(preview_path), preview):
        raise OSError(f"Could not write initialization preview: {preview_path}")
    data["artifacts"] = {"initial_tracks": str(init_path.resolve()), "preview": str(preview_path.resolve())}
    elapsed = max(time.perf_counter() - started, 1e-9)
    cpu_seconds = max(time.process_time() - started_cpu, 0.0)
    peak_rss_kib: int | None = None
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                peak_rss_kib = int(line.split()[1])
                break
    except OSError:
        pass
    if peak_rss_kib is None:
        peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    data["execution"] = {
        "elapsed_seconds": round(elapsed, 4),
        "process_cpu_seconds": round(cpu_seconds, 4),
        "process_cpu_percent_of_one_core_for_operation": round(cpu_seconds / elapsed * 100.0, 2),
        "peak_rss_kib": peak_rss_kib,
    }
    init_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data
