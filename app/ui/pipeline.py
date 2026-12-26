"""Per-upload orchestration for the existing THIMBLE AI milestone modules."""

from __future__ import annotations

import json
import resource
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2

from app.detection.ball_detector import run_visible_ball_detection
from app.detection.cup_detector import detect_initial_cups
from app.tracking.analysis_engine import _draw_review, build_analysis_report
from app.tracking.ball_association import run_initial_ball_association
from app.tracking.ball_identity_tracker import run_ball_identity_tracking
from app.tracking.final_cup_analysis import _annotate, build_final_results, _load_jsonl
from app.tracking.hybrid_tracker import track_video
from app.tracking.identity_registry import CUP_COLORS, CUP_IDS
from app.tracking.initializer import build_initialization_data, render_initialization_preview
from app.video.export_tracking import export_annotated_tracking
from app.video.video_loader import SUPPORTED_EXTENSIONS, read_video_info


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = PROJECT_ROOT / "output/ui_runs"


def inspect_upload(path: str | Path) -> dict[str, Any]:
    """Validate extension and decodability using the existing video inspector."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ValueError("The selected path is not a file.")
    if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported video type {source.suffix or '(none)'}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.")
    return read_video_info(source).to_dict()


def stage_upload(path: str | Path, root: str | Path = RUNS_ROOT) -> tuple[Path, Path, dict[str, Any]]:
    """Copy a validated upload to a fresh run folder, never over the source."""
    source = Path(path).expanduser().resolve()
    metadata = inspect_upload(source)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{stamp}_{uuid.uuid4().hex[:8]}"
    run_dir = Path(root).expanduser().resolve() / run_id
    source_dir = run_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=False)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", source.name) or "uploaded_video" + source.suffix
    target = source_dir / safe_name
    shutil.copy2(source, target)
    # Confirm the staged copy decodes too; errors must be visible before analysis.
    staged_metadata = inspect_upload(target)
    if any(staged_metadata[key] != metadata[key] for key in ("width", "height", "fps", "frame_count")):
        raise ValueError("The staged upload metadata differs from the selected source.")
    return run_dir, target, metadata


def prepare_initial_cup_review(video_path: Path, run_dir: Path,
                               correction_path: Path | None = None) -> dict[str, Any]:
    """Run existing M1 proposals and return artifacts for explicit user review."""
    output = run_dir / "milestone_1"
    report = detect_initial_cups(video_path, output, correction_path=correction_path)
    return {
        "detection_report": output / "cup_detection_review.json",
        "correction_template": output / "cup_corrections.template.json",
        "review_image": output / "cup_detection_review.jpg",
        "candidate_ids": [item["candidate_id"] for item in report["automatic_proposals"]],
        "video": report["video"],
    }


def _make_initialization(review: dict[str, Any], run_dir: Path,
                         candidate_to_cup: dict[str, str]) -> Path:
    if set(candidate_to_cup) != {"CANDIDATE_1", "CANDIDATE_2", "CANDIDATE_3"}:
        raise ValueError("All three initial candidates need a permanent cup identity.")
    if set(candidate_to_cup.values()) != set(CUP_IDS):
        raise ValueError("Choose each permanent cup ID exactly once.")
    data = build_initialization_data(
        json.loads(review["detection_report"].read_text(encoding="utf-8")),
        detection_report_path=review["detection_report"],
        correction_template_path=review["correction_template"],
        confirmation_note="User reviewed the automatic cup preview and confirmed the candidate-to-ID mapping in THIMBLE AI.",
    )
    mapped = []
    for track in data["tracks"]:
        cup_id = candidate_to_cup[track["source_candidate_id"]]
        color = CUP_COLORS[cup_id]
        track = dict(track)
        track["id"] = cup_id
        track["color"] = {"name": color["name"], "hex": color["hex"], "bgr": list(color["bgr"])}
        mapped.append(track)
    data["tracks"] = sorted(mapped, key=lambda item: CUP_IDS.index(item["id"]))
    data["confirmation"]["candidate_to_cup_id"] = candidate_to_cup
    init_dir = run_dir / "product_1"
    init_dir.mkdir(parents=True, exist_ok=True)
    init_path = init_dir / "initial_tracks.json"
    preview_path = init_dir / "initialization_preview.jpg"
    cap = cv2.VideoCapture(data["sources"]["video"])
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(data["initialization"]["frame_index"]))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError("Could not decode the confirmed initialization frame.")
    if not cv2.imwrite(str(preview_path), render_initialization_preview(frame, data["tracks"])):
        raise OSError("Could not write the initialization preview.")
    data["artifacts"] = {"initial_tracks": str(init_path.resolve()), "preview": str(preview_path.resolve())}
    init_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return init_path


def _write_reference_templates(run_dir: Path, frame_count: int) -> tuple[Path, Path, Path]:
    """Write explicitly unreviewed references; these are not ground truth."""
    sample_frames = sorted({0, max(0, frame_count // 4), max(0, frame_count // 2),
                            max(0, (3 * frame_count) // 4), frame_count - 1})
    reference_path = run_dir / "milestone_6_reference_set.json"
    reference_path.write_text(json.dumps({
        "schema_version": 1,
        "frames": [{"frame_index": index, "reference_state": "UNCERTAIN",
                    "visible_sphere_boxes_xywh": [],
                    "review_note": "Not manually reviewed in this run; sample is included only to produce an inspection montage, not as ground truth."}
                   for index in sample_frames],
        "limitations": ["No manual ball ground-truth labels were supplied for this upload.",
                        "All sample references are UNCERTAIN and excluded from precision/recall."]
    }, indent=2) + "\n", encoding="utf-8")
    m7_review = run_dir / "milestone_7_manual_review.json"
    m7_review.write_text(json.dumps({"review_method": "No manual association labels supplied for this upload.",
                                     "frames": [], "limitations": ["Association validation is algorithm evidence only."]}, indent=2) + "\n", encoding="utf-8")
    m8_review = run_dir / "milestone_8_manual_review.json"
    m8_review.write_text(json.dumps({"review_method": "No manual identity review labels supplied for this upload.",
                                     "frames": [], "limitations": ["Identity validation is not claimed without manual labels."]}, indent=2) + "\n", encoding="utf-8")
    return reference_path, m7_review, m8_review


def run_uploaded_video_pipeline(
    run_dir: Path,
    video_path: Path,
    review: dict[str, Any],
    candidate_to_cup: dict[str, str],
    progress: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Run existing detection/tracking/analysis modules into this run only."""
    pipeline_started = time.perf_counter()
    pipeline_cpu_started = time.process_time()
    notify = progress or (lambda _message, _percent: None)
    init_path = _make_initialization(review, run_dir, candidate_to_cup)

    notify("Tracking permanent cup identities…", 14)
    m4_dir = run_dir / "milestone_4"
    cup_summary = track_video(init_path, m4_dir)

    notify("Detecting visible spheres…", 35)
    info = read_video_info(video_path)
    m6_dir = run_dir / "milestone_6"
    reference, m7_manual, m8_manual = _write_reference_templates(run_dir, info.frame_count)
    m6_summary = run_visible_ball_detection(video_path, m6_dir, reference,
                                            start_frame=0, end_frame=info.frame_count - 1)

    notify("Checking initial ball-to-cup associations…", 58)
    m7_dir = run_dir / "milestone_7"
    m7_summary = run_initial_ball_association(
        video_path, init_path, m6_dir / "ball_detections.jsonl", reference, m7_manual,
        m4_dir / "tracking.jsonl", m7_dir,
    )

    notify("Following persistent ball identities…", 69)
    m8_dir = run_dir / "milestone_8"
    m8_summary = run_ball_identity_tracking(
        video_path, init_path, m4_dir / "tracking.jsonl", m6_dir / "ball_detections.jsonl",
        m7_dir / "initial_ball_associations.json", m8_manual, m8_dir,
    )

    notify("Exporting annotated cup video…", 82)
    m5_dir = run_dir / "annotated_video"
    export = export_annotated_tracking(m4_dir, m5_dir)

    notify("Combining evidence and writing report…", 94)
    m9_dir = run_dir / "milestone_9"
    m9_dir.mkdir(parents=True, exist_ok=True)
    ball_links: dict[str, list[dict[str, Any]]] = {}
    for track in m8_summary.get("ball_tracks", []):
        ball_links.setdefault(track["initial_cup_id"], []).append({
            "ball_id": track["ball_id"],
            "association_event_id": track.get("association_event_id"),
            "initial_association_frames": track.get("source_frame_range_of_initial_visible_association"),
            "initial_association_evidence_frames": track.get("association_evidence_frames"),
        })
    cup_records = _load_jsonl(m4_dir / "tracking.jsonl")
    final_frame, cup_results = build_final_results(cup_records, ball_links)
    for item in cup_results:
        position = item.get("screen_position")
        if not position:
            continue
        center_x = float(position["center_xy"][0])
        position["screen_region"] = ("left" if center_x < info.width / 3 else
                                     "center" if center_x < 2 * info.width / 3 else "right")
    m8_records = _load_jsonl(m8_dir / "ball_identity_tracking.jsonl")
    last_m8 = next((row for row in reversed(m8_records) if row["frame_index"] == final_frame), {})
    ball_states = {row["ball_id"]: row.get("state", "UNKNOWN") for row in last_m8.get("tracks", [])}
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, final_frame)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"Could not decode final source frame {final_frame}.")
    m9_preview = m9_dir / "final_cup_review.jpg"
    if not cv2.imwrite(str(m9_preview), _annotate(frame, final_frame, cup_results, ball_states)):
        raise OSError("Could not write final cup review image.")
    m9_report = {
        "schema_version": 1,
        "application": "THIMBLE AI",
        "milestone": "9 - final cup identification",
        "source_video": str(video_path),
        "final_frame_index": final_frame,
        "final_timestamp_seconds": final_frame / info.fps,
        "ball_to_original_cup_associations": [
            {"ball_id": item["ball_id"], "cup_id": cup_id}
            for cup_id, items in sorted(ball_links.items()) for item in items
        ],
        "results": cup_results,
        "ball_visibility_at_final_frame": {"states": ball_states,
                                            "visible_ball_coordinates_reported": False,
                                            "interpretation": "Ball state is separate from final cup position; hidden positions are not inferred."},
        "review_image": str(m9_preview.resolve()),
    }
    m9_path = m9_dir / "final_cup_results.json"
    m9_path.write_text(json.dumps(m9_report, indent=2) + "\n", encoding="utf-8")
    analysis_paths = {
        "cup_tracking_jsonl": m4_dir / "tracking.jsonl",
        "cup_tracking_summary": m4_dir / "tracking_summary.json",
        "ball_detection_jsonl": m6_dir / "ball_detections.jsonl",
        "ball_detection_summary": m6_dir / "ball_detection_summary.json",
        "initial_associations": m7_dir / "initial_ball_associations.json",
        "ball_identity_jsonl": m8_dir / "ball_identity_tracking.jsonl",
        "ball_identity_summary": m8_dir / "ball_identity_summary.json",
        "final_cup_results": m9_path,
    }
    analysis_started = time.perf_counter()
    analysis_cpu_started = time.process_time()
    analysis_report = build_analysis_report(
        cup_summary=json.loads(analysis_paths["cup_tracking_summary"].read_text(encoding="utf-8")),
        m6_records=_load_jsonl(analysis_paths["ball_detection_jsonl"]),
        m6_summary=json.loads(analysis_paths["ball_detection_summary"].read_text(encoding="utf-8")),
        m7=json.loads(analysis_paths["initial_associations"].read_text(encoding="utf-8")),
        m8_summary=json.loads(analysis_paths["ball_identity_summary"].read_text(encoding="utf-8")),
        m8_records=m8_records,
        m9=m9_report,
        input_paths=analysis_paths,
    )
    analysis_report["processing_statistics"]["analysis_elapsed_seconds"] = round(time.perf_counter() - analysis_started, 6)
    analysis_report["processing_statistics"]["analysis_process_cpu_seconds"] = round(time.process_time() - analysis_cpu_started, 6)
    analysis_report["processing_statistics"]["analysis_peak_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    report_path = analysis_dir / "analysis_report.json"
    analysis_preview = analysis_dir / "analysis_review.jpg"
    if not cv2.imwrite(str(analysis_preview), _draw_review(cv2.imread(str(m9_preview)), analysis_report)):
        raise OSError("Could not write analysis review image.")
    summary = {
        "application": "THIMBLE AI", "milestone": "11 UI pipeline run",
        "overall_analysis_status": analysis_report["overall_analysis_status"],
        "persistent_ball_count": len(analysis_report["persistent_ball_results"]),
        "total_game_sphere_count": None,
        "analysis_report": str(report_path.resolve()),
        "analysis_review": str(analysis_preview.resolve()),
        "annotated_video": str((m5_dir / "thimble_ai_annotated.mp4").resolve()),
        "video_metadata": info.to_dict(),
        "detection_run": m6_summary.get("frame_range"),
        "manual_ground_truth_available": False,
        "annotated_video_export": export.get("export", {}),
        "pipeline_runtime_seconds": round(time.perf_counter() - pipeline_started, 4),
        "pipeline_process_cpu_seconds": round(time.process_time() - pipeline_cpu_started, 4),
        "pipeline_peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    summary_path = analysis_dir / "analysis_summary.json"
    # Commit the report last so a downstream failure cannot leave a partial run
    # looking complete in the UI's history.
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(json.dumps(analysis_report, indent=2) + "\n", encoding="utf-8")
    notify("Analysis finished.", 100)
    return {"report_path": report_path, "summary_path": summary_path,
            "review_image": analysis_preview, "annotated_video": m5_dir / "thimble_ai_annotated.mp4",
            "report": analysis_report, "summary": summary}


def discover_previous_runs(root: str | Path = RUNS_ROOT) -> list[dict[str, Any]]:
    """List completed UI runs without exposing arbitrary filesystem browsing."""
    base = Path(root)
    found: list[dict[str, Any]] = []
    if not base.is_dir():
        return found
    for report_path in sorted(base.glob("*/analysis/analysis_report.json"), reverse=True):
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            video_path = Path(str(report.get("game_video_metadata", {}).get("path", "")))
            run_dir = report_path.parents[1]
            video = run_dir / "annotated_video" / "thimble_ai_annotated.mp4"
            found.append({"run_id": run_dir.name, "report_path": report_path,
                          "video_path": video if video.is_file() else None,
                          "status": report.get("overall_analysis_status", "UNKNOWN"),
                          "source_filename": video_path.name})
        except (OSError, json.JSONDecodeError):
            continue
    return found
