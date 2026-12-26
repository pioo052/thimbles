"""Sequential annotated video export using Milestone 4 frame records."""

from __future__ import annotations

import hashlib
import itertools
import json
import resource
import shutil
import subprocess
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import cv2

from app.tracking.identity_registry import CUP_COLORS, CUP_IDS
from app.video.video_loader import open_video
from app.visualization.annotation import annotate_tracking_frame


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_json(command: list[str]) -> dict[str, Any]:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def _probe(path: Path) -> dict[str, Any]:
    return _run_json(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)])


def _groups(path: Path) -> Iterator[tuple[int, list[dict[str, Any]]]]:
    def read_records() -> Iterator[dict[str, Any]]:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)

    for frame_index, group in itertools.groupby(read_records(), key=lambda item: int(item["frame_index"])):
        yield frame_index, list(group)


def _peak_rss_kib() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _validate_records(path: Path, start: int, end: int, fps: float) -> int:
    expected_index = start
    frame_count = 0
    for frame_index, records in _groups(path):
        if frame_index != expected_index:
            raise ValueError(f"Tracking record sequence expected frame {expected_index}, received {frame_index}")
        if len(records) != 3 or {record.get("cup_id") for record in records} != set(CUP_IDS):
            raise ValueError(f"Tracking frame {frame_index} does not contain exactly CUP_A/B/C")
        for record in records:
            expected_timestamp = frame_index / fps
            if abs(float(record["timestamp_seconds"]) - expected_timestamp) > 1e-5:
                raise ValueError(f"Timestamp mismatch in frame {frame_index}, {record['cup_id']}")
            if record.get("uncertainty_status") not in {"confirmed", "UNCERTAIN"}:
                raise ValueError(f"Unsupported tracking status in frame {frame_index}")
        expected_index += 1
        frame_count += 1
    if expected_index - 1 != end:
        raise ValueError(f"Tracking records ended at frame {expected_index - 1}, expected {end}")
    return frame_count


def export_annotated_tracking(run_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Export the tracking range, mux matching source audio, and write final report."""
    started = time.perf_counter()
    started_cpu = time.process_time()
    run = Path(run_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary_path, records_path = run / "tracking_summary.json", run / "tracking.jsonl"
    if not summary_path.is_file() or not records_path.is_file():
        raise ValueError("Run directory must contain tracking_summary.json and tracking.jsonl")
    tracking = json.loads(summary_path.read_text(encoding="utf-8"))
    source_path = Path(tracking["source_video"]).expanduser().resolve()
    init_path = Path(tracking["initialization_file"]).expanduser().resolve()
    initialization = json.loads(init_path.read_text(encoding="utf-8"))
    start_frame, end_frame = [int(value) for value in tracking["processed_frame_range"]]
    source_fps = float(tracking["fps_source"])
    expected_count = int(tracking["frames_processed"])
    if end_frame - start_frame + 1 != expected_count:
        raise ValueError("Tracking summary frame range and frame count disagree")
    if _validate_records(records_path, start_frame, end_frame, source_fps) != expected_count:
        raise ValueError("Tracking records do not match the summary frame count")
    source_hash_before = _sha256(source_path)
    source_probe = _probe(source_path)
    source_streams = source_probe.get("streams", [])
    source_audio = next((stream for stream in source_streams if stream.get("codec_type") == "audio"), None)

    silent_path = output / "tracking_annotated_silent.mp4"
    final_video_path = output / "thimble_ai_annotated.mp4"
    records_frame_groups = _groups(records_path)
    expected_next = start_frame
    capture = open_video(source_path)
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
        capture.release()
        raise ValueError(f"Could not seek to tracked source frame {start_frame}")
    writer = cv2.VideoWriter(str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             source_fps, (int(initialization["video"]["width"]),
                                          int(initialization["video"]["height"])))
    if not writer.isOpened():
        capture.release()
        raise OSError("OpenCV could not open the MP4V annotated-video writer")
    trails: dict[str, deque[tuple[int, int, int]]] = {cup_id: deque(maxlen=48) for cup_id in CUP_IDS}
    state_counts: dict[str, Counter[str]] = {cup_id: Counter() for cup_id in CUP_IDS}
    confirmed_overlay_frames = 0
    uncertainty_overlay_frames = 0
    preview_frames = {start_frame, 121, 196, 202, 210, end_frame}
    preview_paths: dict[str, str] = {}
    exported_frames = 0
    try:
        for source_index, frame_records in records_frame_groups:
            if source_index != expected_next:
                raise ValueError(f"Frame record order changed during export at {source_index}")
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode source frame {source_index}")
            timestamp = source_index / source_fps
            annotated, overlay_summary = annotate_tracking_frame(frame, source_index, timestamp,
                                                                 frame_records, trails)
            writer.write(annotated)
            if overlay_summary["has_uncertainty"]:
                uncertainty_overlay_frames += 1
            else:
                confirmed_overlay_frames += 1
            for record in frame_records:
                state_counts[record["cup_id"]][record["uncertainty_status"]] += 1
            if source_index in preview_frames:
                name = {start_frame: "initial", 121: "normal_movement", 196: "crossing",
                        202: "overlap", 210: "identity_recovery", end_frame: "final"}.get(source_index, f"frame_{source_index}")
                preview_path = output / f"preview_{name}.jpg"
                if not cv2.imwrite(str(preview_path), annotated):
                    raise OSError(f"Could not write representative frame {preview_path}")
                preview_paths[name] = str(preview_path.resolve())
            expected_next += 1
            exported_frames += 1
    finally:
        capture.release()
        writer.release()
    if exported_frames != expected_count:
        raise ValueError(f"Exporter wrote {exported_frames} frames, expected {expected_count}")

    audio_muxed = False
    if source_audio is not None:
        audio_filter = f"[0:a:0]atrim=start={start_frame / source_fps:.9f},asetpts=PTS-STARTPTS[a]"
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                   "-i", str(source_path), "-i", str(silent_path),
                   "-filter_complex", audio_filter,
                   "-map", "1:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                   "-shortest", "-movflags", "+faststart", str(final_video_path)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        audio_muxed = True
    else:
        shutil.copyfile(silent_path, final_video_path)
    silent_path.unlink(missing_ok=True)

    final_probe = _probe(final_video_path)
    final_streams = final_probe.get("streams", [])
    video_stream = next((stream for stream in final_streams if stream.get("codec_type") == "video"), None)
    audio_stream = next((stream for stream in final_streams if stream.get("codec_type") == "audio"), None)
    if video_stream is None:
        raise ValueError("Final export has no decodable video stream")
    probe_fps = float(video_stream.get("avg_frame_rate", "0/1").split("/")[0]) / max(
        1.0, float(video_stream.get("avg_frame_rate", "0/1").split("/")[1]))
    if int(video_stream.get("width", 0)) != int(initialization["video"]["width"]):
        raise ValueError("Exported video width differs from source")
    if int(video_stream.get("height", 0)) != int(initialization["video"]["height"]):
        raise ValueError("Exported video height differs from source")
    if abs(probe_fps - source_fps) > 0.001:
        raise ValueError(f"Exported frame rate {probe_fps} differs from source {source_fps}")
    capture_check = cv2.VideoCapture(str(final_video_path))
    if not capture_check.isOpened():
        raise ValueError("OpenCV cannot decode the final annotated video")
    decoded_count = 0
    while capture_check.read()[0]:
        decoded_count += 1
    capture_check.release()
    if decoded_count != expected_count:
        raise ValueError(f"Final video decoded {decoded_count} frames, expected {expected_count}")
    source_hash_after = _sha256(source_path)
    if source_hash_before != source_hash_after:
        raise ValueError("Original source video hash changed during export")
    if source_audio is not None and audio_stream is None:
        raise ValueError("Source audio exists but the exported video has no audio stream")
    video_duration = float(video_stream.get("duration", expected_count / source_fps))
    audio_duration = float(audio_stream.get("duration", video_duration)) if audio_stream else None
    audio_video_duration_delta = abs(audio_duration - video_duration) if audio_duration is not None else None
    audio_sync_passed = (source_audio is None or
                         (audio_video_duration_delta is not None and audio_video_duration_delta <= 1.0 / source_fps))
    if not audio_sync_passed:
        raise ValueError(f"Trimmed audio/video duration differs by {audio_video_duration_delta:.4f}s")

    elapsed = max(time.perf_counter() - started, 1e-9)
    cpu_elapsed = max(time.process_time() - started_cpu, 0.0)
    final_report_path = output / "final_tracking_report.json"
    report = {
        "application": "THIMBLE AI",
        "milestone": "5 - annotated video export and final tracking report",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_video": {
            "path": str(source_path),
            "filename": source_path.name,
            "width": int(initialization["video"]["width"]),
            "height": int(initialization["video"]["height"]),
            "fps": source_fps,
            "frame_count": int(initialization["video"]["frame_count"]),
            "sha256_before": source_hash_before,
            "sha256_after": source_hash_after,
            "unchanged": source_hash_before == source_hash_after,
        },
        "tracking_input": {
            "run_directory": str(run),
            "tracking_summary": str(summary_path.resolve()),
            "frame_level_jsonl": str(records_path.resolve()),
            "frame_level_jsonl_sha256": _sha256(records_path),
            "processed_source_frame_range": [start_frame, end_frame],
            "processed_frames": expected_count,
        },
        "cup_statistics": {
            cup_id: {
                "color": {"name": CUP_COLORS[cup_id]["name"], "hex": CUP_COLORS[cup_id]["hex"]},
                "confirmed_frames": int(state_counts[cup_id]["confirmed"]),
                "uncertain_frames": int(state_counts[cup_id]["UNCERTAIN"]),
            } for cup_id in CUP_IDS
        },
        "tracking_statistics": {
            "total_track_frames": expected_count * len(CUP_IDS),
            "confirmed_track_frames": tracking["confirmed_track_frames"],
            "uncertain_track_frames": tracking["uncertain_track_frames"],
            "confirmed_frame_ratio": tracking["confirmed_frame_ratio"],
            "uncertain_frame_ratio": tracking["uncertain_frame_ratio"],
            "uncertainty_intervals": tracking["uncertainty_events"],
            "recovery_summary": tracking["recovery_summary"],
            "average_tracking_processing_fps": tracking["processing_fps"],
            "tracking_peak_rss_kib": tracking["peak_rss_kib"],
        },
        "export": {
            "path": str(final_video_path.resolve()),
            "codec": video_stream.get("codec_name"),
            "width": int(video_stream["width"]),
            "height": int(video_stream["height"]),
            "fps": probe_fps,
            "frame_count_written": exported_frames,
            "frame_count_decoded_for_validation": decoded_count,
            "audio_source_codec": source_audio.get("codec_name") if source_audio else None,
            "audio_output_codec": audio_stream.get("codec_name") if audio_stream else None,
            "audio_preserved": bool(audio_stream) if source_audio else False,
            "audio_muxed_with_ffmpeg": audio_muxed,
            "audio_offset_seconds": start_frame / source_fps if source_audio else None,
            "video_duration_seconds": video_duration,
            "audio_duration_seconds": audio_duration,
            "audio_video_duration_delta_seconds": audio_video_duration_delta,
            "audio_sync_validation_passed": audio_sync_passed,
            "source_frame_to_output_frame_mapping": {"source_start_frame": start_frame,
                                                      "output_start_frame": 0,
                                                      "output_frame_index_equals_source_index_minus_start": True},
            "frame_timestamp_alignment_validation_passed": True,
            "fixed_identity_colors": {
                cup_id: {"name": CUP_COLORS[cup_id]["name"], "hex": CUP_COLORS[cup_id]["hex"]}
                for cup_id in CUP_IDS
            },
            "uncertain_permanent_id_labels_suppressed": True,
            "uncertainty_visual_style": "magenta dashed box and generic UNCERTAIN label; no CUP_ID",
            "preview_frames": preview_paths,
            "overlay_frame_counts": {"frames_with_uncertainty": uncertainty_overlay_frames,
                                     "frames_with_all_three_confirmed": confirmed_overlay_frames},
            "decode_validation_passed": decoded_count == expected_count,
            "frame_rate_validation_passed": abs(probe_fps - source_fps) <= 0.001,
            "resolution_validation_passed": int(video_stream["width"]) == int(initialization["video"]["width"])
            and int(video_stream["height"]) == int(initialization["video"]["height"]),
            "source_hash_validation_passed": source_hash_before == source_hash_after,
            "elapsed_seconds": round(elapsed, 4),
            "processing_fps": round(exported_frames / elapsed, 3),
            "process_cpu_seconds": round(cpu_elapsed, 4),
            "process_cpu_percent_of_one_core": round(cpu_elapsed / elapsed * 100.0, 2),
            "peak_rss_kib": _peak_rss_kib(),
            "file_size_bytes": final_video_path.stat().st_size,
        },
        "limitations": [
            "The exported clip begins at source frame 68, the first tracked initialization frame; earlier recorder UI frames are excluded.",
            "Uncertain boxes are generic warning regions and intentionally have no permanent cup ID attached.",
            "Tracking confidence values are evidence scores, not calibrated probabilities.",
        ],
    }
    final_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
