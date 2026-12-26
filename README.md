# THIMBLE AI

THIMBLE AI is a local Python desktop application for OpenCV-based thimble-game video inspection. It keeps cup identity, initial ball association, visible detections, final cup position, and ball visibility as separate evidence. It does not infer a hidden ball position.

## Status and scope

This is a research prototype validated against one supplied three-cup game recording. Cup detection is tuned to that recording's central blue playfield and silver cups. Ball detection uses a fixed search region and radius range. The application can analyze another file, but a successful file decode does not mean that its game layout or ball detections are supported. Review the initial cup proposals and report uncertainty carefully.

The cup tracker currently requires exactly CUP_A, CUP_B, and CUP_C. Initial ball association depends on a unique lifted-cup geometry event. Persistent ball IDs are created from contiguous cup association events; multiple balls associated with the same cup in the same event are not reliably separated into distinct persistent identities. The output's M8 ball count is therefore a count of created tracks, not a guaranteed total sphere count.

M6 records visible detections only. M6, M7, and M8 ground-truth references are recording-specific. For a new UI upload, the pipeline creates `UNCERTAIN` reference samples marked as unreviewed; they are excluded from accuracy metrics. No measured precision/recall claim is made for that upload.

## Requirements

- Linux with Python 3.14 (tested with Python 3.14.10).
- Tkinter available in that Python installation (Tk 8.6 was used here).
- OpenCV and NumPy versions pinned in `requirements.txt`.
- `ffmpeg` and `ffprobe` on `PATH` for annotated video export and audio muxing.
- About 4 GB RAM is sufficient for the tested 588×1280 recording; the full run peaked near 163 MiB of process RSS. Other formats and codecs have not all been tested.

No YOLO, PyTorch, TensorFlow, or model downloads are used.

## Installation

Create an environment and install the two Python dependencies:

```bash
python3.14 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

If `import tkinter` fails, install the operating system's Tk package for Python 3.14, then recreate or reuse the environment. The app uses `ffmpeg` and `ffprobe` as system executables; they are not Python packages.

## Launch

```bash
source venv/bin/activate
python thimble_ai_ui.py
```

### Example workflow

1. Choose a video file. THIMBLE AI validates its extension, metadata, and decodability, then copies it into a new `output/ui_runs/<run-id>/source/` folder. The chosen source is not overwritten.
2. Select **Find initial cups**. The existing M1 detector searches for a stable window with exactly three cup proposals.
3. Review the candidate preview. If a box needs correction, edit the generated `milestone_1/cup_corrections.template.json` and use **Load corrected box JSON…** to refresh the preview. Then choose a unique CUP_A/CUP_B/CUP_C mapping. Tracking does not begin until you confirm it.
4. The UI runs the existing M4, M6, M7, M8, M5, M9, and M10 modules into that run folder and shows stage progress.
5. Review the overall status, evidence frames and timestamps, cup positions, ball states, complete JSON report, and annotated video playback.
6. Open a completed item in **Previous analyses** to inspect its report and export.

Each completed UI run stores `analysis/analysis_report.json`, `analysis/analysis_summary.json`, and `analysis/analysis_review.jpg`; the annotated video is in `annotated_video/`. Intermediate milestone records are retained in their own `milestone_*` directories. Processing a new video creates a new run directory.

## Project structure

```text
app/
  detection/       cup and visible sphere detectors
  tracking/        initialization, cup tracking, association, ball identity, analysis
  video/           metadata, frame access, annotated export
  visualization/   reusable annotation drawing
  ui/              Tk desktop interface and per-upload orchestration
tests/             unittest coverage for algorithms, reports, uploads, and UI data
output/            local generated evidence and run artifacts; excluded from releases
```

The milestone command-line scripts at the project root remain available for individual stages. `tests/capture_ui_smoke.py` is an optional virtual-display screenshot helper that uses system `xwd` and ImageMagick `convert`; neither is needed to run the application.

## Command-line tools

The project also retains milestone runners. For example:

```bash
python main.py /path/to/game-video.mp4 --output output/inspection --interval 1 --max-frames 120
python -m unittest discover -s tests -v
```

## Troubleshooting

- **Video rejected or cannot be decoded:** use a supported extension (MP4, AVI, MOV, MKV, WebM, M4V, MPEG, MPG, WMV) and confirm that the installed OpenCV build has the video's codec. Re-encoding to H.264 MP4 with an existing FFmpeg installation may help:

  ```bash
  ffmpeg -i input-video -c:v libx264 -pix_fmt yuv420p -c:a aac converted.mp4
  ```

- **No stable initial three-cup proposal:** this M1 detector is tuned to one game layout. The UI reports the failure and does not create a completed analysis. Do not confirm an incorrect candidate mapping.
- **Annotated export fails:** check that both `ffmpeg` and `ffprobe` are on `PATH` and can read the uploaded file.
- **Tk cannot open a display:** launch the application from a graphical desktop session. A headless SSH shell needs a configured display server to show the desktop UI.
- **Long processing time:** cup tracking, ball detection, identity tracking, and export process frames sequentially. The UI reports stage changes; its progress percentage is stage-level, not a per-frame estimate.
- **Uncertain ball identity or no final ball position:** retain the uncertainty. A cup's final position is not direct visual evidence that a hidden ball is inside it.
- **No precision/recall for a new upload:** the UI does not synthesize labels. Create and manually review a separate reference set before reporting accuracy.

## Validation and release checklist

Run the full suite:

```bash
source venv/bin/activate
python -m unittest discover -s tests -v
```

Before distributing a build, check that Tkinter and FFmpeg are available, run the suite, process a real game recording, decode the annotated output, inspect uncertainty labels and the report, and confirm that the source video remains unchanged. Test other game layouts and sphere counts with manually reviewed references before claiming compatibility.

The repository's `output/` directory contains generated recordings, source crops, reports, screenshots, and annotated exports. It is ignored by `.gitignore` and should not be bundled as application source. The user's original project outputs remain available locally.
