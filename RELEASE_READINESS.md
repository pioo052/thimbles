# THIMBLE AI — Milestone 12 Release Readiness

**Disposition: controlled prototype only; not production-ready for general game compatibility.** The local desktop UI and full pipeline ran successfully on the supplied recording. Important detector and identity-tracking limitations remain and are listed below.

## What passed

- The UI validates a supported video by extension and OpenCV metadata/decode, stages a byte-preserving copy under a unique run directory, and requires user confirmation of the initial anonymous cup-to-permanent-ID mapping.
- The full M1 → initialization → M4 → M6 → M7 → M8 → M5 export → M9 → M10 flow completed on the supplied recording. Each stage consumed the per-run artifacts produced by the prior stage.
- Errors are reported as failures. The report is written last, and history only lists runs with a final report. An interrupted run may leave intermediate artifacts but is not listed as completed. A failed UI run requires a fresh upload/run directory for retry.
- The annotated export decoded as 588×1280 at 21 FPS, contained 1,216 frames for the tracked source range, preserved source audio, and passed the exporter's frame, resolution, frame-rate, audio-sync, and source-hash checks. Measured audio/video duration delta: 0.0174 seconds.
- Original and staged source hashes matched: `5d4ba88fce2006bb3066cf3e0711316ea1b7cc1a7f952b077e6cecec3a26531e`.
- Invalid extensions and undecodable media are rejected. Upload staging and partial-run history behavior have automated tests.
- UI report rendering, annotated playback, initial cup confirmation, and live layout were smoke-checked under Xvfb. CUP_A/B/C use green, blue, and orange.
- No prior M1–M10 output was rewritten by the UI pipeline. Runtime output is isolated in `output/ui_runs/<run-id>/`.

## Real-video validation

### Supplied thimble recording

`thimbles_trick(720p).mp4` is the only available actual thimble-game recording found. It is 588×1280, 21 FPS, 1,284 frames, about 61.14 seconds.

- M1 found a stable set of three initial cup proposals. The UI required a candidate-to-ID confirmation before tracking.
- M6 processed all 1,284 frames in the UI run. It recorded 72 VISIBLE frames with two spheres, 1,196 NOT_VISIBLE frames, and 16 UNCERTAIN frames. This is detector output, not manual ground truth for every frame. Total game sphere count remains unknown.
- The separately manually reviewed M6 reference set for this recording has 10 frames: 10 true positives, 0 false positives, 0 false negatives, precision 1.0 and recall 1.0 at IoU 0.3. This is sparse reference performance and must not be read as whole-video accuracy.
- M7 produced 136 accepted frame-level association records and 27 unresolved records. Persistent links in this run are BALL_001 → CUP_A and BALL_002 → CUP_C.
- M8 recorded 0 identity switches, 0 original-video recovery events, and 54 unresolved identity intervals. No identity recovery is claimed for the original recording.
- M9 has confirmed final cup records for CUP_A, CUP_B, and CUP_C. M8 says both tracked balls are OCCLUDED at the final frame. The report gives cup positions only and no hidden ball coordinates.
- Manually reviewed no-visible sphere references in the original clip include frames 68 and 92 before reveal and frames 174, 180, and 190 during/after hiding. The full M11 M6 run's long NOT_VISIBLE span remains detector output rather than exhaustive manual review.

### Other available media

Two unrelated Digital Club videos were successfully opened for metadata validation: 1364×620 at 30 FPS and 1316×676 at 30 FPS. They are not thimble-game recordings; the cup/ball pipeline was not treated as validated on them. Duplicate copies of those files were present. No separate one-sphere game recording was available.

## Synthetic-test results

Synthetic tests are distinct from the real-video results above. They cover generated OpenCV frames and short generated AVI inputs, including zero/one/two candidate counts, one-sphere association, one- and three-ball report structures, ambiguous evidence, recovery gating, small 96×72/12-FPS upload metadata, invalid media, and partial-run handling. These tests do not establish performance on another real game or layout.

## Audit findings and remaining limitations

- Cup detection is tuned to the supplied game's blue playfield and silver cup appearance. The cup tracker and exporter require exactly CUP_A, CUP_B, and CUP_C. Other cup counts and layouts are unsupported until separately validated.
- Sphere detection uses a fixed gameplay search region and radius range. Visible spheres outside it can be missed.
- M7 groups contiguous association evidence by cup, and M8 creates a persistent ball track per association event. Multiple spheres assigned to the same cup in one event are not reliably split into separate persistent ball IDs. M8's ball-track count is not a guaranteed game sphere count.
- Initial association depends on unique lifted-cup geometry and is not a general-purpose ball-to-container association method.
- The M8 uncertainty intervals remain unresolved. The UI preserves those intervals and does not treat them as successful recovery.
- New uploads do not have manual M6/M7/M8 ground-truth references. The UI writes explicit unreviewed UNCERTAIN reference samples; no new-upload accuracy metric is claimed.
- Cup IDs were not seen to change in the supplied run, but the extensive M4/M8 uncertain intervals mean this is not a proof of error-free identity through all occlusions.
- UI progress is stage-level, not frame-level. There is no graceful cancel button; closing the app can interrupt a worker. Such a run should remain incomplete in history because its final report is not committed.
- No installer or standalone binary is built. This is a source-run Linux desktop prototype.

## Test and resource results

- Complete suite: **51 tests passed**, 1.023 seconds in the final run.
- Full UI pipeline on the supplied video: **100.23 seconds elapsed**, **220.25 CPU-seconds** (about 220% of one logical core on average), **166,700 KiB peak RSS** (about 162.8 MiB).
- M4 cup tracking: 1,216 frames, 23.995 FPS, 108,044 KiB reported peak RSS.
- M6 detection: 1,284 frames, 68.577 FPS, 142,444 KiB reported peak RSS.
- M8 ball identity: 255.357 FPS, 166,700 KiB reported peak RSS.
- M5 export: 52.339 FPS, 21 FPS output, 1,216 decoded frames, 16.7 ms audio/video duration delta.
- Peak RAM is comfortably below 4 GB for the tested recording. Larger inputs and codecs were not stress-tested.

## Dependencies and launch

Tested with Python 3.14.10, NumPy 2.5.5, OpenCV 5.1.0.95, Tk 8.6, and FFmpeg/ffprobe 9.1. Tkinter is part of the Python standard library; FFmpeg and ffprobe are system executables used by export.

```bash
python3.14 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python thimble_ai_ui.py
```

Run the complete test suite with:

```bash
source venv/bin/activate
python -m unittest discover -s tests -v
```

## Release file hygiene

Keep `output/` (uploaded copies, intermediate JSONL, evidence crops, reports, screenshots, and exports), `venv/`, and Python bytecode out of a source release. `.gitignore` excludes these runtime and environment artifacts. Keep the milestone CLI runners and algorithm tests: they remain useful for stage-level diagnosis and validation.

## Screenshots and current run artifacts

- [Initial cup identity confirmation UI](output/ui_runs/20261226_033127_59683ba0/analysis/ui_initial_cup_confirmation.png)
- [Analysis results and annotated playback UI](output/ui_runs/20261226_033127_59683ba0/analysis/ui_screenshot.png)
- [Full analysis report](output/ui_runs/20261226_033127_59683ba0/analysis/analysis_report.json)
- [Annotated video](output/ui_runs/20261226_033127_59683ba0/annotated_video/thimble_ai_annotated.mp4)
