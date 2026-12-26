"""Capture a local Tk UI smoke screenshot when run under a virtual display."""

import json
import subprocess
import sys
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ui.desktop import ThimbleApp
from app.ui.pipeline import discover_previous_runs


XWD = Path("/tmp/thimble_ai_ui_smoke.xwd")


def capture(root: tk.Tk, image_path: Path) -> None:
    root.update_idletasks()
    root.update()
    subprocess.run(["xwd", "-root", "-silent", "-out", str(XWD)], check=True)
    subprocess.run(["convert", str(XWD), str(image_path)], check=True)


def main() -> None:
    runs = [item for item in discover_previous_runs() if item.get("video_path")]
    if not runs:
        raise RuntimeError("No completed UI run with an annotated video was found.")
    run = runs[0]
    report_path = run["report_path"]
    video_path = run["video_path"]
    image_path = report_path.parent / "ui_screenshot.png"
    review_path = report_path.parents[1] / "milestone_1/cup_detection_review.jpg"
    root = tk.Tk()
    app = ThimbleApp(root)
    m1 = json.loads((report_path.parents[1] / "milestone_1/cup_detection_review.json").read_text(encoding="utf-8"))
    app.run_dir = report_path.parents[1]
    app.video_path = Path(m1["video"]["path"])
    app.metadata = m1["video"]
    app.metadata_var.set(f"{m1['video']['filename']}   ·   {m1['video']['width']}×{m1['video']['height']}   ·   "
                         f"{m1['video']['fps']:.2f} FPS   ·   {m1['video']['frame_count']} frames")
    app.start_button.configure(state="normal", text="Find initial cups")
    app.status_var.set("Review the M1 cup preview and confirm the initial permanent ID mapping.")
    review = {"review_image": review_path,
              "candidate_ids": ["CANDIDATE_1", "CANDIDATE_2", "CANDIDATE_3"]}
    app._show_mapping_review(review)
    mapping_image_path = report_path.parent / "ui_initial_cup_confirmation.png"
    capture(root, mapping_image_path)
    app.review_frame.pack_forget()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    app._render_report(report)
    app.start_button.configure(state="normal", text="Analysis complete")
    app.progress.configure(value=100)
    app.status_var.set("Finished · UNCERTAIN · report saved in this run folder.")
    app.player.load(video_path)
    app.player.toggle()
    root.after(500, lambda: capture(root, image_path))
    root.after(800, app.close)
    root.mainloop()
    print(mapping_image_path)
    print(image_path)


if __name__ == "__main__":
    main()
