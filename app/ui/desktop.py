"""Tkinter local desktop UI for THIMBLE AI."""

from __future__ import annotations

import base64
import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2

from app.tracking.identity_registry import CUP_IDS
from app.ui.pipeline import (RUNS_ROOT, discover_previous_runs, prepare_initial_cup_review,
                             run_uploaded_video_pipeline, stage_upload)


BG = "#0b1118"
PANEL = "#121c27"
PANEL_2 = "#172331"
TEXT = "#e7edf5"
MUTED = "#91a1b3"
GREEN = "#35d07f"
BLUE = "#48a4ff"
ORANGE = "#ffad42"
YELLOW = "#ffc857"
RED = "#ff657a"
ID_COLORS = {"CUP_A": GREEN, "CUP_B": BLUE, "CUP_C": ORANGE}


def _frame_photo(root: tk.Misc, frame: Any, max_size: tuple[int, int] = (440, 590)) -> tk.PhotoImage:
    height, width = frame.shape[:2]
    scale = min(max_size[0] / width, max_size[1] / height, 1.0)
    if scale < 1:
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError("OpenCV could not encode a playback frame for Tk.")
    return tk.PhotoImage(master=root, data=base64.b64encode(encoded.tobytes()).decode("ascii"), format="PNG")


def report_table_rows(report: dict[str, Any]) -> list[tuple[str, str, str, str, str, str]]:
    """Prepare display rows without changing source identity or status values."""
    rows = []
    for cup in report.get("cup_results", []):
        cup_id = cup.get("cup_id", "—")
        linked = [item for item in report.get("persistent_ball_results", [])
                  if item.get("original_cup_association", {}).get("cup_id") == cup_id]
        ids = [item.get("ball_identity", {}).get("ball_id", "?") for item in linked]
        states = [item.get("ball_visibility", {}).get("state", "UNKNOWN") for item in linked]
        status = cup.get("result_status", "UNKNOWN")
        rows.append((cup_id, ", ".join(ids) or "No confirmed link",
                     cup.get("screen_position", {}).get("screen_region", "—"),
                     ", ".join(states) or "—", status, status.lower()))
    return rows


def report_overview_text(report: dict[str, Any]) -> str:
    """Format evidence summaries; the complete report remains available separately."""
    count = report.get("sphere_observations", {})
    lines = [f"Overall: {report.get('overall_analysis_status', 'UNKNOWN')}", "",
             report.get("overall_status_reason", ""), "", "BALL OBSERVATIONS",
             f"Visible count histogram (M6 window): {count.get('visible_sphere_count_histogram_in_m6_window')}",
             f"Maximum visible in a resolved frame: {count.get('maximum_visible_spheres_in_a_resolved_m6_frame')}",
             f"Persistent IDs: {count.get('persistent_ball_identity_count_from_m8')}",
             "Total game sphere count: UNKNOWN", "", "PERSISTENT BALL DECISIONS"]
    for item in report.get("persistent_ball_results", []):
        assoc, final, visibility = (item.get("original_cup_association", {}),
                                    item.get("final_associated_cup", {}),
                                    item.get("ball_visibility", {}))
        evidence = assoc.get("m7_evidence") or {}
        lines.extend([
            f"{item.get('ball_identity', {}).get('ball_id')} → original {assoc.get('cup_id')} ({assoc.get('status')})",
            f"  Association evidence frames: {evidence.get('evidence_frames', [])}",
            f"  Association timestamps (s): {evidence.get('evidence_timestamps_seconds', [])}",
            f"  Final associated cup: {final.get('cup_id')} · {final.get('status')} · {final.get('screen_position')}",
            f"  Ball visibility: {visibility.get('state')} at frame {visibility.get('frame_index')} / {visibility.get('timestamp_seconds')} s",
            f"  Decision: {final.get('decision')}", "",
        ])
    unresolved = report.get("uncertain_and_unavailable_results", {})
    lines.extend(["UNRESOLVED", f"M6 detection frames: {len(unresolved.get('m6_unresolved_detection_frames', []))}",
                  f"M8 identity intervals: {len(unresolved.get('m8_unresolved_identity_intervals', []))}"])
    return "\n".join(lines)


class VideoPlayer:
    """Sequential OpenCV playback retaining only the current frame."""

    def __init__(self, parent: tk.Misc, root: tk.Tk) -> None:
        self.root = root
        self.capture: cv2.VideoCapture | None = None
        self.path: Path | None = None
        self.fps = 21.0
        self.frame_count = 0
        self.frame_index = 0
        self.playing = False
        self.after_id: str | None = None
        self.photo: tk.PhotoImage | None = None
        self.label = tk.Label(parent, bg="#070b10", fg=MUTED, text="Annotated video playback appears here",
                              font=("TkDefaultFont", 11), compound="center")
        self.label.pack(fill="both", expand=True, padx=10, pady=(10, 6))
        controls = tk.Frame(parent, bg=PANEL)
        controls.pack(fill="x", padx=10, pady=(0, 10))
        self.play_button = ttk.Button(controls, text="▶ Play", command=self.toggle)
        self.play_button.pack(side="left")
        self.frame_var = tk.StringVar(value="Frame —")
        tk.Label(controls, textvariable=self.frame_var, bg=PANEL, fg=MUTED).pack(side="right")
        self.scale = ttk.Scale(controls, from_=0, to=1, orient="horizontal", command=self._scale_moved)
        self.scale.pack(side="left", fill="x", expand=True, padx=12)
        self.scale.bind("<ButtonRelease-1>", self._seek_release)

    def load(self, path: Path | None) -> None:
        self.pause()
        if self.capture:
            self.capture.release()
            self.capture = None
        self.path = path if path and path.is_file() else None
        if not self.path:
            self.photo = None
            self.label.configure(image="", text="No annotated video is available for this result")
            self.frame_var.set("Frame —")
            return
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            capture.release()
            self.label.configure(image="", text="Video could not be decoded")
            raise ValueError(f"OpenCV could not decode annotated video: {self.path.name}")
        self.capture = capture
        self.fps = capture.get(cv2.CAP_PROP_FPS) or 21.0
        self.frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_index = 0
        self.scale.configure(from_=0, to=max(0, self.frame_count - 1))
        self._show_current()

    def toggle(self) -> None:
        if not self.capture:
            return
        if self.playing:
            self.pause()
        else:
            if self.frame_index >= self.frame_count - 1:
                self.seek(0)
            self.playing = True
            self.play_button.configure(text="❚❚ Pause")
            self._tick()

    def pause(self) -> None:
        self.playing = False
        self.play_button.configure(text="▶ Play")
        if self.after_id:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None

    def seek(self, frame_index: int) -> None:
        if not self.capture or self.frame_count <= 0:
            return
        self.frame_index = min(max(0, int(frame_index)), self.frame_count - 1)
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
        self._show_current(read_next=True)

    def _scale_moved(self, value: str) -> None:
        self.frame_var.set(f"Frame {round(float(value)) + 1} / {self.frame_count or '—'}")

    def _seek_release(self, _event: tk.Event) -> None:
        self.seek(round(float(self.scale.get())))

    def _show_current(self, read_next: bool = False) -> None:
        if not self.capture:
            return
        if read_next:
            ok, frame = self.capture.read()
            if not ok:
                return
            self.frame_index = max(0, int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        else:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
            ok, frame = self.capture.read()
            if not ok:
                return
        self.photo = _frame_photo(self.root, frame)
        self.label.configure(image=self.photo, text="")
        self.scale.set(self.frame_index)
        self.frame_var.set(f"Frame {self.frame_index + 1} / {self.frame_count}")

    def _tick(self) -> None:
        if not self.playing or not self.capture:
            return
        if self.frame_index >= self.frame_count - 1:
            self.pause()
            return
        ok, frame = self.capture.read()
        if not ok:
            self.pause()
            return
        self.frame_index += 1
        self.photo = _frame_photo(self.root, frame)
        self.label.configure(image=self.photo, text="")
        self.scale.set(self.frame_index)
        self.frame_var.set(f"Frame {self.frame_index + 1} / {self.frame_count}")
        self.after_id = self.root.after(max(1, round(1000 / self.fps)), self._tick)

    def close(self) -> None:
        self.pause()
        if self.capture:
            self.capture.release()
            self.capture = None


class ThimbleApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("THIMBLE AI  |  Computer Vision Analysis")
        root.geometry("1320x860")
        root.minsize(1080, 700)
        root.configure(bg=BG)
        self.queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.run_dir: Path | None = None
        self.video_path: Path | None = None
        self.metadata: dict[str, Any] | None = None
        self.review: dict[str, Any] | None = None
        self.mapping_vars: dict[str, tk.StringVar] = {}
        self.result: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self._styles()
        self._build()
        self._refresh_history()
        self.root.after(90, self._drain_queue)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED)
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
        style.configure("TButton", padding=(12, 8), background=PANEL_2, foreground=TEXT, borderwidth=0)
        style.map("TButton", background=[("active", "#26394c"), ("disabled", "#151d27")],
                  foreground=[("disabled", "#6e7a88")])
        style.configure("Accent.TButton", background="#1768a5", foreground="white", padding=(16, 9))
        style.map("Accent.TButton", background=[("active", "#2589d1")])
        style.configure("TCombobox", fieldbackground=PANEL_2, background=PANEL_2, foreground=TEXT, arrowcolor=TEXT)
        style.configure("Horizontal.TProgressbar", background=BLUE, troughcolor=PANEL_2, bordercolor=PANEL)
        style.configure("Treeview", background=PANEL_2, fieldbackground=PANEL_2, foreground=TEXT,
                        rowheight=27, borderwidth=0)
        style.configure("Treeview.Heading", background="#203143", foreground=TEXT,
                        font=("TkDefaultFont", 9, "bold"), relief="flat")
        style.map("Treeview", background=[("selected", "#1e5b86")], foreground=[("selected", "white")])
        style.configure("TNotebook", background=PANEL, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL_2, foreground=TEXT, padding=(9, 6))
        style.map("TNotebook.Tab", background=[("selected", "#203143")], foreground=[("selected", TEXT)])

    def _build(self) -> None:
        header = tk.Frame(self.root, bg="#0f1822", height=68)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="THIMBLE AI", bg="#0f1822", fg=TEXT,
                 font=("TkDefaultFont", 20, "bold")).pack(side="left", padx=(22, 10))
        tk.Label(header, text="COMPUTER VISION ANALYSIS", bg="#0f1822", fg=MUTED,
                 font=("TkDefaultFont", 9, "bold")).pack(side="left", pady=(8, 0))
        tk.Label(header, text="OpenCV  •  Local processing  •  Evidence first", bg="#0f1822", fg=MUTED,
                 font=("TkDefaultFont", 9)).pack(side="right", padx=22)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=14)
        sidebar = tk.Frame(body, bg=PANEL, width=292)
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        content = tk.Frame(body, bg=BG)
        content.pack(side="left", fill="both", expand=True)
        action = tk.Frame(content, bg=PANEL, padx=14, pady=12)
        action.pack(fill="x", pady=(0, 12))
        row = tk.Frame(action, bg=PANEL)
        row.pack(fill="x")
        self.upload_button = ttk.Button(row, text="＋  Choose video", command=self.choose_video)
        self.upload_button.pack(side="left")
        self.start_button = ttk.Button(row, text="Start analysis", style="Accent.TButton",
                                       command=self.start_analysis, state="disabled")
        self.start_button.pack(side="left", padx=10)
        self.progress = ttk.Progressbar(row, mode="determinate", maximum=100, length=190)
        self.progress.pack(side="right", padx=(10, 3))
        self.status_var = tk.StringVar(value="Choose a video to inspect metadata and begin.")
        tk.Label(action, textvariable=self.status_var, bg=PANEL, fg=MUTED,
                 anchor="w", font=("TkDefaultFont", 9)).pack(fill="x", pady=(9, 0))
        self.metadata_var = tk.StringVar(value="No video selected")
        tk.Label(action, textvariable=self.metadata_var, bg=PANEL, fg=TEXT,
                 anchor="w", font=("TkDefaultFont", 9)).pack(fill="x", pady=(4, 0))

        self.review_frame = tk.Frame(content, bg=PANEL, padx=14, pady=12)
        self.review_frame.pack(fill="x", pady=(0, 12))
        self.review_frame.pack_forget()

        grid = tk.Frame(content, bg=BG)
        grid.pack(fill="both", expand=True)
        right = tk.Frame(grid, bg=PANEL, width=470)
        right.pack(side="right", fill="both")
        right.pack_propagate(False)
        left = tk.Frame(grid, bg=BG, width=440)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self._build_results(left)
        self.main_grid = grid
        video_title = tk.Label(right, text="ANNOTATED PLAYBACK", bg=PANEL, fg=MUTED,
                               font=("TkDefaultFont", 9, "bold"), anchor="w")
        video_title.pack(fill="x", padx=14, pady=(12, 0))
        self.player = VideoPlayer(right, self.root)

    def _build_sidebar(self, sidebar: tk.Frame) -> None:
        tk.Label(sidebar, text="PERMANENT CUP IDS", bg=PANEL, fg=MUTED,
                 font=("TkDefaultFont", 9, "bold"), anchor="w").pack(fill="x", padx=16, pady=(18, 9))
        for cup_id in CUP_IDS:
            row = tk.Frame(sidebar, bg=PANEL)
            row.pack(fill="x", padx=16, pady=4)
            tk.Label(row, text="●", bg=PANEL, fg=ID_COLORS[cup_id], font=("TkDefaultFont", 14)).pack(side="left")
            tk.Label(row, text=cup_id, bg=PANEL, fg=TEXT, font=("TkDefaultFont", 10, "bold")).pack(side="left", padx=8)
            tk.Label(row, text={"CUP_A": "GREEN", "CUP_B": "BLUE", "CUP_C": "ORANGE"}[cup_id],
                     bg=PANEL, fg=MUTED, font=("TkDefaultFont", 8)).pack(side="right")
        tk.Frame(sidebar, bg="#263646", height=1).pack(fill="x", padx=16, pady=17)
        tk.Label(sidebar, text="PREVIOUS ANALYSES", bg=PANEL, fg=MUTED,
                 font=("TkDefaultFont", 9, "bold"), anchor="w").pack(fill="x", padx=16, pady=(0, 8))
        self.history_list = tk.Listbox(sidebar, bg=PANEL_2, fg=TEXT, selectbackground="#1768a5",
                                       borderwidth=0, highlightthickness=0, activestyle="none",
                                       font=("TkDefaultFont", 9), height=12)
        self.history_list.pack(fill="x", padx=12)
        self.history_list.bind("<<ListboxSelect>>", self._history_selected)
        ttk.Button(sidebar, text="Refresh history", command=self._refresh_history).pack(anchor="w", padx=12, pady=9)
        hint = "Each upload runs in its own folder. Existing milestone outputs are read-only."
        tk.Label(sidebar, text=hint, bg=PANEL, fg=MUTED, justify="left", wraplength=240,
                 font=("TkDefaultFont", 9)).pack(side="bottom", fill="x", padx=16, pady=16)

    def _build_results(self, parent: tk.Frame) -> None:
        title = tk.Label(parent, text="ANALYSIS RESULTS", bg=BG, fg=MUTED,
                         font=("TkDefaultFont", 9, "bold"), anchor="w")
        title.pack(fill="x", pady=(0, 7))
        self.overall_var = tk.StringVar(value="Awaiting analysis")
        self.overall_label = tk.Label(parent, textvariable=self.overall_var, bg=PANEL_2, fg=MUTED,
                                      padx=12, pady=10, anchor="w", justify="left", wraplength=650,
                                      font=("TkDefaultFont", 10, "bold"))
        self.overall_label.pack(fill="x", pady=(0, 9))
        self.evidence_tree = ttk.Treeview(parent, columns=("cup", "association", "position", "ball", "state"),
                                          show="headings", height=6)
        cols = [("cup", "Cup ID", 76), ("association", "Ball link", 91),
                ("position", "Final position", 92), ("ball", "Ball state", 82), ("state", "Result", 85)]
        for key, label, width in cols:
            self.evidence_tree.heading(key, text=label)
            self.evidence_tree.column(key, width=width, minwidth=55, stretch=True, anchor="center")
        self.evidence_tree.tag_configure("confirmed", foreground=GREEN)
        self.evidence_tree.tag_configure("uncertain", foreground=YELLOW)
        self.evidence_tree.tag_configure("unknown", foreground=RED)
        self.evidence_tree.pack(fill="x", pady=(0, 9))
        book = ttk.Notebook(parent)
        book.pack(fill="both", expand=True)
        summary_tab = tk.Frame(book, bg=PANEL, padx=11, pady=8)
        report_tab = tk.Frame(book, bg=PANEL, padx=8, pady=8)
        book.add(summary_tab, text="Evidence overview")
        book.add(report_tab, text="Complete report")
        self.summary_text = tk.Text(summary_tab, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                                    wrap="word", relief="flat", font=("TkFixedFont", 9),
                                    padx=5, pady=5, height=8)
        self.summary_text.pack(fill="both", expand=True)
        self.summary_text.configure(state="disabled")
        self.report_text = tk.Text(report_tab, bg="#0d151e", fg=TEXT, insertbackground=TEXT,
                                   wrap="none", relief="flat", font=("TkFixedFont", 8),
                                   padx=8, pady=7)
        vscroll = ttk.Scrollbar(report_tab, orient="vertical", command=self.report_text.yview)
        hscroll = ttk.Scrollbar(report_tab, orient="horizontal", command=self.report_text.xview)
        self.report_text.configure(yscrollcommand=vscroll.set, xscrollcommand=hscroll.set)
        self.report_text.pack(side="top", fill="both", expand=True)
        vscroll.pack(side="right", fill="y")
        hscroll.pack(side="bottom", fill="x")

    def choose_video(self) -> None:
        selected = filedialog.askopenfilename(
            title="Choose a game video", filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.mpeg *.mpg *.wmv"),
                                                     ("All files", "*.*")])
        if not selected:
            return
        try:
            run_dir, staged, metadata = stage_upload(selected)
        except Exception as exc:
            self.run_dir = None
            self.video_path = None
            self.metadata = None
            self.review = None
            self.review_frame.pack_forget()
            self.start_button.configure(state="disabled", text="Start analysis")
            self.metadata_var.set("No valid video selected")
            self.player.load(None)
            self._set_status(f"Video rejected: {exc}", error=True)
            messagebox.showerror("Video validation failed", str(exc), parent=self.root)
            return
        self.run_dir, self.video_path, self.metadata = run_dir, staged, metadata
        self.review = None
        self.review_frame.pack_forget()
        self.start_button.configure(state="normal", text="Find initial cups")
        self.metadata_var.set(f"{metadata['filename']}   ·   {metadata['width']}×{metadata['height']}   ·   "
                              f"{metadata['fps']:.2f} FPS   ·   {metadata['frame_count']} frames   ·   "
                              f"{metadata['duration_seconds']:.1f}s")
        self._set_status("Video validated and copied into an isolated run folder.")
        self.progress.configure(value=0)
        self.player.load(None)
        self._clear_results()

    def start_analysis(self) -> None:
        if not self.run_dir or not self.video_path:
            return
        if self.review:
            self._confirm_mapping_and_run()
            return
        self.start_button.configure(state="disabled")
        self.upload_button.configure(state="disabled")
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)
        self._set_status("Finding stable initial cup regions…")
        thread = threading.Thread(target=self._prepare_worker, args=(None,), daemon=True)
        thread.start()

    def _prepare_worker(self, correction_path: Path | None) -> None:
        try:
            assert self.run_dir and self.video_path
            review = prepare_initial_cup_review(self.video_path, self.run_dir, correction_path)
            self.queue.put(("review_ready", review))
        except Exception as exc:
            kind = "review_error" if correction_path is not None else "error"
            self.queue.put((kind, str(exc)))

    def _show_mapping_review(self, review: dict[str, Any]) -> None:
        self.review = review
        self.progress.stop()
        self.progress.configure(mode="determinate", value=5)
        for child in self.review_frame.winfo_children():
            child.destroy()
        tk.Label(self.review_frame, text="CONFIRM INITIAL CUP IDENTITIES", bg=PANEL, fg=YELLOW,
                 font=("TkDefaultFont", 10, "bold"), anchor="w").pack(fill="x")
        row = tk.Frame(self.review_frame, bg=PANEL)
        row.pack(fill="x", pady=(8, 4))
        image = cv2.imread(str(review["review_image"]))
        self.review_photo = _frame_photo(self.root, image, (180, 280)) if image is not None else None
        if self.review_photo:
            tk.Label(row, image=self.review_photo, bg=PANEL).pack(side="left", padx=(0, 12))
        controls = tk.Frame(row, bg=PANEL)
        controls.pack(side="left", fill="x", expand=True)
        tk.Label(controls, text="Review the colored candidate boxes. Assign each anonymous candidate once; this is the one-time identity binding.",
                 bg=PANEL, fg=TEXT, wraplength=530, justify="left", anchor="w").pack(fill="x", pady=(0, 8))
        self.mapping_vars = {}
        for index, candidate in enumerate(review["candidate_ids"], start=1):
            mapping_row = tk.Frame(controls, bg=PANEL)
            mapping_row.pack(fill="x", pady=3)
            tk.Label(mapping_row, text=candidate, bg=PANEL, fg=MUTED, width=15, anchor="w").pack(side="left")
            var = tk.StringVar(value=CUP_IDS[index - 1])
            ttk.Combobox(mapping_row, textvariable=var, values=CUP_IDS, state="readonly", width=15).pack(side="left")
            self.mapping_vars[candidate] = var
        actions = tk.Frame(controls, bg=PANEL)
        actions.pack(fill="x", pady=(8, 0))
        ttk.Button(actions, text="Load corrected box JSON…", command=self._choose_corrections).pack(side="left")
        ttk.Button(actions, text="Cancel this run", command=self._cancel_review).pack(side="left", padx=7)
        ttk.Button(actions, text="Confirm identities and run analysis", style="Accent.TButton",
                   command=self.start_analysis).pack(side="right")
        self.review_frame.pack(before=self.main_grid, fill="x", pady=(0, 12))
        self.start_button.configure(state="disabled")
        self.upload_button.configure(state="normal")
        self._set_status("Review the M1 cup preview and confirm the initial permanent ID mapping.")

    def _choose_corrections(self) -> None:
        if not self.run_dir or not self.video_path:
            return
        selected = filedialog.askopenfilename(
            title="Load corrected anonymous cup boxes", filetypes=[("JSON correction file", "*.json")])
        if not selected:
            return
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)
        self._set_status("Validating corrected cup boxes…")
        thread = threading.Thread(target=self._prepare_worker, args=(Path(selected),), daemon=True)
        thread.start()

    def _cancel_review(self) -> None:
        self.review = None
        self.review_frame.pack_forget()
        self.start_button.configure(state="normal", text="Find initial cups")
        self._set_status("Cup identity confirmation cancelled. No tracking analysis was started.", error=True)

    def _confirm_mapping_and_run(self) -> None:
        mapping = {candidate: var.get() for candidate, var in self.mapping_vars.items()}
        if len(set(mapping.values())) != len(CUP_IDS):
            messagebox.showerror("Identity mapping required", "Choose CUP_A, CUP_B, and CUP_C exactly once.", parent=self.root)
            return
        assert self.run_dir and self.video_path and self.review
        self.review_frame.pack_forget()
        self.start_button.configure(state="disabled")
        self.upload_button.configure(state="disabled")
        self.progress.stop()
        self.progress.configure(mode="determinate", value=7)
        self._set_status("Starting existing detection, tracking, export, and analysis modules…")
        thread = threading.Thread(target=self._pipeline_worker, args=(self.run_dir, self.video_path,
                                                                      dict(self.review), mapping), daemon=True)
        thread.start()

    def _pipeline_worker(self, run_dir: Path, video_path: Path, review: dict[str, Any], mapping: dict[str, str]) -> None:
        started = time.perf_counter()
        cpu_started = time.process_time()
        try:
            result = run_uploaded_video_pipeline(run_dir, video_path, review, mapping,
                                                 lambda message, percent: self.queue.put(("progress", (message, percent))))
            result["ui_runtime_seconds"] = time.perf_counter() - started
            result["ui_cpu_seconds"] = time.process_time() - cpu_started
            self.queue.put(("done", result))
        except Exception as exc:
            self.queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _drain_queue(self) -> None:
        try:
            while True:
                kind, value = self.queue.get_nowait()
                if kind == "progress":
                    message, percent = value
                    self.progress.configure(value=percent)
                    self._set_status(message)
                elif kind == "review_ready":
                    self._show_mapping_review(value)
                elif kind == "review_error":
                    self.progress.stop()
                    self.progress.configure(mode="determinate", value=5)
                    self._set_status(f"Correction file rejected: {value}", error=True)
                    messagebox.showerror("Cup correction rejected", str(value), parent=self.root)
                elif kind == "done":
                    self._show_result(value)
                elif kind == "error":
                    self.progress.stop()
                    # A failed run may contain partial milestone files. Force a
                    # fresh upload/run directory instead of retrying over them.
                    self.review = None
                    self.run_dir = None
                    self.video_path = None
                    self.review_frame.pack_forget()
                    self.start_button.configure(state="disabled", text="Start analysis")
                    self.upload_button.configure(state="normal")
                    self._set_status(f"Analysis failed: {value}  Choose the video again to start a fresh run.", error=True)
                    messagebox.showerror("Analysis failed", f"The pipeline did not finish successfully.\n\n{value}\n\nChoose the video again to start a fresh, isolated run.", parent=self.root)
        except queue.Empty:
            pass
        self.root.after(90, self._drain_queue)

    def _show_result(self, result: dict[str, Any]) -> None:
        self.result = result
        self.progress.configure(value=100)
        self.start_button.configure(state="normal", text="Analysis complete")
        self.upload_button.configure(state="normal")
        report = result["report"]
        self._render_report(report)
        self.player.load(result["annotated_video"])
        self._set_status(f"Finished · {report['overall_analysis_status']} · report saved in this run folder.")
        self._refresh_history(select_run=self.run_dir.name if self.run_dir else None)

    def _render_report(self, report: dict[str, Any]) -> None:
        status = report.get("overall_analysis_status", "UNKNOWN")
        tone = {"CONFIRMED": GREEN, "UNCERTAIN": YELLOW, "UNKNOWN": RED}.get(status, RED)
        self.overall_var.set(f"{status}   ·   {report.get('overall_status_reason', '')}")
        self.overall_label.configure(fg=tone)
        for child in self.evidence_tree.get_children():
            self.evidence_tree.delete(child)
        for cup_id, linked_ids, position, ball_state, row_status, tag in report_table_rows(report):
            tag = tag if tag in {"confirmed", "uncertain", "unknown"} else "unknown"
            self.evidence_tree.insert("", "end", values=(cup_id, linked_ids, position, ball_state, row_status), tags=(tag,))
        self.summary_text.configure(state="normal")
        self.summary_text.delete("1.0", "end")
        self.summary_text.insert("1.0", report_overview_text(report))
        self.summary_text.configure(state="disabled")
        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", json.dumps(report, indent=2, ensure_ascii=False))
        self.report_text.configure(state="disabled")

    def _clear_results(self) -> None:
        self.overall_var.set("Awaiting analysis")
        for widget in (self.summary_text, self.report_text):
            widget.configure(state="normal")
            widget.delete("1.0", "end")
            widget.configure(state="disabled")
        for child in self.evidence_tree.get_children():
            self.evidence_tree.delete(child)

    def _refresh_history(self, select_run: str | None = None) -> None:
        entries = discover_previous_runs()
        # The already-completed Milestone 10 report is available as a prior run.
        old_report = Path(__file__).resolve().parents[2] / "output/analysis/analysis_report.json"
        old_video = Path(__file__).resolve().parents[2] / "output/cup_tracking/final/thimble_ai_annotated.mp4"
        if old_report.is_file() and not any(str(item["report_path"]) == str(old_report) for item in entries):
            entries.append({"run_id": "Milestones 1–10 (existing)", "report_path": old_report,
                            "video_path": old_video if old_video.is_file() else None,
                            "status": "UNCERTAIN", "source_filename": "thimbles_trick(720p).mp4"})
        self.history = entries
        self.history_list.delete(0, "end")
        selected_index = None
        for index, item in enumerate(entries):
            self.history_list.insert("end", f"{item['status']}  ·  {item['source_filename'][:22]}\n{item['run_id'][:24]}")
            if select_run and item["run_id"] == select_run:
                selected_index = index
        if selected_index is not None:
            self.history_list.selection_set(selected_index)

    def _history_selected(self, _event: tk.Event) -> None:
        selection = self.history_list.curselection()
        if not selection:
            return
        item = self.history[selection[0]]
        try:
            report = json.loads(Path(item["report_path"]).read_text(encoding="utf-8"))
            self._render_report(report)
            self.player.load(item.get("video_path"))
            self._set_status(f"Viewing previous result: {item['run_id']}")
        except Exception as exc:
            self._set_status(f"Could not open previous result: {exc}", error=True)

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status_var.set(text)

    def close(self) -> None:
        self.player.close()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    ThimbleApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
