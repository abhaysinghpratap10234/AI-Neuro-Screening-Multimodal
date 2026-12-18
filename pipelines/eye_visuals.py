"""
pipelines/eye_visuals.py
------------------------
Generates real-data webcam eye-tracking visualizations for AutismBD participants:
1. Gaze X/Y dispersion color-coded by visual stimulus command (MIDDLE, LEFT, RIGHT, UP, DOWN, BLINK)
2. Head pose angles (yaw, pitch, roll) & Eye Aspect Ratio (EAR) across session timestamps.
"""

from pathlib import Path
import base64
import io
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CMD_COLORS = {
    "MIDDLE": "#0d9488",
    "LEFT": "#0284c7",
    "RIGHT": "#6366f1",
    "UP": "#10b981",
    "DOWN": "#f59e0b",
    "BLINK": "#ef4444",
}


def plot_eye_tracking_session(csv_path):
    """Render gaze trajectory scatter + head-pose/EAR time-series for an AutismBD participant."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return None

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if df.empty:
        return None

    # Center of both eyes (in pixels)
    df["gaze_x"] = (pd.to_numeric(df["left_eye_x"], errors="coerce") + pd.to_numeric(df["right_eye_x"], errors="coerce")) / 2.0
    df["gaze_y"] = (pd.to_numeric(df["left_eye_y"], errors="coerce") + pd.to_numeric(df["right_eye_y"], errors="coerce")) / 2.0
    df["ear_mean"] = (pd.to_numeric(df["ear_left"], errors="coerce") + pd.to_numeric(df["ear_right"], errors="coerce")) / 2.0
    t = pd.to_numeric(df["timestamp"], errors="coerce")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.2), dpi=100)
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.88, bottom=0.16)

    # Left subplot: Gaze scatter by command
    for cmd, color in CMD_COLORS.items():
        sub = df[(df["command"] == cmd) & df["gaze_x"].notna() & df["gaze_y"].notna()]
        if not sub.empty:
            ax1.scatter(sub["gaze_x"], sub["gaze_y"], s=14, alpha=0.65, color=color, label=cmd)

    ax1.invert_yaxis()  # Image pixel coordinates (top-left origin)
    ax1.set_xlabel("Horizontal Eye Center (px)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Vertical Eye Center (px)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Webcam Gaze Distribution by Task Command", fontsize=11, fontweight="bold", color="#0b1e33")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.85)

    # Right subplot: Head Pose & EAR over time
    ax2.plot(t, pd.to_numeric(df["head_yaw"], errors="coerce"), color="#0284c7", linewidth=1.2, label="Head Yaw (°)")
    ax2.plot(t, pd.to_numeric(df["head_pitch"], errors="coerce"), color="#f59e0b", linewidth=1.2, label="Head Pitch (°)")
    ax2.plot(t, pd.to_numeric(df["head_roll"], errors="coerce"), color="#6366f1", linewidth=1.0, alpha=0.75, label="Head Roll (°)")

    ax2_r = ax2.twinx()
    ax2_r.plot(t, df["ear_mean"], color="#0d9488", linewidth=1.2, linestyle="--", alpha=0.85, label="Mean EAR")
    ax2_r.set_ylabel("Eye Aspect Ratio (EAR)", fontsize=9, fontweight="bold", color="#0d9488")

    ax2.set_xlabel("Session Time (seconds)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Head Pose Angle (degrees)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Head Movement & Eye Aspect Ratio Over Time", fontsize=11, fontweight="bold", color="#0b1e33")
    ax2.grid(True, linestyle="--", alpha=0.35)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.5, framealpha=0.85)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
