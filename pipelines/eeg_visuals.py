"""
pipelines/eeg_visuals.py
------------------------
Generates real-data EEG waveform and spectral plots for:
1. SFARI EEG (.bdf recordings, 64 scalp channels, 512 Hz)
2. Mendeley EEG (8-channel .csv recordings)
Returns base64-encoded PNG strings for Flask template embedding.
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
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

AUX_CHANNELS = ["EXG1", "EXG2", "EXG3", "EXG4", "EXG5", "EXG6", "EXG7", "EXG8", "Status"]


def plot_sfari_bdf(bdf_path, duration_seconds=6.0):
    """Render 6 scalp channel traces (1-45 Hz) + Welch PSD for a SFARI BDF file."""
    bdf_path = Path(bdf_path)
    if not bdf_path.exists():
        return None

    raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose="ERROR")
    drop = [c for c in AUX_CHANNELS if c in raw.ch_names]
    if drop:
        raw.drop_channels(drop)
    raw.filter(l_freq=1.0, h_freq=45.0, verbose="ERROR")

    data = raw.get_data()
    sfreq = float(raw.info["sfreq"])
    ch_names = raw.ch_names

    n_samples = int(min(duration_seconds * sfreq, data.shape[1]))
    times = np.arange(n_samples) / sfreq

    preferred = ["Fp1", "Fz", "Cz", "C3", "Pz", "Oz"]
    idxs = [ch_names.index(c) for c in preferred if c in ch_names]
    if len(idxs) < 6:
        idxs = list(range(min(6, len(ch_names))))

    nperseg = min(int(sfreq * 4.0), data.shape[1])
    freqs, psd = welch(data, fs=sfreq, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    mean_psd = np.mean(psd, axis=0)
    mask = (freqs >= 1.0) & (freqs <= 45.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.2), dpi=100)
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.88, bottom=0.16)

    offset = 100e-6
    for i, idx in enumerate(idxs):
        sig = data[idx, :n_samples] - np.mean(data[idx, :n_samples])
        ax1.plot(times, sig + i * offset, color="#0d9488", linewidth=1.05)

    ax1.set_yticks([i * offset for i in range(len(idxs))])
    ax1.set_yticklabels([ch_names[idx] for idx in idxs], fontsize=9, fontweight="bold")
    ax1.set_xlabel("Time (seconds)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Scalp Channels", fontsize=9.5, fontweight="bold")
    ax1.set_title("SFARI Scalp EEG Traces (1–45 Hz Filtered)", fontsize=11, fontweight="bold", color="#0b1e33")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.set_xlim(0, duration_seconds)

    ax2.plot(freqs[mask], 10 * np.log10(mean_psd[mask] + 1e-15), color="#0284c7", linewidth=2.0)
    ax2.axvspan(1, 4, color="#6366f1", alpha=0.14, label="Delta (1–4 Hz)")
    ax2.axvspan(4, 8, color="#06b6d4", alpha=0.14, label="Theta (4–8 Hz)")
    ax2.axvspan(8, 13, color="#10b981", alpha=0.14, label="Alpha (8–13 Hz)")
    ax2.axvspan(13, 30, color="#f59e0b", alpha=0.14, label="Beta (13–30 Hz)")
    ax2.axvspan(30, 45, color="#ec4899", alpha=0.14, label="Gamma (30–45 Hz)")
    ax2.set_xlabel("Frequency (Hz)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("PSD (dB/Hz)", fontsize=9.5, fontweight="bold")
    ax2.set_title("Welch Power Spectral Density (64-Ch Mean)", fontsize=11, fontweight="bold", color="#0b1e33")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.set_xlim(1, 45)
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.85)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def find_mendeley_eeg_csv(mendeley_root, participant_id):
    """Locate raw 8-channel Mendeley EEG CSV for participant_id like ASD_01 or CTRL_06."""
    mendeley_root = Path(mendeley_root)
    pid = str(participant_id).strip()
    parts = pid.split("_")
    if len(parts) != 2:
        return None
    grp, num = parts[0], parts[1]

    if grp == "ASD":
        candidates = [
            mendeley_root / "Raw ASD Data" / "EEG Data" / f"ASD_Subject_{num}.csv",
            mendeley_root / "Raw ASD Data" / "EEG Data" / f"ASD_Sunject_{num}.csv",
        ]
    else:
        candidates = [
            mendeley_root / "Raw Control Data" / "EEG Data" / f"CTRL_Subject_{num}.csv",
        ]

    for c in candidates:
        if c.exists():
            return c
    return None


def plot_mendeley_csv(csv_path, max_samples=2000):
    """Render 8-channel normalized EEG traces & channel-wise coefficient/entropy summary."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return None

    df = pd.read_csv(csv_path)
    if df.empty:
        return None

    # Use up to max_samples for clear time-series display
    sub = df.iloc[:min(max_samples, len(df))].copy()
    x_idx = np.arange(len(sub))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.0), dpi=100)
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.88, bottom=0.16)

    channels = [c for c in sub.columns][:8]
    for i, col in enumerate(channels):
        vals = pd.to_numeric(sub[col], errors="coerce").fillna(0).to_numpy()
        std = np.std(vals)
        norm = (vals - np.mean(vals)) / (std if std > 0 else 1.0)
        ax1.plot(x_idx, norm + i * 4.5, linewidth=0.9, color="#0f766e")

    ax1.set_yticks([i * 4.5 for i in range(len(channels))])
    ax1.set_yticklabels([f"Ch {c}" for c in channels], fontsize=9, fontweight="bold")
    ax1.set_xlabel("Sample Index (Z-normalized per channel)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Mendeley 8-Channel Raw EEG Traces", fontsize=11, fontweight="bold", color="#0b1e33")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Channel standard deviations across full recording
    stds = [float(pd.to_numeric(df[c], errors="coerce").std()) for c in channels]
    ax2.bar([f"Ch {c}" for c in channels], stds, color="#0284c7", alpha=0.85, edgecolor="#0b1e33")
    ax2.set_xlabel("EEG Channel", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Amplitude Std Dev (raw units)", fontsize=9.5, fontweight="bold")
    ax2.set_title(f"Channel Dispersion ({len(df):,} total samples)", fontsize=11, fontweight="bold", color="#0b1e33")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
