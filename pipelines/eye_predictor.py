"""
pipelines/eye_predictor.py
--------------------------
Eye-Tracking Inference Engine for user-supplied AutismBD-format CSV files
and live browser MediaPipe webcam sessions.
Uses the normalized resolution/distance-independent models trained via
AutismBD/code/features.py.
"""

from pathlib import Path
import sys
import tempfile
import joblib
import numpy as np
import pandas as pd

from pipelines.eye_visuals import plot_eye_tracking_session

BASE_DIR = Path(__file__).resolve().parent.parent
AUTISMBD_DIR = BASE_DIR / "datasets" / "AutismBD"
MODELS_DIR = BASE_DIR / "models"

if str(AUTISMBD_DIR / "code") not in sys.path:
    sys.path.insert(0, str(AUTISMBD_DIR / "code"))
from features import participant_features  # noqa: E402


REQUIRED_EYE_COLS = [
    "timestamp", "command", "left_eye_x", "left_eye_y",
    "right_eye_x", "right_eye_y", "ear_left", "ear_right",
    "blink_state", "head_yaw", "head_pitch", "head_roll",
]


def _run_normalized_eye_models(df_session, source_info):
    df_session = df_session.copy()
    df_session["pid"] = "USER_SESSION"
    df_session["label"] = 0

    feat_df = participant_features(df_session)
    cols = joblib.load(MODELS_DIR / "autismbd_normalized_columns.joblib")
    row = [feat_df.iloc[0].get(c, np.nan) for c in cols]
    X_in = pd.DataFrame([row], columns=cols)

    rf = joblib.load(MODELS_DIR / "autismbd_normalized_rf.joblib")
    lr = joblib.load(MODELS_DIR / "autismbd_normalized_lr.joblib")

    rf_prob_asd = float(rf.predict_proba(X_in)[0][1])
    lr_prob_asd = float(lr.predict_proba(X_in)[0][1])

    rf_asd_pct = round(rf_prob_asd * 100.0, 1)
    rf_td_pct = round(100.0 - rf_asd_pct, 1)
    lr_asd_pct = round(lr_prob_asd * 100.0, 1)
    lr_td_pct = round(100.0 - lr_asd_pct, 1)

    pred_group = "ASD" if rf_asd_pct >= 50.0 else "TD"
    dom_pct = rf_asd_pct if pred_group == "ASD" else rf_td_pct

    # Summary stats for display & PDF report
    both_blink_pct = round(float((df_session["blink_state"] == "BOTH_BLINK").mean() * 100.0), 1)
    no_face_pct = round(float((df_session["blink_state"] == "NO_FACE").mean() * 100.0), 1)
    ear_mean = round(float(((pd.to_numeric(df_session["ear_left"], errors="coerce") + pd.to_numeric(df_session["ear_right"], errors="coerce")) / 2.0).mean()), 3)
    duration_s = round(float(pd.to_numeric(df_session["timestamp"], errors="coerce").max() - pd.to_numeric(df_session["timestamp"], errors="coerce").min()), 1)

    return {
        "primary_model": "AutismBD Normalized Random Forest (85 Features)",
        "predicted_group": pred_group,
        "dominant_pct": dom_pct,
        "asd_pct": rf_asd_pct,
        "td_pct": rf_td_pct,
        "secondary_model": "AutismBD Normalized Logistic Regression",
        "secondary_asd_pct": lr_asd_pct,
        "secondary_td_pct": lr_td_pct,
        "banner_tier": "high" if pred_group == "ASD" else "low",
        "source_info": source_info,
        "summary_metrics": {
            "Frames Recorded": len(df_session),
            "Duration (s)": duration_s,
            "Mean EAR": ear_mean if np.isfinite(ear_mean) else 0.0,
            "Both-Blink %": both_blink_pct,
            "No-Face %": no_face_pct,
        },
    }


def predict_from_eye_csv(csv_path):
    """Run normalized eye-tracking prediction + visualization on an uploaded AutismBD-format CSV."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing = [c for c in REQUIRED_EYE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required eye-tracking columns: {', '.join(missing)}")
    if len(df) < 20:
        raise ValueError("Eye-tracking CSV must contain at least 20 recorded frames.")

    res = _run_normalized_eye_models(df, f"Uploaded Eye-Tracking CSV: {csv_path.name} ({len(df):,} frames)")
    res["plot_b64"] = plot_eye_tracking_session(csv_path)
    return res


def predict_from_webcam_frames(frames):
    """Run normalized eye-tracking prediction + visualization from browser MediaPipe JSON frames."""
    if not frames or len(frames) < 30:
        raise ValueError("Too few webcam frames captured (please run the test for at least a few seconds with your face visible).")

    df = pd.DataFrame(frames)
    missing = [c for c in REQUIRED_EYE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Webcam capture missing fields: {', '.join(missing)}")

    valid_face_frames = int((df["blink_state"] != "NO_FACE").sum())
    if valid_face_frames < 20:
        raise ValueError(
            f"Face was detected in only {valid_face_frames} frames. Please ensure good lighting, face the webcam directly, and try again."
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = Path(tmpdir) / "webcam_session.csv"
        df.to_csv(tmp_csv, index=False)
        res = _run_normalized_eye_models(df, f"Live Browser Webcam Session ({len(df):,} frames, processed locally in browser)")
        res["plot_b64"] = plot_eye_tracking_session(tmp_csv)
    return res
