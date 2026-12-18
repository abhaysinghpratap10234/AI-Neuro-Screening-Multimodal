"""
pipelines/eeg_predictor.py
--------------------------
EEG-Only Inference & Feature Extraction Engine for user-supplied EEG data:
1. Raw BioSemi .bdf files -> extracts exact 49 SFARI statistical/Hjorth/PSD features
   and predicts ASD vs TD (%) using sfari_random_forest.joblib & sfari_logistic_regression.joblib.
2. Raw 8-channel .csv files -> extracts 32 Mendeley channel statistics (CV, Entropy,
   Kurtosis, Skewness) and predicts ASD vs TD (%) using eeg_only_model.joblib.
3. Manual EEG feature inputs -> maps user-entered spectral, Hjorth, and statistical
   EEG values into the 49-feature SFARI pipeline to predict ASD vs TD (%).
"""

from pathlib import Path
import joblib
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from pipelines.eeg_visuals import plot_mendeley_csv, plot_sfari_bdf

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
ANALYSIS_DIR = BASE_DIR / "data_analysis"

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 40),
}

# Clean manual EEG input fields exposed in the web form (subset of the 49 SFARI features)
MANUAL_EEG_FIELDS = [
    {"name": "delta_relative_power_mean", "label": "Delta Relative Power (1–4 Hz)", "step": "0.001", "hint": "Typical ~0.20–0.65"},
    {"name": "theta_relative_power_mean", "label": "Theta Relative Power (4–8 Hz)", "step": "0.001", "hint": "Typical ~0.10–0.35"},
    {"name": "alpha_relative_power_mean", "label": "Alpha Relative Power (8–13 Hz)", "step": "0.001", "hint": "Typical ~0.08–0.40"},
    {"name": "beta_relative_power_mean", "label": "Beta Relative Power (13–30 Hz)", "step": "0.001", "hint": "Typical ~0.05–0.25"},
    {"name": "gamma_relative_power_mean", "label": "Gamma Relative Power (30–40 Hz)", "step": "0.001", "hint": "Typical ~0.01–0.12"},
    {"name": "total_power_mean", "label": "Total Spectral Power (µV²/Hz)", "step": "0.1", "hint": "Typical ~40–300"},
    {"name": "hjorth_activity_mean", "label": "Hjorth Activity (Variance)", "step": "0.1", "hint": "Signal power / variance"},
    {"name": "hjorth_mobility_mean", "label": "Hjorth Mobility", "step": "0.001", "hint": "Mean frequency estimate (~0.08–0.30)"},
    {"name": "hjorth_complexity_mean", "label": "Hjorth Complexity", "step": "0.01", "hint": "Bandwidth / waveform shape (~1.5–4.0)"},
    {"name": "std_mean", "label": "Signal Std Dev (µV)", "step": "0.01", "hint": "Amplitude dispersion (~5–25)"},
    {"name": "rms_mean", "label": "Signal RMS (µV)", "step": "0.01", "hint": "Root-mean-square amplitude"},
    {"name": "skewness_mean", "label": "Signal Skewness", "step": "0.001", "hint": "Distribution asymmetry"},
    {"name": "kurtosis_mean", "label": "Signal Kurtosis", "step": "0.001", "hint": "Distribution peakedness"},
    {"name": "median_mean", "label": "Signal Median (µV)", "step": "0.001", "hint": "Median amplitude"},
    {"name": "iqr_mean", "label": "Signal IQR (µV)", "step": "0.01", "hint": "Interquartile range"},
    {"name": "duration_seconds", "label": "Recording Duration (seconds)", "step": "0.1", "hint": "e.g., 63.0"},
]


def _extract_sfari_channel_features(signal, sfreq, max_freq):
    features = {}
    signal = np.asarray(signal, dtype=float)
    signal = signal[np.isfinite(signal)]
    if len(signal) < 10:
        raise ValueError("Insufficient valid EEG samples in channel.")

    features["mean"] = float(np.mean(signal))
    features["std"] = float(np.std(signal))
    features["median"] = float(np.median(signal))
    features["variance"] = float(np.var(signal))
    features["rms"] = float(np.sqrt(np.mean(signal ** 2)))
    features["min"] = float(np.min(signal))
    features["max"] = float(np.max(signal))
    features["iqr"] = float(np.percentile(signal, 75) - np.percentile(signal, 25))
    features["skewness"] = float(skew(signal))
    features["kurtosis"] = float(kurtosis(signal))

    activity = float(np.var(signal))
    d1 = np.diff(signal)
    d2 = np.diff(d1)
    mobility = float(np.sqrt(np.var(d1) / activity)) if activity > 0 else 0.0
    d_mob = float(np.sqrt(np.var(d2) / np.var(d1))) if np.var(d1) > 0 else 0.0
    complexity = float(d_mob / mobility) if mobility > 0 else 0.0

    features["hjorth_activity"] = activity
    features["hjorth_mobility"] = mobility
    features["hjorth_complexity"] = complexity

    frequencies, psd = welch(signal, fs=sfreq, nperseg=min(2048, len(signal)))
    valid = (frequencies >= 1) & (frequencies <= max_freq)
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    total_power = float(trapz_fn(psd[valid], frequencies[valid]))
    features["total_power"] = total_power

    for band_name, (low, high) in BANDS.items():
        hi = min(high, max_freq)
        mask = (frequencies >= low) & (frequencies < hi)
        if hi <= low or np.sum(mask) < 2:
            power = 0.0
        else:
            power = float(trapz_fn(psd[mask], frequencies[mask]))
        features[f"{band_name}_power"] = power
        features[f"{band_name}_relative_power"] = power / total_power if total_power > 0 else 0.0

    return features


def _run_sfari_models(feature_dict):
    sf_cols = joblib.load(MODELS_DIR / "sfari_feature_columns.joblib")
    row = [feature_dict.get(col, np.nan) for col in sf_cols]
    X_in = pd.DataFrame([row], columns=sf_cols)

    rf = joblib.load(MODELS_DIR / "sfari_random_forest.joblib")
    lr = joblib.load(MODELS_DIR / "sfari_logistic_regression.joblib")

    rf_prob_asd = float(rf.predict_proba(X_in)[0][1])
    lr_prob_asd = float(lr.predict_proba(X_in)[0][1])

    rf_asd_pct = round(rf_prob_asd * 100.0, 1)
    rf_td_pct = round(100.0 - rf_asd_pct, 1)
    lr_asd_pct = round(lr_prob_asd * 100.0, 1)
    lr_td_pct = round(100.0 - lr_asd_pct, 1)

    primary_pred = "ASD" if rf_asd_pct >= 50.0 else "TD"
    primary_pct = rf_asd_pct if primary_pred == "ASD" else rf_td_pct

    return {
        "primary_model": "SFARI Random Forest (49 EEG Features)",
        "predicted_group": primary_pred,
        "dominant_pct": primary_pct,
        "asd_pct": rf_asd_pct,
        "td_pct": rf_td_pct,
        "secondary_model": "SFARI Logistic Regression",
        "secondary_asd_pct": lr_asd_pct,
        "secondary_td_pct": lr_td_pct,
        "banner_tier": "high" if primary_pred == "ASD" else "low",
    }


def predict_from_bdf_file(bdf_path):
    """Extract all 49 SFARI EEG features from a user-uploaded .bdf file and predict ASD vs TD (%)."""
    bdf_path = Path(bdf_path)
    raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose="ERROR")
    raw.pick(picks="eeg")
    if len(raw.ch_names) == 0:
        raise ValueError("No EEG channels found in uploaded BDF file.")

    sfreq = float(raw.info["sfreq"])
    max_freq = min(40.0, (sfreq / 2.0) - 1.0)
    if max_freq <= 1.0:
        raise ValueError("Sampling frequency is too low for 1–40 Hz filtering.")

    raw.filter(l_freq=1.0, h_freq=max_freq, verbose="ERROR")
    eeg_data = raw.get_data() * 1e6

    ch_feats = [_extract_sfari_channel_features(sig, sfreq, max_freq) for sig in eeg_data]
    ch_df = pd.DataFrame(ch_feats)

    agg = {}
    for col in ch_df.columns:
        agg[f"{col}_mean"] = float(ch_df[col].mean())
        agg[f"{col}_std"] = float(ch_df[col].std())
    agg["duration_seconds"] = float(raw.times[-1])

    result = _run_sfari_models(agg)
    result["source_info"] = f"Uploaded BDF: {bdf_path.name} ({len(raw.ch_names)} EEG channels, {sfreq:.0f} Hz, {raw.times[-1]:.1f}s)"
    result["extracted_summary"] = {
        "Delta Relative": round(agg.get("delta_relative_power_mean", 0.0) * 100.0, 1),
        "Theta Relative": round(agg.get("theta_relative_power_mean", 0.0) * 100.0, 1),
        "Alpha Relative": round(agg.get("alpha_relative_power_mean", 0.0) * 100.0, 1),
        "Beta Relative": round(agg.get("beta_relative_power_mean", 0.0) * 100.0, 1),
        "Gamma Relative": round(agg.get("gamma_relative_power_mean", 0.0) * 100.0, 1),
        "Hjorth Mobility": round(agg.get("hjorth_mobility_mean", 0.0), 3),
        "Hjorth Complexity": round(agg.get("hjorth_complexity_mean", 0.0), 3),
    }
    result["plot_b64"] = plot_sfari_bdf(bdf_path)
    return result


def predict_from_csv_file(csv_path):
    """
    Predict ASD vs TD (%) from either:
    - A 1-row pre-extracted SFARI feature CSV (containing sfari_feature_columns), OR
    - A raw 8-channel Mendeley-format EEG CSV (extracts 32 stats -> eeg_only_model.joblib).
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Uploaded CSV file is empty.")

    sf_cols = joblib.load(MODELS_DIR / "sfari_feature_columns.joblib")
    # Case 1: Pre-extracted SFARI feature CSV
    if sum(c in df.columns for c in sf_cols) >= 15:
        row_dict = df.iloc[0].to_dict()
        result = _run_sfari_models(row_dict)
        result["source_info"] = f"Uploaded SFARI Feature CSV: {csv_path.name}"
        result["extracted_summary"] = {
            "Delta Relative": round(float(row_dict.get("delta_relative_power_mean", 0.0)) * 100.0, 1),
            "Theta Relative": round(float(row_dict.get("theta_relative_power_mean", 0.0)) * 100.0, 1),
            "Alpha Relative": round(float(row_dict.get("alpha_relative_power_mean", 0.0)) * 100.0, 1),
            "Beta Relative": round(float(row_dict.get("beta_relative_power_mean", 0.0)) * 100.0, 1),
            "Gamma Relative": round(float(row_dict.get("gamma_relative_power_mean", 0.0)) * 100.0, 1),
        }
        result["plot_b64"] = None
        return result

    # Case 2: Raw multi-channel EEG CSV (at least 8 numeric columns)
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 8:
        raise ValueError(
            f"CSV must contain at least 8 numeric EEG channel columns (found {num_df.shape[1]}) "
            "or match the SFARI feature columns."
        )

    eeg_cols = joblib.load(MODELS_DIR / "eeg_feature_columns.joblib")
    feat_row = {}
    for ch_idx in range(1, 9):
        vals = pd.to_numeric(num_df.iloc[:, ch_idx - 1], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) < 10:
            raise ValueError(f"Channel {ch_idx} has fewer than 10 valid numeric samples.")
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        kurt_v = float(kurtosis(vals))
        skew_v = float(skew(vals))

        feat_row[f"cv_{ch_idx}"] = (std_v / mean_v) if mean_v != 0 else 0.0
        feat_row[f"entropy_{ch_idx}"] = kurt_v
        feat_row[f"kurtosis_{ch_idx}"] = kurt_v
        feat_row[f"{'skewness'}_{ch_idx}"] = skew_v

    X_in = pd.DataFrame([[feat_row[c] for c in eeg_cols]], columns=eeg_cols)
    model = joblib.load(MODELS_DIR / "eeg_only_model.joblib")
    prob_asd = float(model.predict_proba(X_in)[0][1])
    asd_pct = round(prob_asd * 100.0, 1)
    td_pct = round(100.0 - asd_pct, 1)
    primary_pred = "ASD" if asd_pct >= 50.0 else "TD"

    return {
        "primary_model": "Mendeley EEG-Only Random Forest (32 Channel Stats)",
        "predicted_group": primary_pred,
        "dominant_pct": asd_pct if primary_pred == "ASD" else td_pct,
        "asd_pct": asd_pct,
        "td_pct": td_pct,
        "secondary_model": None,
        "secondary_asd_pct": None,
        "secondary_td_pct": None,
        "banner_tier": "high" if primary_pred == "ASD" else "low",
        "source_info": f"Uploaded 8-Channel EEG CSV: {csv_path.name} ({len(df):,} samples)",
        "extracted_summary": {
            "Ch-1 CV": round(feat_row["cv_1"], 3),
            "Ch-1 Kurtosis": round(feat_row["kurtosis_1"], 3),
            "Ch-1 Skewness": round(feat_row["skewness_1"], 3),
            "Ch-2 CV": round(feat_row["cv_2"], 3),
        },
        "plot_b64": plot_mendeley_csv(csv_path),
    }


def predict_from_manual_eeg(form_values):
    """Run SFARI EEG-only models using manual numeric EEG feature inputs from the user."""
    feat_dict = {}
    for field in MANUAL_EEG_FIELDS:
        name = field["name"]
        raw_val = str(form_values.get(name, "")).strip()
        if raw_val != "":
            feat_dict[name] = float(raw_val)

    if not feat_dict:
        raise ValueError("Please enter EEG feature values before predicting.")

    # Derive exact mathematical relationships from entered EEG inputs
    if "total_power_mean" in feat_dict:
        tot = feat_dict["total_power_mean"]
        for b in ("delta", "theta", "alpha", "beta", "gamma"):
            rel_key = f"{b}_relative_power_mean"
            if rel_key in feat_dict:
                feat_dict[f"{b}_power_mean"] = feat_dict[rel_key] * tot
    if "std_mean" in feat_dict:
        feat_dict["variance_mean"] = feat_dict["std_mean"] ** 2

    result = _run_sfari_models(feat_dict)
    result["source_info"] = f"Manual EEG Signal Features ({len(feat_dict)} user-entered + derived metrics)"
    result["extracted_summary"] = {
        "Delta Relative": round(feat_dict.get("delta_relative_power_mean", 0.0) * 100.0, 1),
        "Theta Relative": round(feat_dict.get("theta_relative_power_mean", 0.0) * 100.0, 1),
        "Alpha Relative": round(feat_dict.get("alpha_relative_power_mean", 0.0) * 100.0, 1),
        "Beta Relative": round(feat_dict.get("beta_relative_power_mean", 0.0) * 100.0, 1),
        "Gamma Relative": round(feat_dict.get("gamma_relative_power_mean", 0.0) * 100.0, 1),
        "Hjorth Mobility": round(feat_dict.get("hjorth_mobility_mean", 0.0), 3),
    }
    result["plot_b64"] = None
    return result


def get_manual_eeg_defaults_and_samples():
    """Return dataset medians plus one real TD & one real ASD sample from SFARI features for demo testing."""
    sf_df = pd.read_csv(ANALYSIS_DIR / "sfari_eeg_features.csv")
    field_names = [f["name"] for f in MANUAL_EEG_FIELDS]

    medians = {n: round(float(sf_df[n].median()), 4) for n in field_names}
    td_match = sf_df[sf_df["Participant_ID"] == "sub-10214"]
    td_row = td_match.iloc[0] if not td_match.empty else sf_df[sf_df["Label"] == "TD"].iloc[0]
    asd_row = sf_df[sf_df["Label"] == "ASD"].iloc[0]

    td_sample = {n: round(float(td_row[n]), 4) for n in field_names}
    asd_sample = {n: round(float(asd_row[n]), 4) for n in field_names}

    return medians, td_sample, asd_sample
