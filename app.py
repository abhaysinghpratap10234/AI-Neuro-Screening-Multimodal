"""
NeuroScreen AI — Multimodal Screening System (v2)
=================================================
Flask web application integrating all four project datasets and model suites:
1. SFARI Resting-State EEG (103 BDF recordings, OpenNeuro ds006780)
2. AutismBD Webcam Eye-Tracking (72 participants, TD vs ASD)
3. Mendeley Paired EEG + M-CHAT (28 subjects, multimodal & ablation models)
4. Child Behavioral ARFF (292 records) + 23-Question M-CHAT Risk Screening Quiz
"""

from collections import OrderedDict
from datetime import datetime
from pathlib import Path
import json
import os
import tempfile
import uuid

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import joblib
import numpy as np
import pandas as pd
from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

from pipelines.eeg_predictor import (
    MANUAL_EEG_FIELDS,
    get_manual_eeg_defaults_and_samples,
    predict_from_bdf_file,
    predict_from_csv_file,
    predict_from_manual_eeg,
)
from pipelines.eeg_visuals import find_mendeley_eeg_csv, plot_mendeley_csv, plot_sfari_bdf
from pipelines.eye_predictor import predict_from_eye_csv, predict_from_webcam_frames
from pipelines.eye_visuals import plot_eye_tracking_session
from pipelines.pdf_report import build_screening_pdf
from pipelines.risk_predictor import (
    MCHAT_QUESTIONS,
    evaluate_mchat_risk,
)
from pipelines.train_missing_models import ARFF_TARGET, load_arff_dataframe

BASE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BASE_DIR / "data_analysis"
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

SFARI_RAW_DIR = Path(r"C:\projects\CAPSTONE\SFARI_EEG_Selected_103")
SFARI_EXCEL = SFARI_RAW_DIR / "SFARI_EEG_Selected_103.xlsx"
AUTISMBD_DIR = DATASETS_DIR / "AutismBD"
MENDELEY_DIR = DATASETS_DIR / "Mendeley_EEG_MCHAT"
BEHAVIORAL_DIR = DATASETS_DIR / "behavioral"

SUBMISSIONS_CSV = BEHAVIORAL_DIR / "new_questionnaire_submissions.csv"
EXCEL_SURVEY = BEHAVIORAL_DIR / "questionnaire_responses.xlsx"

app = Flask(__name__)
app.secret_key = "neuroscreen-multimodal-capstone-2026"

# Bounded server-side report cache for 1-click PDF generation
REPORT_CACHE = OrderedDict()


def _store_report(kind, result):
    rid = uuid.uuid4().hex[:12]
    REPORT_CACHE[rid] = {
        "kind": kind,
        "result": result,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    while len(REPORT_CACHE) > 30:
        REPORT_CACHE.popitem(last=False)
    return rid


# =========================================================================
# DATA & MODEL LOADERS
# =========================================================================

def load_sfari_features():
    return pd.read_csv(ANALYSIS_DIR / "sfari_eeg_features.csv")


def load_mendeley_combined():
    return pd.read_csv(ANALYSIS_DIR / "combined_eeg_mchat.csv")


def load_eye_data():
    meta = pd.read_csv(AUTISMBD_DIR / "participants_metadata.csv")
    feat = pd.read_csv(ANALYSIS_DIR / "autismbd_eye_features.csv")
    return meta, feat


def load_survey_data():
    orig = pd.read_excel(EXCEL_SURVEY) if EXCEL_SURVEY.exists() else pd.DataFrame()
    new = pd.read_csv(SUBMISSIONS_CSV) if SUBMISSIONS_CSV.exists() else pd.DataFrame()
    return orig, new


# =========================================================================
# 0. HOMEPAGE (EDUCATIONAL OVERVIEW & MEDICAL DISCLAIMER)
# =========================================================================

@app.route("/")
def homepage():
    return render_template("homepage.html", title="Homepage · Autism Screening & Education", active="homepage")


# =========================================================================
# 1. DASHBOARD
# =========================================================================

@app.route("/dashboard")
def dashboard():
    sfari_df = load_sfari_features()
    eye_meta, _ = load_eye_data()
    mend_df = load_mendeley_combined()
    arff_df = load_arff_dataframe()
    orig_q, new_q = load_survey_data()

    stats = {
        "sfari_total": len(sfari_df),
        "sfari_td": int((sfari_df["Label"] == "TD").sum()),
        "sfari_asd": int((sfari_df["Label"] == "ASD").sum()),
        "eye_total": len(eye_meta),
        "eye_td": int((eye_meta["label"] == 0).sum()),
        "eye_asd": int((eye_meta["label"] == 1).sum()),
        "mendeley_total": len(mend_df),
        "mendeley_ctrl": int((mend_df["Class"] == 0).sum()),
        "mendeley_asd": int((mend_df["Class"] == 1).sum()),
        "arff_total": len(arff_df),
        "arff_td": int((arff_df[ARFF_TARGET] == "NO").sum()),
        "arff_asd": int((arff_df[ARFF_TARGET] == "YES").sum()),
        "survey_total": len(orig_q) + len(new_q),
    }
    return render_template("dashboard.html", title="Multimodal Screening Dashboard", active="dashboard", stats=stats)


# =========================================================================
# 2. AUTISM RISK SCREENING QUIZ (USER QUESTIONS -> RISK LEVEL)
# =========================================================================

@app.route("/risk-screening", methods=["GET", "POST"])
def risk_screening():
    mchat_result = None
    mchat_answers = None
    profile_data = None
    report_id = None

    if request.method == "POST":
        raw_age = request.form.get("age_months", "").strip()
        age_months = None
        errors = []
        try:
            age_months = int(raw_age)
            if age_months < 6 or age_months > 216:
                errors.append("Child age must be between 6 and 216 months.")
        except ValueError:
            errors.append("Please enter a valid child age in months.")

        profile_data = {
            "name": request.form.get("child_name", "").strip(),
            "age_months": age_months,
            "gender": request.form.get("gender", "").strip(),
            "family_asd": request.form.get("family_asd", "").strip(),
            "jaundice": request.form.get("jaundice", "").strip(),
            "chickenpox": request.form.get("chickenpox", "").strip(),
        }

        if not profile_data["name"]:
            errors.append("Please enter the child's name.")
        if profile_data["gender"] not in ("Male", "Female", "Other"):
            errors.append("Please select gender.")
        if profile_data["family_asd"] not in ("Yes", "No"):
            errors.append("Please answer 'Family Member with Autism'.")
        if profile_data["jaundice"] not in ("Yes", "No"):
            errors.append("Please answer 'Born with Jaundice'.")
        if profile_data["chickenpox"] not in ("Yes", "No"):
            errors.append("Please answer 'History of Chickenpox'.")

        mchat_answers = {}
        missing_q = []
        for q in MCHAT_QUESTIONS:
            qid = q["id"]
            val = request.form.get(f"Q{qid}", "")
            if val not in ("Yes", "No"):
                missing_q.append(f"Q{qid}")
            else:
                mchat_answers[f"Q{qid}"] = val

        if missing_q:
            errors.append(f"Please answer all 23 M-CHAT questions (missing: {', '.join(missing_q[:5])}).")

        if errors:
            flash(" ".join(errors), "warning")
        else:
            mchat_result = evaluate_mchat_risk(mchat_answers, profile_data)
            report_id = _store_report("mchat", mchat_result)

            record = {
                "Submitted at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Name": mchat_result["name"],
                "Age_Months": mchat_result["age_months"],
                "Gender": mchat_result["gender"],
                "Family_ASD": mchat_result["family_asd"],
                "Jaundice": mchat_result["jaundice"],
                "Chickenpox": mchat_result["chickenpox"],
                "Risk_Level": mchat_result["risk_level"],
                "Risk_Percentage": mchat_result["risk_percentage"],
                "Total_Flags": mchat_result["total_flags"],
            }
            for q in MCHAT_QUESTIONS:
                record[f"Q{q['id']}"] = mchat_answers[f"Q{q['id']}"]

            if SUBMISSIONS_CSV.exists():
                existing = pd.read_csv(SUBMISSIONS_CSV)
                updated = pd.concat([existing, pd.DataFrame([record])], ignore_index=True)
                updated.to_csv(SUBMISSIONS_CSV, index=False, encoding="utf-8")
            else:
                pd.DataFrame([record]).to_csv(SUBMISSIONS_CSV, index=False, encoding="utf-8")

            flash(
                f"Risk prediction complete for {mchat_result['name']}: "
                f"{mchat_result['risk_percentage']}% ({mchat_result['risk_level']}). Saved locally.",
                "success",
            )

    return render_template(
        "risk_screening.html",
        title="Autism Risk Screening Quiz",
        active="risk_screening",
        mchat_questions=MCHAT_QUESTIONS,
        mchat_result=mchat_result,
        mchat_answers=mchat_answers,
        profile_data=profile_data,
        report_id=report_id,
    )


# =========================================================================
# 2B. EEG-ONLY PREDICTOR (USER EEG UPLOAD OR MANUAL FEATURES -> ASD vs TD %)
# =========================================================================

@app.route("/eeg-quiz", methods=["GET", "POST"])
def eeg_quiz():
    eeg_result = None
    active_mode = "upload"
    manual_values = None
    report_id = None
    defaults, td_sample, asd_sample = get_manual_eeg_defaults_and_samples()

    if request.method == "POST":
        mode = request.form.get("input_mode", "upload")

        if mode == "upload":
            active_mode = "upload"
            uploaded = request.files.get("eeg_file")
            if not uploaded or not uploaded.filename:
                flash("Please select a .bdf or .csv EEG file to upload.", "warning")
            else:
                filename = secure_filename(uploaded.filename)
                ext = Path(filename).suffix.lower()
                if ext not in (".bdf", ".csv"):
                    flash("Unsupported file type. Please upload a .bdf or .csv EEG file.", "warning")
                else:
                    try:
                        with tempfile.TemporaryDirectory() as tmpdir:
                            tmp_path = Path(tmpdir) / filename
                            uploaded.save(tmp_path)
                            if ext == ".bdf":
                                eeg_result = predict_from_bdf_file(tmp_path)
                            else:
                                eeg_result = predict_from_csv_file(tmp_path)
                        report_id = _store_report("eeg", eeg_result)
                        flash(
                            f"EEG Prediction: {eeg_result['asd_pct']}% ASD / {eeg_result['td_pct']}% TD",
                            "success",
                        )
                    except Exception as e:
                        flash(f"Could not process EEG file: {e}", "warning")

        elif mode == "manual":
            active_mode = "manual"
            manual_values = request.form.to_dict()
            try:
                eeg_result = predict_from_manual_eeg(manual_values)
                report_id = _store_report("eeg", eeg_result)
                flash(
                    f"EEG Prediction: {eeg_result['asd_pct']}% ASD / {eeg_result['td_pct']}% TD",
                    "success",
                )
            except Exception as e:
                flash(f"Invalid EEG input: {e}", "warning")

    return render_template(
        "eeg_quiz.html",
        title="EEG-Only ASD vs TD Predictor",
        active="eeg_quiz",
        active_mode=active_mode,
        eeg_result=eeg_result,
        report_id=report_id,
        manual_fields=MANUAL_EEG_FIELDS,
        manual_values=manual_values,
        defaults=defaults,
        td_sample=td_sample,
        asd_sample=asd_sample,
    )


# =========================================================================
# 2C. EYE-TRACKING PREDICTOR (LIVE WEBCAM OR CSV UPLOAD -> ASD vs TD %)
# =========================================================================

@app.route("/eye-quiz", methods=["GET", "POST"])
def eye_quiz():
    eye_result = None
    active_mode = "webcam"
    report_id = None

    if request.method == "POST":
        active_mode = "csv"
        uploaded = request.files.get("eye_csv_file")
        if not uploaded or not uploaded.filename:
            flash("Please choose an eye-tracking .csv file to upload.", "warning")
        else:
            filename = secure_filename(uploaded.filename)
            if Path(filename).suffix.lower() != ".csv":
                flash("Only .csv files are supported for eye-tracking upload.", "warning")
            else:
                try:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        tmp_path = Path(tmpdir) / filename
                        uploaded.save(tmp_path)
                        eye_result = predict_from_eye_csv(tmp_path)
                    report_id = _store_report("eye", eye_result)
                    flash(
                        f"Eye-Tracking Prediction: {eye_result['asd_pct']}% ASD / {eye_result['td_pct']}% TD",
                        "success",
                    )
                except Exception as e:
                    flash(f"Could not process eye-tracking CSV: {e}", "warning")

    return render_template(
        "eye_quiz.html",
        title="Eye-Tracking ASD vs TD Predictor",
        active="eye_quiz",
        active_mode=active_mode,
        eye_result=eye_result,
        report_id=report_id,
    )


@app.route("/api/predict-eye-webcam", methods=["POST"])
def api_predict_eye_webcam():
    try:
        payload = request.get_json(silent=True) or {}
        frames = payload.get("frames", [])
        res = predict_from_webcam_frames(frames)
        rid = _store_report("eye", res)
        res["report_id"] = rid
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# =========================================================================
# 2D. DOWNLOADABLE PDF REPORT & SCREENING HISTORY TRACKER
# =========================================================================

@app.route("/download-report/<report_id>")
def download_report(report_id):
    payload = REPORT_CACHE.get(report_id)
    if not payload:
        abort(404, description="Report expired or not found. Please re-run the screening.")
    pdf_buf = build_screening_pdf(payload)
    kind = payload.get("kind", "screening")
    fname = f"NeuroScreen_{kind}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    return send_file(pdf_buf, mimetype="application/pdf", as_attachment=True, download_name=fname)


@app.route("/history")
def history():
    query = request.args.get("q", "").strip()
    risk_filter = request.args.get("risk", "ALL").strip()

    _, new_q = load_survey_data()
    records = []
    comparison = None

    if not new_q.empty:
        df = new_q.copy()
        if query and "Name" in df.columns:
            df = df[df["Name"].astype(str).str.contains(query, case=False, na=False)]
        if risk_filter != "ALL" and "Risk_Level" in df.columns:
            df = df[df["Risk_Level"].astype(str).str.contains(risk_filter, case=False, na=False)]

        # Longitudinal comparison if a single child name (or query) has 2+ visits
        if not df.empty and "Name" in df.columns:
            valid_named = df[df["Name"].notna() & (df["Name"].astype(str).str.strip() != "")]
            if not valid_named.empty:
                unique_names = valid_named["Name"].astype(str).str.strip().unique()
                target_name = unique_names[0] if len(unique_names) == 1 else (
                    unique_names[0] if query and len(valid_named[valid_named["Name"].astype(str).str.lower() == query.lower()]) >= 2 else None
                )
                if target_name:
                    child_visits = valid_named[valid_named["Name"].astype(str).str.strip().str.lower() == target_name.lower()]
                    if len(child_visits) >= 2 and "Risk_Percentage" in child_visits.columns:
                        first_v = child_visits.iloc[0]
                        last_v = child_visits.iloc[-1]
                        try:
                            first_pct = float(first_v.get("Risk_Percentage", 0))
                            last_pct = float(last_v.get("Risk_Percentage", 0))
                            delta = round(last_pct - first_pct, 1)
                            trend_label = (
                                "Risk score decreased over repeat screening" if delta < 0
                                else ("Risk score increased over repeat screening" if delta > 0 else "Risk score unchanged")
                            )
                            comparison = {
                                "child_name": target_name,
                                "visit_count": len(child_visits),
                                "first_pct": first_pct,
                                "latest_pct": last_pct,
                                "delta": delta,
                                "first_date": str(first_v.get("Submitted at", "-")),
                                "latest_date": str(last_v.get("Submitted at", "-")),
                                "first_age": first_v.get("Age_Months", "-") if pd.notna(first_v.get("Age_Months")) else "-",
                                "latest_age": last_v.get("Age_Months", "-") if pd.notna(last_v.get("Age_Months")) else "-",
                                "first_flags": int(first_v["Total_Flags"]) if pd.notna(first_v.get("Total_Flags")) else "-",
                                "latest_flags": int(last_v["Total_Flags"]) if pd.notna(last_v.get("Total_Flags")) else "-",
                                "trend_label": trend_label,
                            }
                        except Exception:
                            pass

        records = df.iloc[::-1].fillna("-").to_dict(orient="records")

    return render_template(
        "history.html",
        title="Screening History & Progress Tracker",
        active="history",
        records=records,
        query=query,
        risk_filter=risk_filter,
        comparison=comparison,
    )


# =========================================================================
# 3. EEG SIGNAL ANALYSIS (SFARI 103 + MENDELEY 28)
# =========================================================================

@app.route("/eeg-analysis")
def eeg_analysis():
    dataset = request.args.get("dataset", "sfari")
    if dataset not in ("sfari", "mendeley"):
        dataset = "sfari"

    if dataset == "sfari":
        sfari_df = load_sfari_features()
        sfari_list = sfari_df[["Participant_ID", "Label", "n_eeg_channels", "duration_seconds"]].to_dict(orient="records")
        selected_id = request.args.get("subject_id", sfari_list[0]["Participant_ID"])
        matched = sfari_df[sfari_df["Participant_ID"] == selected_id]
        if matched.empty:
            selected_id = sfari_list[0]["Participant_ID"]
            matched = sfari_df[sfari_df["Participant_ID"] == selected_id]

        selected_row = matched.iloc[0].to_dict()
        true_y = 1 if selected_row["Label"] == "ASD" else 0

        # Resolve BDF path from SFARI Excel
        plot_b64 = None
        if SFARI_EXCEL.exists():
            inv = pd.read_excel(SFARI_EXCEL, sheet_name="Recording Details")
            inv_match = inv[inv["Participant ID"] == selected_id]
            if not inv_match.empty:
                bdf_path = SFARI_RAW_DIR / str(inv_match.iloc[0]["Relative File Path"])
                plot_b64 = plot_sfari_bdf(bdf_path)

        # Predictions from uploaded SFARI models
        feat_cols = joblib.load(MODELS_DIR / "sfari_feature_columns.joblib")
        X_in = pd.DataFrame([[selected_row[c] for c in feat_cols]], columns=feat_cols)

        predictions = []
        for mname, fname in [
            ("SFARI Random Forest", "sfari_random_forest.joblib"),
            ("SFARI Logistic Regression", "sfari_logistic_regression.joblib"),
        ]:
            model = joblib.load(MODELS_DIR / fname)
            pred = int(model.predict(X_in)[0])
            prob = float(model.predict_proba(X_in)[0][1])
            predictions.append({
                "model_name": mname,
                "pred": pred,
                "pred_label": "ASD (1)" if pred == 1 else "TD (0)",
                "prob": prob,
                "match": pred == true_y,
            })

        return render_template(
            "eeg_analysis.html",
            title="EEG Signal Processing & Inference",
            active="eeg_analysis",
            dataset="sfari",
            sfari_list=sfari_list,
            selected_id=selected_id,
            selected_row=selected_row,
            plot_b64=plot_b64,
            predictions=predictions,
        )

    else:
        mend_df = load_mendeley_combined()
        mendeley_list = mend_df[["participant_id", "Class"]].to_dict(orient="records")
        selected_id = request.args.get("subject_id", mendeley_list[0]["participant_id"])
        matched = mend_df[mend_df["participant_id"] == selected_id]
        if matched.empty:
            selected_id = mendeley_list[0]["participant_id"]
            matched = mend_df[mend_df["participant_id"] == selected_id]

        selected_row = matched.iloc[0].to_dict()
        true_y = int(selected_row["Class"])

        raw_csv = find_mendeley_eeg_csv(MENDELEY_DIR, selected_id)
        plot_b64 = plot_mendeley_csv(raw_csv) if raw_csv else None

        comb_cols = joblib.load(MODELS_DIR / "mendeley_feature_columns.joblib")
        eeg_cols = joblib.load(MODELS_DIR / "eeg_feature_columns.joblib")
        X_comb = pd.DataFrame([[selected_row[c] for c in comb_cols]], columns=comb_cols)
        X_eeg = pd.DataFrame([[selected_row[c] for c in eeg_cols]], columns=eeg_cols)

        predictions = []
        for mname, fname, X_use in [
            ("Combined EEG+MCHAT (Random Forest)", "mendeley_random_forest.joblib", X_comb),
            ("Combined EEG+MCHAT (Logistic Regression)", "mendeley_logistic_regression.joblib", X_comb),
            ("EEG-Only (Random Forest, 32 features)", "eeg_only_model.joblib", X_eeg),
        ]:
            model = joblib.load(MODELS_DIR / fname)
            pred = int(model.predict(X_use)[0])
            prob = float(model.predict_proba(X_use)[0][1])
            predictions.append({
                "model_name": mname,
                "pred": pred,
                "pred_label": "ASD (1)" if pred == 1 else "Control (0)",
                "prob": prob,
                "match": pred == true_y,
            })

        return render_template(
            "eeg_analysis.html",
            title="EEG Signal Processing & Inference",
            active="eeg_analysis",
            dataset="mendeley",
            mendeley_list=mendeley_list,
            selected_id=selected_id,
            selected_row=selected_row,
            plot_b64=plot_b64,
            predictions=predictions,
        )


# =========================================================================
# 4. EYE-TRACKING ANALYSIS (AUTISMBD 72)
# =========================================================================

@app.route("/eye-tracking")
def eye_tracking():
    meta_df, feat_df = load_eye_data()
    participants = meta_df[["participant_id", "group", "age_years", "sex"]].to_dict(orient="records")

    selected_id = request.args.get("participant_id", participants[0]["participant_id"])
    meta_match = meta_df[meta_df["participant_id"] == selected_id]
    feat_match = feat_df[feat_df["participant_id"] == selected_id]

    if meta_match.empty or feat_match.empty:
        selected_id = participants[0]["participant_id"]
        meta_match = meta_df[meta_df["participant_id"] == selected_id]
        feat_match = feat_df[feat_df["participant_id"] == selected_id]

    meta = meta_match.iloc[0].to_dict()
    feat = feat_match.iloc[0].to_dict()
    true_y = int(meta["label"])

    plot_b64 = plot_eye_tracking_session(AUTISMBD_DIR / str(meta["file"]))

    eye_cols = joblib.load(MODELS_DIR / "autismbd_feature_columns.joblib")
    X_in = pd.DataFrame([[feat[c] for c in eye_cols]], columns=eye_cols)

    predictions = []
    for mname, fname in [
        ("AutismBD Random Forest (0.916 AUC)", "autismbd_random_forest.joblib"),
        ("AutismBD Logistic Regression (0.837 AUC)", "autismbd_logistic_regression.joblib"),
    ]:
        model = joblib.load(MODELS_DIR / fname)
        pred = int(model.predict(X_in)[0])
        prob = float(model.predict_proba(X_in)[0][1])
        predictions.append({
            "model_name": mname,
            "pred": pred,
            "pred_label": "ASD (1)" if pred == 1 else "TD (0)",
            "prob": prob,
            "match": pred == true_y,
        })

    return render_template(
        "eye_tracking.html",
        title="AutismBD Eye-Tracking Analysis",
        active="eye_tracking",
        participants=participants,
        selected_id=selected_id,
        meta=meta,
        feat=feat,
        plot_b64=plot_b64,
        predictions=predictions,
    )


# =========================================================================
# 5. M-CHAT & SURVEY ANALYTICS
# =========================================================================

@app.route("/analytics")
def analytics():
    mend_df = load_mendeley_combined()
    orig_q, new_q = load_survey_data()

    question_stats = []
    for q in MCHAT_QUESTIONS:
        idx = q["id"]
        q_col = f"Q{idx}"

        m_asd_yes = int((mend_df[mend_df["Class"] == 1][q_col] == 1).sum())
        m_ctrl_yes = int((mend_df[mend_df["Class"] == 0][q_col] == 1).sum())

        total_yes = int((mend_df[q_col] == 1).sum())
        total_no = int((mend_df[q_col] == 0).sum())

        if not orig_q.empty:
            prefix = f"{idx}."
            matched_cols = [c for c in orig_q.columns if str(c).strip().startswith(prefix)]
            if matched_cols:
                vals = orig_q[matched_cols[0]].astype(str).str.strip().str.lower()
                total_yes += int(vals.isin(["yes", "y", "1", "true"]).sum())
                total_no += int(vals.isin(["no", "n", "0", "false"]).sum())

        if not new_q.empty and q_col in new_q.columns:
            vals = new_q[q_col].astype(str).str.strip().str.lower()
            total_yes += int(vals.isin(["yes", "y", "1"]).sum())
            total_no += int(vals.isin(["no", "n", "0"]).sum())

        denom = total_yes + total_no
        pct_yes = round(total_yes / denom * 100.0, 1) if denom > 0 else 0.0

        question_stats.append({
            "num": idx,
            "question": q["text"],
            "m_asd_yes": m_asd_yes,
            "m_ctrl_yes": m_ctrl_yes,
            "total_yes": total_yes,
            "total_no": total_no,
            "pct_yes": pct_yes,
        })

    recent_submissions = new_q.tail(25).iloc[::-1].fillna("-").to_dict(orient="records") if not new_q.empty else []

    return render_template(
        "analytics.html",
        title="M-CHAT & Survey Response Analytics",
        active="analytics",
        mendeley_count=len(mend_df),
        original_count=len(orig_q),
        new_count=len(new_q),
        question_stats=question_stats,
        recent_submissions=recent_submissions,
    )


# =========================================================================
# 6. DATASET EXPLORER
# =========================================================================

@app.route("/dataset-explorer")
def dataset_explorer():
    sfari_feat = load_sfari_features()
    if SFARI_EXCEL.exists():
        inv = pd.read_excel(SFARI_EXCEL, sheet_name="Recording Details")
        sfari_merged = pd.merge(
            inv,
            sfari_feat[["Participant_ID", "n_eeg_channels", "sampling_frequency", "duration_seconds"]],
            left_on="Participant ID",
            right_on="Participant_ID",
            how="left",
        )
        sfari_rows = sfari_merged.to_dict(orient="records")
    else:
        sfari_rows = sfari_feat.rename(columns={"Participant_ID": "Participant ID", "Label": "Group"}).to_dict(orient="records")

    eye_meta, _ = load_eye_data()
    eye_rows = eye_meta.to_dict(orient="records")

    mend_df = load_mendeley_combined().copy()
    q_cols = [f"Q{i}" for i in range(1, 24)]
    mend_df["mchat_yes_sum"] = mend_df[q_cols].sum(axis=1).astype(int)
    mendeley_rows = mend_df.to_dict(orient="records")

    arff_df = load_arff_dataframe()
    arff_rows = arff_df.head(60).to_dict(orient="records")

    return render_template(
        "dataset_explorer.html",
        title="Unified Dataset Explorer",
        active="dataset_explorer",
        sfari_rows=sfari_rows,
        eye_rows=eye_rows,
        mendeley_rows=mendeley_rows,
        arff_rows=arff_rows,
    )


# =========================================================================
# 7. MODEL BENCHMARKS
# =========================================================================

@app.route("/model-performance")
def model_performance():
    eye_repeated = pd.read_csv(ANALYSIS_DIR / "autismbd_repeated_cv_results.csv").to_dict(orient="records")
    sfari_repeated = pd.read_csv(ANALYSIS_DIR / "sfari_repeated_cv_results.csv").to_dict(orient="records")
    sfari_holdout = pd.read_csv(ANALYSIS_DIR / "sfari_model_comparison.csv").to_dict(orient="records")

    mend_saved_df = pd.read_csv(ANALYSIS_DIR / "mendeley_model_comparison.csv")
    if "Unnamed: 0" in mend_saved_df.columns:
        mend_saved_df = mend_saved_df.rename(columns={"Unnamed: 0": "Model"})
    mendeley_saved = mend_saved_df.to_dict(orient="records")

    benchmarks = json.loads((REPORTS_DIR / "unified_cv_benchmarks.json").read_text(encoding="utf-8"))

    return render_template(
        "model_performance.html",
        title="Cross-Validated Model Benchmarks",
        active="model_performance",
        eye_repeated=eye_repeated,
        sfari_repeated=sfari_repeated,
        sfari_holdout=sfari_holdout,
        mendeley_saved=mendeley_saved,
        benchmarks=benchmarks,
    )


# =========================================================================
# 8. ABOUT PROJECT
# =========================================================================

@app.route("/about")
def about():
    return render_template("about.html", title="About Multimodal Project", active="about")


if __name__ == "__main__":
    print("\n" + "=" * 68)
    print("NEUROSCREEN AI — MULTIMODAL SCREENING SYSTEM (v2)")
    print("=" * 68)
    print("• SFARI EEG (ds006780)       : 103 BDF subjects (40 TD, 63 ASD)")
    print("• AutismBD Eye-Tracking      : 72 webcam sessions (36 TD, 36 ASD)")
    print("• Mendeley EEG + M-CHAT      : 28 paired subjects (13 CTRL, 15 ASD)")
    print("• Child Behavioral ARFF      : 292 records (151 NO, 141 YES)")
    print("• Interactive Risk Quiz      : http://127.0.0.1:5000/risk-screening")
    print("• Dashboard URL              : http://127.0.0.1:5000")
    print("=" * 68 + "\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
