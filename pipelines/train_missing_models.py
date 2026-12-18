"""
pipelines/train_missing_models.py
---------------------------------
Trains and saves the complementary pipelines that did not yet have serialized
models or unified evaluation reports:
1. AutismBD Webcam Eye-Tracking models (Logistic Regression & Random Forest, 72 subjects)
2. Child Behavioral Screening ARFF models (Logistic Regression, Random Forest, SVM, 292 records)
3. Mendeley M-CHAT-only experimental model (28 paired subjects)
4. Unified JSON benchmark reports (with cross-validated confusion matrices) across all datasets.
"""

from pathlib import Path
import csv
import json
import re
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = BASE_DIR / "data_analysis"
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

A_ITEMS = [f"A{i}_Score" for i in range(1, 11)]
ARFF_TARGET = "Class/ASD"
ARFF_NUMERIC = A_ITEMS + ["age"]
ARFF_CATEGORICAL = [
    "gender",
    "ethnicity",
    "jundice",
    "austim",
    "contry_of_res",
    "used_app_before",
    "relation",
]
ARFF_FEATURES = ARFF_NUMERIC + ARFF_CATEGORICAL


def load_arff_dataframe(arff_path=None):
    if arff_path is None:
        arff_path = DATASETS_DIR / "behavioral" / "Autism-Child-Data.arff"
    arff_path = Path(arff_path)
    attrs, rows, in_data = [], [], False
    for raw_line in arff_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if not in_data:
            if line.lower().startswith("@attribute"):
                m = re.match(r"@attribute\s+('(?:[^']|'')*'|\"[^\"]*\"|\S+)\s+(.+)", line, re.I)
                if m:
                    attrs.append(m.group(1).strip("'\""))
            elif line.lower() == "@data":
                in_data = True
        else:
            try:
                vals = next(csv.reader([line], skipinitialspace=True, quotechar="'"))
            except Exception:
                vals = line.split(",")
            if len(vals) == len(attrs):
                rows.append(vals)

    df = pd.DataFrame(rows, columns=attrs)
    for col in df.columns:
        df[col] = df[col].replace({"?": np.nan, "": np.nan})
    for col in A_ITEMS + ["age", "result"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df[ARFF_TARGET].isin(["YES", "NO", "yes", "no"])].copy()
    df[ARFF_TARGET] = df[ARFF_TARGET].str.upper()
    return df


def evaluate_models_cv(models_dict, X, y, n_splits=5):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = []
    fitted = {}
    for name, pipe in models_dict.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
            preds = cross_val_predict(pipe, X, y, cv=cv, method="predict")
        cm = confusion_matrix(y, preds)
        fitted[name] = pipe.fit(X, y)
        rows.append({
            "Model": name,
            "Accuracy": float(np.mean(scores["test_accuracy"])),
            "Precision": float(np.mean(scores["test_precision"])),
            "Recall": float(np.mean(scores["test_recall"])),
            "F1": float(np.mean(scores["test_f1"])),
            "ROC_AUC": float(np.mean(scores["test_roc_auc"])),
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1]),
        })
    return rows, fitted


def train_autismbd_eye_models():
    eye_csv = ANALYSIS_DIR / "autismbd_eye_features.csv"
    df = pd.read_csv(eye_csv)
    X = df.drop(columns=["participant_id", "label"]).select_dtypes(include=[np.number])
    X = X.loc[:, X.nunique(dropna=True) > 1]
    y = df["label"].astype(int)

    feature_cols = list(X.columns)
    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42)),
        ]),
    }

    rows, fitted = evaluate_models_cv(models, X, y, n_splits=5)
    joblib.dump(fitted["Logistic Regression"], MODELS_DIR / "autismbd_logistic_regression.joblib")
    joblib.dump(fitted["Random Forest"], MODELS_DIR / "autismbd_random_forest.joblib")
    joblib.dump(feature_cols, MODELS_DIR / "autismbd_feature_columns.joblib")
    print("Trained & saved AutismBD eye-tracking models:", rows)
    return rows


def train_behavioral_arff_models():
    df = load_arff_dataframe()
    X = df[ARFF_FEATURES].copy()
    y = (df[ARFF_TARGET] == "YES").astype(int)

    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", num_pipe, ARFF_NUMERIC), ("cat", cat_pipe, ARFF_CATEGORICAL)])

    models = {
        "Logistic Regression": Pipeline([("preprocess", prep), ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))]),
        "Random Forest": Pipeline([("preprocess", prep), ("classifier", RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42))]),
        "Support Vector Machine": Pipeline([("preprocess", prep), ("classifier", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42))]),
    }

    rows, fitted = evaluate_models_cv(models, X, y, n_splits=5)
    rows.sort(key=lambda r: (r["F1"], r["ROC_AUC"]), reverse=True)
    best_name = rows[0]["Model"]

    bundle = {
        "model_name": best_name,
        "pipeline": fitted[best_name],
        "feature_names": ARFF_FEATURES,
        "metrics": rows,
        "n_samples": len(df),
        "n_asd": int((y == 1).sum()),
        "n_td": int((y == 0).sum()),
    }
    joblib.dump(bundle, MODELS_DIR / "behavioral_arff_model.joblib")
    print("Trained & saved Behavioral ARFF model:", best_name, rows[0])
    return rows


def evaluate_sfari_and_mendeley():
    # SFARI 103
    sfari_df = pd.read_csv(ANALYSIS_DIR / "sfari_eeg_features.csv")
    sfari_cols = joblib.load(MODELS_DIR / "sfari_feature_columns.joblib")
    X_sfari = sfari_df[sfari_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y_sfari = sfari_df["Label"].map({"TD": 0, "ASD": 1}).astype(int)

    sfari_models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=42)),
        ]),
    }
    sfari_rows, _ = evaluate_models_cv(sfari_models, X_sfari, y_sfari, n_splits=5)

    # Mendeley 28
    mend_df = pd.read_csv(ANALYSIS_DIR / "combined_eeg_mchat.csv")
    y_mend = mend_df["Class"].astype(int)
    eeg_cols = joblib.load(MODELS_DIR / "eeg_feature_columns.joblib")
    comb_cols = joblib.load(MODELS_DIR / "mendeley_feature_columns.joblib")
    mchat_cols = [f"Q{i}" for i in range(1, 24)]

    mend_combined_models = {
        "Combined EEG+MCHAT (Random Forest)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(n_estimators=100, max_depth=3, class_weight="balanced", random_state=42)),
        ]),
        "Combined EEG+MCHAT (Logistic Regression)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
    }
    mend_comb_rows, _ = evaluate_models_cv(mend_combined_models, mend_df[comb_cols], y_mend, n_splits=5)

    mend_eeg_models = {
        "EEG-Only (Random Forest)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(n_estimators=100, max_depth=3, class_weight="balanced", random_state=42)),
        ]),
    }
    mend_eeg_rows, _ = evaluate_models_cv(mend_eeg_models, mend_df[eeg_cols], y_mend, n_splits=5)

    mend_q_models = {
        "M-CHAT-Only (Random Forest)": Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("classifier", RandomForestClassifier(n_estimators=100, max_depth=3, class_weight="balanced", random_state=42)),
        ]),
        "M-CHAT-Only (Logistic Regression)": Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
    }
    mend_q_rows, fitted_q = evaluate_models_cv(mend_q_models, mend_df[mchat_cols], y_mend, n_splits=5)
    joblib.dump(fitted_q["M-CHAT-Only (Random Forest)"], MODELS_DIR / "mendeley_mchat_only.joblib")

    return sfari_rows, mend_comb_rows + mend_eeg_rows + mend_q_rows


def main():
    eye_rows = train_autismbd_eye_models()
    arff_rows = train_behavioral_arff_models()
    sfari_rows, mendeley_rows = evaluate_sfari_and_mendeley()

    report = {
        "autismbd_5fold_cv": eye_rows,
        "behavioral_arff_5fold_cv": arff_rows,
        "sfari_5fold_cv": sfari_rows,
        "mendeley_5fold_cv": mendeley_rows,
    }
    (REPORTS_DIR / "unified_cv_benchmarks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved unified CV benchmarks to:", REPORTS_DIR / "unified_cv_benchmarks.json")


if __name__ == "__main__":
    main()
