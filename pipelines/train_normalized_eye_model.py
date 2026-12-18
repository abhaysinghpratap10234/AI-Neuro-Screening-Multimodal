"""
pipelines/train_normalized_eye_model.py
---------------------------------------
Trains a resolution- and seating-distance-independent AutismBD Eye-Tracking model
using the dataset's official normalized per-command features (AutismBD/code/features.py).
This enables live browser webcam predictions across varying laptops and distances.
"""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
AUTISMBD_DIR = BASE_DIR / "datasets" / "AutismBD"
MODELS_DIR = BASE_DIR / "models"

sys.path.insert(0, str(AUTISMBD_DIR / "code"))
from features import load as load_raw_eye, participant_features  # noqa: E402


def train_normalized_eye_models():
    print("Loading 72 AutismBD raw eye-tracking recordings...")
    raw_df = load_raw_eye(str(AUTISMBD_DIR))
    feat_df = participant_features(raw_df)

    y = feat_df["label"].astype(int)
    X = feat_df.drop(columns=["label"]).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=True) > 1]

    feature_cols = list(X.columns)
    print(f"Normalized feature table: {X.shape[0]} participants x {X.shape[1]} features")
    print(f"Label distribution: TD={(y==0).sum()}, ASD={(y==1).sum()}")

    models = {
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42
            )),
        ]),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=42
            )),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    for name, pipe in models.items():
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
        preds = cross_val_predict(pipe, X, y, cv=cv, method="predict")
        cm = confusion_matrix(y, preds)
        print(
            f"{name}: Acc={np.mean(scores['test_accuracy']):.3f}, "
            f"F1={np.mean(scores['test_f1']):.3f}, "
            f"ROC-AUC={np.mean(scores['test_roc_auc']):.3f} | CM={cm.tolist()}"
        )
        pipe.fit(X, y)

    joblib.dump(models["Random Forest"], MODELS_DIR / "autismbd_normalized_rf.joblib")
    joblib.dump(models["Logistic Regression"], MODELS_DIR / "autismbd_normalized_lr.joblib")
    joblib.dump(feature_cols, MODELS_DIR / "autismbd_normalized_columns.joblib")
    print("Saved normalized AutismBD models successfully!")


if __name__ == "__main__":
    train_normalized_eye_models()
