
from pathlib import Path
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data_analysis" / "combined_eeg_mchat.csv"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD DATA
# ==================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", DATA_PATH)
print("Dataset shape:", df.shape)


# ==================================================
# 3. PREPARE FEATURES AND LABELS
# ==================================================

y = pd.to_numeric(df["Class"], errors="raise").astype(int)

# EEG feature columns
eeg_columns = [
    column for column in df.columns
    if column.startswith(
        ("cv_", "entropy_", "kurtosis_", "skewness_")
    )
]

# M-CHAT questionnaire feature columns
mchat_columns = [
    column for column in df.columns
    if column not in [
        "Class",
        "Participants",
        "participant_id",
        "Name"
    ]
    and not column.startswith(
        ("cv_", "entropy_", "kurtosis_", "skewness_")
    )
]

# Convert all selected features to numeric
for column in eeg_columns + mchat_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Remove questionnaire columns with no usable values
mchat_columns = [
    column for column in mchat_columns
    if df[column].notna().any()
]

feature_columns = eeg_columns + mchat_columns

X = df[feature_columns]

print("\nEEG features:", len(eeg_columns))
print("M-CHAT features:", len(mchat_columns))
print("Total features:", len(feature_columns))

print("\nClass distribution:")
print(y.value_counts().sort_index())


# ==================================================
# 4. DEFINE THE TWO MODELS
# ==================================================

logistic_regression = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

random_forest = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        class_weight="balanced",
        random_state=42
    ))
])


# ==================================================
# 5. CROSS-VALIDATION
# ==================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}


# ==================================================
# 6. COMPARE BOTH MODELS
# ==================================================

models = {
    "Logistic Regression": logistic_regression,
    "Random Forest": random_forest
}

results_summary = {}

print("\n====================================")
print("MODEL COMPARISON")
print("====================================")

for model_name, model in models.items():

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring
    )

    metrics = {
        metric: results[f"test_{metric}"].mean()
        for metric in scoring
    }

    results_summary[model_name] = metrics

    print(f"\n{model_name}")

    for metric, value in metrics.items():
        print(f"{metric.upper():10s}: {value:.3f}")


# ==================================================
# 7. TRAIN BOTH MODELS ON ALL 28 PARTICIPANTS
# ==================================================

print("\n====================================")
print("SAVING TRAINED MODELS")
print("====================================")

logistic_regression.fit(X, y)
random_forest.fit(X, y)

joblib.dump(
    logistic_regression,
    MODEL_DIR / "mendeley_logistic_regression.joblib"
)

joblib.dump(
    random_forest,
    MODEL_DIR / "mendeley_random_forest.joblib"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "mendeley_feature_columns.joblib"
)

print("Logistic Regression model saved.")
print("Random Forest model saved.")
print("Feature columns saved.")


# ==================================================
# 8. SAVE COMPARISON RESULTS
# ==================================================

results_df = pd.DataFrame(results_summary).T

results_path = (
    PROJECT_DIR
    / "data_analysis"
    / "mendeley_model_comparison.csv"
)

results_df.to_csv(results_path)

print("\nComparison results saved to:")
print(results_path)

print("\nCompleted successfully!")
