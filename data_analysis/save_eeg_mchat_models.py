
from pathlib import Path
import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_DIR / "datasets" / "Mendeley_EEG_MCHAT"
ANALYSIS_DIR = PROJECT_DIR / "data_analysis"
MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD MERGED DATASET
# ==================================================

data_path = ANALYSIS_DIR / "combined_eeg_mchat.csv"

if not data_path.exists():
    raise FileNotFoundError(
        f"Could not find merged dataset: {data_path}"
    )

df = pd.read_csv(data_path)

print("Loaded dataset:", data_path)
print("Dataset shape:", df.shape)


# ==================================================
# 3. PREPARE FEATURES AND LABELS
# ==================================================

y = df["Class"].astype(int)

eeg_columns = [
    column for column in df.columns
    if column.startswith(
        ("cv_", "entropy_", "kurtosis_", "skewness_")
    )
]

mchat_columns = [
    column for column in df.columns
    if column not in (
        ["participant_id", "Class", "Participants"]
    )
    and not column.startswith(
        ("cv_", "entropy_", "kurtosis_", "skewness_")
    )
]

# Ensure questionnaire features are numeric
for column in mchat_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

mchat_columns = [
    column for column in mchat_columns
    if df[column].notna().any()
]

X_eeg = df[eeg_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

X_combined = df[eeg_columns + mchat_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

print("\nEEG features:", len(eeg_columns))
print("M-CHAT features:", len(mchat_columns))
print("Combined features:", X_combined.shape[1])


# ==================================================
# 4. CREATE MODEL
# ==================================================

def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),

        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            class_weight="balanced",
            random_state=42
        ))
    ])


# ==================================================
# 5. TRAIN EEG-ONLY MODEL
# ==================================================

print("\nTraining EEG-only model...")

eeg_model = create_model()
eeg_model.fit(X_eeg, y)

joblib.dump(
    eeg_model,
    MODEL_DIR / "eeg_only_model.joblib"
)

print("Saved EEG-only model.")


# ==================================================
# 6. TRAIN EEG + M-CHAT MODEL
# ==================================================

print("\nTraining EEG + M-CHAT model...")

combined_model = create_model()
combined_model.fit(X_combined, y)

joblib.dump(
    combined_model,
    MODEL_DIR / "eeg_mchat_model.joblib"
)

print("Saved EEG + M-CHAT model.")


# ==================================================
# 7. SAVE FEATURE COLUMNS
# ==================================================

joblib.dump(
    eeg_columns,
    MODEL_DIR / "eeg_feature_columns.joblib"
)

joblib.dump(
    eeg_columns + mchat_columns,
    MODEL_DIR / "combined_feature_columns.joblib"
)

print("Saved feature column lists.")


# ==================================================
# 8. COMPLETED
# ==================================================

print("\n================================")
print("MODEL SAVING COMPLETED")
print("================================")

print("Models saved inside:")
print(MODEL_DIR)
