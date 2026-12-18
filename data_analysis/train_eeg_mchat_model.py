
from pathlib import Path
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_DIR / "datasets" / "Mendeley_EEG_MCHAT"
ANALYSIS_DIR = PROJECT_DIR / "data_analysis"

print("Searching dataset folder:")
print(DATASET_ROOT)


# ==================================================
# 2. FIND FILES AUTOMATICALLY
# ==================================================

def find_file(filename):
    matches = list(DATASET_ROOT.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"\nCould not find: {filename}\n"
            f"Searched inside: {DATASET_ROOT}"
        )

    print(f"Found {filename}:")
    print(matches[0])

    return matches[0]


# ==================================================
# 3. NORMALIZE PARTICIPANT IDs
# ==================================================

def normalize_id(value):
    value = str(value).strip()
    value = value.replace(".csv", "")
    value = value.replace("EEG_", "")
    return value


# ==================================================
# 4. LOAD EEG FEATURE FILES
# ==================================================

feature_files = {
    "cv": "Coefficient Of Variation.csv",
    "entropy": "Entropy.csv",
    "kurtosis": "Kurtosis.csv",
    "skewness": "Skewness.csv",
}

combined_eeg = None

for feature_name, file_name in feature_files.items():

    file_path = find_file(file_name)

    df = pd.read_csv(file_path)

    if "Name" not in df.columns or "Class" not in df.columns:
        raise ValueError(
            f"{file_name} must contain Name and Class columns."
        )

    df["participant_id"] = df["Name"].apply(normalize_id)

    if df["participant_id"].duplicated().any():
        raise ValueError(
            f"Duplicate participant IDs in {file_name}"
        )

    feature_columns = [
        column for column in df.columns
        if column not in ["Name", "Class", "participant_id"]
    ]

    renamed_columns = {
        column: f"{feature_name}_{column}"
        for column in feature_columns
    }

    df = df.rename(columns=renamed_columns)

    renamed_feature_columns = list(renamed_columns.values())

    df = df[
        ["participant_id", "Class"] + renamed_feature_columns
    ]

    if combined_eeg is None:
        combined_eeg = df

    else:

        label_check = combined_eeg[
            ["participant_id", "Class"]
        ].merge(
            df[["participant_id", "Class"]],
            on="participant_id",
            suffixes=("_old", "_new"),
            validate="one_to_one"
        )

        if not (
            label_check["Class_old"] ==
            label_check["Class_new"]
        ).all():
            raise ValueError(
                f"Class labels do not match in {file_name}"
            )

        combined_eeg = combined_eeg.merge(
            df.drop(columns="Class"),
            on="participant_id",
            how="inner",
            validate="one_to_one"
        )


# ==================================================
# 5. LOAD M-CHAT QUESTIONNAIRE FILES
# ==================================================

asd_mchat_path = find_file("ASD-M-CHAT.csv")
ctrl_mchat_path = find_file("CTRL-M-CHAT.csv")

asd_mchat = pd.read_csv(asd_mchat_path)
ctrl_mchat = pd.read_csv(ctrl_mchat_path)

mchat = pd.concat(
    [asd_mchat, ctrl_mchat],
    ignore_index=True
)

if "Participants" not in mchat.columns:
    raise ValueError(
        "M-CHAT CSV files must contain a Participants column."
    )

mchat["participant_id"] = mchat["Participants"].apply(normalize_id)

if mchat["participant_id"].duplicated().any():
    raise ValueError(
        "Duplicate participant IDs found in M-CHAT data."
    )


# ==================================================
# 6. MERGE EEG AND M-CHAT
# ==================================================

combined = combined_eeg.merge(
    mchat,
    on="participant_id",
    how="inner",
    validate="one_to_one"
)

print("\n========== PARTICIPANT MATCHING ==========")

print("EEG participants:", len(combined_eeg))
print("M-CHAT participants:", len(mchat))
print("Matched participants:", len(combined))

if len(combined) != 28:
    print("WARNING: Expected 28 matched participants.")

if combined["participant_id"].nunique() != len(combined):
    raise ValueError("Duplicate participant IDs after merging.")

print("Participant IDs merged successfully.")


# ==================================================
# 7. PREPARE FEATURES AND LABELS
# ==================================================

y = pd.to_numeric(combined["Class"], errors="raise").astype(int)

# EEG feature columns
eeg_columns = [
    column for column in combined.columns
    if column.startswith(
        ("cv_", "entropy_", "kurtosis_", "skewness_")
    )
]

# M-CHAT questionnaire columns
mchat_columns = [
    column for column in mchat.columns
    if column not in ["Participants", "participant_id"]
]

# Convert questionnaire responses to numeric
for column in mchat_columns:
    combined[column] = pd.to_numeric(
        combined[column],
        errors="coerce"
    )

# Remove columns that contain no numeric values
mchat_columns = [
    column for column in mchat_columns
    if combined[column].notna().any()
]

X_eeg = combined[eeg_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

X_combined = combined[eeg_columns + mchat_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

print("\n========== FEATURE CHECK ==========")

print("EEG feature count:", len(eeg_columns))
print("M-CHAT feature count:", len(mchat_columns))
print("Combined feature count:", X_combined.shape[1])

print("\nClass distribution:")
print(y.value_counts().sort_index())


# ==================================================
# 8. CREATE MACHINE LEARNING MODEL
# ==================================================

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        class_weight="balanced",
        random_state=42
    ))
])


# ==================================================
# 9. CROSS-VALIDATION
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
    "f1": "f1"
}


# ==================================================
# 10. COMPARE EEG-ONLY AND EEG + M-CHAT MODELS
# ==================================================

print("\n========== MODEL COMPARISON ==========")

for model_name, X in [
    ("EEG Only", X_eeg),
    ("EEG + M-CHAT", X_combined)
]:

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring
    )

    print(f"\n{model_name}")

    print(
        "Accuracy :",
        round(results["test_accuracy"].mean(), 3)
    )

    print(
        "Precision:",
        round(results["test_precision"].mean(), 3)
    )

    print(
        "Recall   :",
        round(results["test_recall"].mean(), 3)
    )

    print(
        "F1 Score :",
        round(results["test_f1"].mean(), 3)
    )


# ==================================================
# 11. SAVE MERGED DATASET
# ==================================================

output_path = ANALYSIS_DIR / "combined_eeg_mchat.csv"

combined.to_csv(
    output_path,
    index=False
)

print("\n========== COMPLETED ==========")
print("Merged dataset saved at:")
print(output_path)
