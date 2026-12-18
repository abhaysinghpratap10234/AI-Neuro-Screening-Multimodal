
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data_analysis" / "autismbd_eye_features.csv"

# Load dataset
df = pd.read_csv(DATA_FILE)

print("Dataset loaded:", DATA_FILE.name)
print("Dataset shape:", df.shape)

print("\nClass distribution:")
print(df["label"].value_counts())

# Remove participant ID and target label from input features
X = df.drop(columns=["participant_id", "label"])
y = df["label"]

# Keep only numerical features
X = X.select_dtypes(include=[np.number])

print("\nNumber of input features:", X.shape[1])

# Machine learning pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        class_weight="balanced",
        random_state=42
    ))
])

# Stratified 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Evaluate model
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

results = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring
)

print("\n===== EYE-TRACKING 5-FOLD RESULTS =====")

for metric in scoring:
    scores = results[f"test_{metric}"]

    print(
        f"{metric.capitalize()}: "
        f"{scores.mean():.3f} (+/- {scores.std():.3f})"
    )

print("\nIndividual fold accuracies:")
print(results["test_accuracy"])

print("\nEye-tracking model evaluation complete!")
