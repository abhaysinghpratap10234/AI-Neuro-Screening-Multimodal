
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data_analysis" / "combined_eeg_features.csv"

df = pd.read_csv(DATA_FILE)

print("Combined dataset shape:", df.shape)
print("Class counts:")
print(df["Class"].value_counts())

X = df.drop(columns=["Name", "Class"])
y = df["Class"]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0)
}

results = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring
)

print("\n===== COMBINED EEG 5-FOLD RESULTS =====")

for metric in scoring:
    scores = results[f"test_{metric}"]
    print(f"{metric.capitalize()}: {scores.mean():.3f} (+/- {scores.std():.3f})")

print("\nFold accuracies:")
print(results["test_accuracy"])
