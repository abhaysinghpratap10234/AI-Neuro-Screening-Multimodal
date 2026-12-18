
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_DIR / "datasets"

# Find the Mendeley questionnaire files
asd_file = next(DATASETS_DIR.rglob("ASD-M-CHAT.csv"), None)
ctrl_file = next(DATASETS_DIR.rglob("CTRL-M-CHAT.csv"), None)

if asd_file is None or ctrl_file is None:
    raise FileNotFoundError(
        "Could not find ASD-M-CHAT.csv or CTRL-M-CHAT.csv"
    )

# Load questionnaire datasets
asd = pd.read_csv(asd_file)
ctrl = pd.read_csv(ctrl_file)

print("===== ASD M-CHAT =====")
print("Shape:", asd.shape)
print("Participant IDs:")
print(asd["Participants"].tolist())

print("\n===== CONTROL M-CHAT =====")
print("Shape:", ctrl.shape)
print("Participant IDs:")
print(ctrl["Participants"].tolist())

# Check for duplicate participant IDs
print("\nASD duplicate IDs:", asd["Participants"].duplicated().sum())
print("Control duplicate IDs:", ctrl["Participants"].duplicated().sum())

# Check questionnaire missing values
print("\nASD missing values:", asd.isnull().sum().sum())
print("Control missing values:", ctrl.isnull().sum().sum())

# Save a small inspection summary
summary = pd.DataFrame({
    "Dataset": ["ASD M-CHAT", "Control M-CHAT"],
    "Participants": [len(asd), len(ctrl)],
    "Questionnaire columns": [len(asd.columns) - 1, len(ctrl.columns) - 1],
    "Duplicate IDs": [
        asd["Participants"].duplicated().sum(),
        ctrl["Participants"].duplicated().sum()
    ],
    "Missing cells": [
        asd.isnull().sum().sum(),
        ctrl.isnull().sum().sum()
    ]
})

output_file = PROJECT_DIR / "data_analysis" / "mendeley_matching_summary.csv"
summary.to_csv(output_file, index=False)

print("\nSummary saved at:")
print(output_file)
