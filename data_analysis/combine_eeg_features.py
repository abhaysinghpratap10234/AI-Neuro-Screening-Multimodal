
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_DIR / "datasets"
OUTPUT_DIR = PROJECT_DIR / "data_analysis"

feature_names = [
    "Coefficient Of Variation",
    "Entropy",
    "Kurtosis",
    "Skewness"
]

feature_tables = []

for feature_name in feature_names:
    matches = list(DATASETS_DIR.rglob(f"{feature_name}.csv"))

    if not matches:
        raise FileNotFoundError(f"Could not find {feature_name}.csv")

    df = pd.read_csv(matches[0])

    if "Name" not in df.columns or "Class" not in df.columns:
        raise ValueError(f"Missing Name or Class column in {feature_name}")

    df = df.sort_values("Name").reset_index(drop=True)

    print(f"\n{feature_name}")
    print("Participants:", len(df))
    print("Class counts:")
    print(df["Class"].value_counts())

    feature_tables.append(df)

# Check participant IDs and labels match
reference = feature_tables[0]

for df in feature_tables[1:]:
    if not reference["Name"].equals(df["Name"]):
        raise ValueError("Participant order/IDs do not match!")

    if not reference["Class"].equals(df["Class"]):
        raise ValueError("Class labels do not match!")

print("\nAll participant IDs and labels match.")

# Keep participant and label once; combine numeric feature columns
combined = reference[["Name", "Class"]].copy()

for feature_name, df in zip(feature_names, feature_tables):
    numeric_columns = [
        column for column in df.columns
        if column not in ["Name", "Class"]
    ]

    for column in numeric_columns:
        combined[f"{feature_name}_{column}"] = df[column]

output_file = OUTPUT_DIR / "combined_eeg_features.csv"
combined.to_csv(output_file, index=False)

print("\nCombined EEG feature file created!")
print("Shape:", combined.shape)
print("Saved at:", output_file)
