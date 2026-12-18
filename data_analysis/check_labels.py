
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_DIR / "datasets"

# AutismBD participant labels
autismbd_metadata = next(
    DATASETS_DIR.rglob("participants_metadata.csv"),
    None
)

if autismbd_metadata:
    df = pd.read_csv(autismbd_metadata)

    print("\nAUTISMBD LABEL COUNTS")
    print(df["label"].value_counts())

    print("\nAutismBD participant count:", df["participant_id"].nunique())

# Mendeley M-CHAT labels
for file in DATASETS_DIR.rglob("*M-CHAT.csv"):
    df = pd.read_csv(file)

    print("\nMENDELEY FILE:", file.name)
    print("Rows:", len(df))
    print("Columns:", list(df.columns))

# Mendeley EEG feature labels
for file in DATASETS_DIR.rglob("Coefficient Of Variation.csv"):
    df = pd.read_csv(file)

    print("\nMENDELEY EEG FEATURE LABELS")
    print(df["Class"].value_counts())
