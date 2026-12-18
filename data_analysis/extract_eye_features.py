
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_DIR / "datasets"
OUTPUT_DIR = PROJECT_DIR / "data_analysis"

# Find participant metadata
metadata_file = next(
    DATASETS_DIR.rglob("participants_metadata.csv"),
    None
)

if metadata_file is None:
    raise FileNotFoundError("participants_metadata.csv not found")

metadata = pd.read_csv(metadata_file)

print("Total participants:", len(metadata))
print("\nParticipant labels:")
print(metadata["label"].value_counts())

# Numerical eye-tracking columns
numeric_columns = [
    "left_eye_x",
    "left_eye_y",
    "right_eye_x",
    "right_eye_y",
    "left_pupil_x",
    "left_pupil_y",
    "right_pupil_x",
    "right_pupil_y",
    "ear_left",
    "ear_right",
    "head_yaw",
    "head_pitch",
    "head_roll"
]

feature_rows = []

# Process every participant
for _, participant in metadata.iterrows():

    participant_id = participant["participant_id"]
    label = participant["label"]
    relative_file = participant["file"]

    csv_file = metadata_file.parent / relative_file

    if not csv_file.exists():
        print("Missing file:", csv_file)
        continue

    df = pd.read_csv(csv_file)

    row = {
        "participant_id": participant_id,
        "label": label
    }

    # Extract statistical features from numerical columns
    for column in numeric_columns:

        if column not in df.columns:
            continue

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        row[f"{column}_mean"] = values.mean()
        row[f"{column}_std"] = values.std()
        row[f"{column}_min"] = values.min()
        row[f"{column}_max"] = values.max()

    # Extract blink features
    if "blink_state" in df.columns:

        blink_values = (
            df["blink_state"]
            .astype(str)
            .str.upper()
            .str.strip()
        )

        blink_types = [
            "LEFT_BLINK",
            "RIGHT_BLINK",
            "BOTH_BLINK"
        ]

        for blink_type in blink_types:

            count = (blink_values == blink_type).sum()

            percentage = (
                count / len(df) * 100
                if len(df) > 0
                else 0
            )

            row[f"{blink_type.lower()}_count"] = count
            row[f"{blink_type.lower()}_percentage"] = percentage

        # Frames where face was not detected
        no_face_count = (blink_values == "NO_FACE").sum()

        row["no_face_count"] = no_face_count

        row["no_face_percentage"] = (
            no_face_count / len(df) * 100
            if len(df) > 0
            else 0
        )

    # Recording information
    row["recording_rows"] = len(df)

    feature_rows.append(row)

# Create feature table
features_df = pd.DataFrame(feature_rows)

# Save output
output_file = OUTPUT_DIR / "autismbd_eye_features.csv"

features_df.to_csv(
    output_file,
    index=False
)

print("\n====================================")
print("EYE-TRACKING FEATURE EXTRACTION DONE")
print("====================================")

print("Participants processed:", len(features_df))
print("Feature table shape:", features_df.shape)

print("\nLabel distribution:")
print(features_df["label"].value_counts())

print("\nSaved at:")
print(output_file)

print("\nFirst five participants:")
print(features_df.head())
