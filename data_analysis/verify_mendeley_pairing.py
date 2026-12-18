
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_DIR / "datasets"

asd_file = next(DATASETS_DIR.rglob("ASD-M-CHAT.csv"), None)
ctrl_file = next(DATASETS_DIR.rglob("CTRL-M-CHAT.csv"), None)

feature_file = next(
    DATASETS_DIR.rglob("Coefficient Of Variation.csv"),
    None
)

if not all([asd_file, ctrl_file, feature_file]):
    raise FileNotFoundError("Mendeley files not found.")

# Load files
asd_mchat = pd.read_csv(asd_file)
ctrl_mchat = pd.read_csv(ctrl_file)
eeg_features = pd.read_csv(feature_file)

# Combine M-CHAT data
mchat = pd.concat(
    [asd_mchat, ctrl_mchat],
    ignore_index=True
)

# Normalize M-CHAT participant IDs
mchat["participant_id"] = (
    mchat["Participants"]
    .astype(str)
    .str.replace("EEG_", "", regex=False)
)

# Normalize EEG participant IDs
eeg_features["participant_id"] = (
    eeg_features["Name"]
    .astype(str)
    .str.replace(".csv", "", regex=False)
    .str.replace("EEG_", "", regex=False)
)

# Compare IDs
mchat_ids = set(mchat["participant_id"])
eeg_ids = set(eeg_features["participant_id"])

print("M-CHAT participants:", len(mchat_ids))
print("EEG feature participants:", len(eeg_ids))

print("\nIDs in M-CHAT but not EEG:")
print(sorted(mchat_ids - eeg_ids))

print("\nIDs in EEG but not M-CHAT:")
print(sorted(eeg_ids - mchat_ids))

if mchat_ids == eeg_ids:
    print("\nSUCCESS: All EEG and M-CHAT IDs match!")
else:
    print("\nWARNING: Some IDs still do not match.")
