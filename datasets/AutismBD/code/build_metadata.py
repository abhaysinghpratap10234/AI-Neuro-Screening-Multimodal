"""Builds participants_metadata.csv from the CSV recordings.
Usage: python build_metadata.py <dataset_root>
Writes <dataset_root>/participants_metadata.csv with one row per child.
Demographics (sex, age, recruitment setting) are reported at group level in the
data article (Table 4) and are not included per participant."""
import os, sys
import numpy as np, pandas as pd
from features import load

root = sys.argv[1]
A = load(root)
g = A.groupby("pid")
M = pd.DataFrame({
    "participant_id": g.size().index,
    "group": np.where(g.label.first().values == 1, "ASD", "TD"),
    "label": g.label.first().values,
    "file": [f"{'ASD' if l == 1 else 'TD'}/{p}.csv" for p, l in zip(g.size().index, g.label.first().values)],
    "n_rows": g.size().values,
    "duration_s": g.timestamp.max().round(3).values,
    "frame_rate_hz": (g.size() / g.timestamp.max()).round(2).values,
    "no_face_pct": (g.blink_state.apply(lambda s: (s == "NO_FACE").mean()) * 100).round(2).values,
    "left_eye_missing_pct": (g.left_eye_x.apply(lambda s: s.isna().mean()) * 100).round(2).values,
    "right_eye_missing_pct": (g.right_eye_x.apply(lambda s: s.isna().mean()) * 100).round(2).values,
    "resolution_px": "640x480",
})
M = M.sort_values(["label", "participant_id"], ascending=[False, True])
M.to_csv(os.path.join(root, "participants_metadata.csv"), index=False)
print(M.groupby("group")[["n_rows", "frame_rate_hz", "no_face_pct"]].median())
