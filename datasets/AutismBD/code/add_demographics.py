"""Checks the authors' per-child demographics and adds them to participants_metadata.csv.

1. Fill demographics_template.csv with the REAL values from the consent forms or
   enrolment registers (sex: F/M; age_years: integer; recruitment_setting:
   autism_centre, autism_school, general_school or home).
2. Run:  python add_demographics.py <dataset_root> <filled_template.csv>

The script stops with an error if any value is missing or invalid, or if the
totals do not match the group-level numbers reported in the data article
(Table 6). Only when every check passes are the three columns added to
participants_metadata.csv.
"""
import os, sys
import pandas as pd


def ids(x):
    x = list(x)
    return ", ".join(x[:5]) + (f" ... ({len(x)} in total)" if len(x) > 5 else "")

EXPECTED = {  # Table 6 of the data article
    "ASD": {"n": 36, "sex": {"M": 29, "F": 7}, "age": (4, 14),
            "setting": {"autism_centre": 12, "autism_school": 24}},
    "TD": {"n": 36, "sex": {"M": 23, "F": 13}, "age": (6, 14),
           "setting": {"general_school": 32, "home": 4}},
}

root, demo_path = sys.argv[1], sys.argv[2]
meta_path = os.path.join(root, "participants_metadata.csv")
meta = pd.read_csv(meta_path)
demo = pd.read_csv(demo_path, dtype={"participant_id": str})
errors = []

if set(demo.participant_id) != set(meta.participant_id):
    errors.append("participant_id values do not match participants_metadata.csv")
for col in ["sex", "age_years", "recruitment_setting"]:
    if demo[col].isna().any():
        errors.append(f"missing values in {col}: {ids(demo.loc[demo[col].isna(), 'participant_id'])}")
demo["group"] = demo.participant_id.str.split("_").str[0]
bad_sex = ~demo.sex.isin(["M", "F"])
if bad_sex.any():
    errors.append(f"sex must be M or F: {ids(demo.loc[bad_sex, 'participant_id'])}")
for g, e in EXPECTED.items():
    d = demo[demo.group == g]
    if len(d) != e["n"]:
        errors.append(f"{g}: expected {e['n']} children, found {len(d)}")
    for k, v in e["sex"].items():
        if (d.sex == k).sum() != v:
            errors.append(f"{g}: expected {v} with sex={k}, found {(d.sex == k).sum()}")
    for k, v in e["setting"].items():
        if (d.recruitment_setting == k).sum() != v:
            errors.append(f"{g}: expected {v} in {k}, found {(d.recruitment_setting == k).sum()}")
    other = ~d.recruitment_setting.isin(list(e["setting"]))
    if other.any():
        errors.append(f"{g}: unexpected recruitment_setting for {ids(d.loc[other, 'participant_id'])}")
    age = pd.to_numeric(d.age_years, errors="coerce")
    if age.isna().any() or age.min() < e["age"][0] or age.max() > e["age"][1]:
        errors.append(f"{g}: ages must be numbers within {e['age'][0]}-{e['age'][1]} years")

if errors:
    print("NOT ADDED. Please correct the template:\n  - " + "\n  - ".join(errors))
    sys.exit(1)

out = meta.drop(columns=[c for c in ["sex", "age_years", "recruitment_setting"] if c in meta], errors="ignore")
out = out.merge(demo[["participant_id", "sex", "age_years", "recruitment_setting"]], on="participant_id")
cols = ["participant_id", "group", "label", "sex", "age_years", "recruitment_setting"]
out = out[cols + [c for c in out.columns if c not in cols]]
out.to_csv(meta_path, index=False)
print("All checks passed; demographics added to", meta_path)
