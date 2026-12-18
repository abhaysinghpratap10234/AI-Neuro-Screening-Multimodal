"""Loading and frame-rate-independent per-command features for the AutismBD dataset.

Every feature is a median, an inter-quartile range or a proportion computed
within a command category, so it does not depend on how many frames were
recorded per second. Direction responses are expressed relative to the
participant's own MIDDLE trials, which removes seating position.
"""
import glob, os
import numpy as np
import pandas as pd

CMDS = ["MIDDLE", "LEFT", "RIGHT", "UP", "DOWN", "BLINK"]


def load(root):
    frames = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*.csv"))):
        d = pd.read_csv(f, encoding="utf-8-sig")
        d["pid"] = os.path.basename(f)[:-4]
        d["label"] = int(os.path.basename(os.path.dirname(f)) == "ASD")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def iqr(s):
    return s.quantile(0.75) - s.quantile(0.25)


def participant_features(A):
    A = A.copy()
    A["iod"] = np.hypot(A.left_eye_x - A.right_eye_x, A.left_eye_y - A.right_eye_y)
    A["fx"] = (A.left_eye_x + A.right_eye_x) / 2
    A["fy"] = (A.left_eye_y + A.right_eye_y) / 2
    A["ear"] = (A.ear_left + A.ear_right) / 2
    rows = []
    for pid, d in A.groupby("pid"):
        r = {"pid": pid, "label": d.label.iloc[0]}
        iod = d.iod.median()
        o = d[d.blink_state == "OPEN"]
        mid = o[o.command == "MIDDLE"]
        ref = {c: mid[c].median() for c in ["head_yaw", "head_pitch", "head_roll", "fx", "fy"]}
        for c in CMDS:
            oc, dc = o[o.command == c], d[d.command == c]
            if c != "MIDDLE":
                for v in ["head_yaw", "head_pitch", "head_roll"]:
                    r[f"{c}_{v}_rel"] = oc[v].median() - ref[v]
                r[f"{c}_fx_rel"] = (oc.fx.median() - ref["fx"]) / iod
                r[f"{c}_fy_rel"] = (oc.fy.median() - ref["fy"]) / iod
            for v in ["head_yaw", "head_pitch", "head_roll"]:
                r[f"{c}_{v}_iqr"] = iqr(oc[v])
            r[f"{c}_fx_iqr"] = iqr(oc.fx) / iod
            r[f"{c}_fy_iqr"] = iqr(oc.fy) / iod
            r[f"{c}_ear_med"] = dc.ear.median()
            r[f"{c}_p_bothblink"] = (dc.blink_state == "BOTH_BLINK").mean()
            r[f"{c}_p_anyblink"] = dc.blink_state.str.endswith("BLINK").mean()
            r[f"{c}_p_noface"] = (dc.blink_state == "NO_FACE").mean()
            r[f"{c}_p_eyemiss"] = dc.left_eye_x.isna().mean()
        rows.append(r)
    return pd.DataFrame(rows).set_index("pid")


def sampling_rate(A):
    g = A.groupby("pid")
    return pd.DataFrame({"label": g.label.first(), "fps": g.size() / g.timestamp.max()})
