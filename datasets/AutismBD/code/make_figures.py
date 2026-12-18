"""Descriptive figures and statistics for the AutismBD data article.
Usage: python make_figures.py <dataset_root> <output_dir>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from features import load

root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.linewidth": 0.7})
TD_C, ASD_C, GRID = "#2a78d6", "#eb6834", "#e6e5e0"
CMDS = ["MIDDLE", "LEFT", "RIGHT", "UP", "DOWN", "BLINK"]

A = load(root)
A["grp"] = np.where(A.label == 1, "ASD", "TD")
A["iod"] = np.hypot(A.left_eye_x - A.right_eye_x, A.left_eye_y - A.right_eye_y)
A["fx"] = (A.left_eye_x + A.right_eye_x) / 2
A["fy"] = (A.left_eye_y + A.right_eye_y) / 2
A["ear"] = (A.ear_left + A.ear_right) / 2
S = {}

# ---------- trial structure ----------
trials = []
for pid, d in A.groupby("pid"):
    r = (d.command != d.command.shift()).cumsum()
    t = d.groupby(r).agg(cmd=("command", "first"), t0=("timestamp", "first"),
                         t1=("timestamp", "last"), n=("timestamp", "size"))
    t["pid"] = pid; t["trial"] = np.arange(1, len(t) + 1); trials.append(t)
T = pd.concat(trials); T["dur"] = T.t1 - T.t0
T["gap"] = T.groupby("pid").t0.shift(-1) - T.t1
S["n_sequences"] = int(T.groupby("pid").cmd.apply(tuple).nunique())
S["trials_per_cmd"] = T[T.pid == T.pid.iloc[0]].cmd.value_counts().to_dict()
S["window_dir_median"] = float(T[T.cmd != "BLINK"].dur.median())
S["window_blink_median"] = float(T[T.cmd == "BLINK"].dur.median())
S["iti_median"] = float(T.gap.median())
O = np.array([g.t0.values for _, g in T.groupby("pid")])
S["onset_sd_max"] = float(O.std(0).max())
S["rows_per_cmd"] = A.command.value_counts().to_dict()

# ---------- participant QC ----------
Q = A.groupby(["pid"]).agg(grp=("grp", "first"), n=("timestamp", "size"), dur=("timestamp", "max"),
                           noface=("blink_state", lambda s: (s == "NO_FACE").mean()),
                           lmiss=("left_eye_x", lambda s: s.isna().mean()),
                           rmiss=("right_eye_x", lambda s: s.isna().mean()))
Q["fps"] = Q.n / Q.dur
Q.to_csv(os.path.join(out, "participant_qc.csv"))
for g in ["ASD", "TD"]:
    q = Q[Q.grp == g]
    S[f"qc_{g}"] = dict(rows=int(q.n.sum()), n_min=int(q.n.min()), n_max=int(q.n.max()), n_med=float(q.n.median()),
                        dur_min=float(q.dur.min()), dur_max=float(q.dur.max()),
                        fps_med=float(q.fps.median()), fps_min=float(q.fps.min()), fps_max=float(q.fps.max()),
                        noface_med=float(q.noface.median() * 100), noface_max=float(q.noface.max() * 100),
                        noface_mean=float(q.noface.mean() * 100),
                        lmiss_med=float(q.lmiss.median() * 100), rmiss_med=float(q.rmiss.median() * 100),
                        fps_out=int(((q.fps < 6) | (q.fps > 10.5)).sum()))
S["rows_total"] = int(len(A))
S["noface_rows"] = int((A.blink_state == "NO_FACE").sum())
S["blink_counts"] = A.blink_state.value_counts().to_dict()
S["missing"] = A[["left_eye_x", "right_eye_x", "ear_left", "head_yaw"]].isna().sum().astype(int).to_dict()
S["ear0_left"] = float((A.ear_left == 0).mean() * 100); S["ear0_right"] = float((A.ear_right == 0).mean() * 100)
both = A.dropna(subset=["left_eye_x", "right_eye_x"])
S["left_gt_right_x"] = float((both.left_eye_x > both.right_eye_x).mean() * 100)
S["coord_max"] = dict(x=float(A[["left_eye_x", "right_eye_x", "left_pupil_x", "right_pupil_x"]].max().max()),
                      y=float(A[["left_eye_y", "right_eye_y", "left_pupil_y", "right_pupil_y"]].max().max()),
                      xmin=float(A[["left_eye_x", "right_eye_x", "left_pupil_x", "right_pupil_x"]].min().min()))
S["iod_median"] = float(A.iod.median())
S["mwu_noface_p"] = float(stats.mannwhitneyu(Q[Q.grp == "ASD"].noface, Q[Q.grp == "TD"].noface).pvalue)
S["levene_fps_p"] = float(stats.levene(Q[Q.grp == "ASD"].fps, Q[Q.grp == "TD"].fps).pvalue)

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
rng = np.random.default_rng(1)
for i, (col, lab, scale) in enumerate([("fps", "Frame rate (frames s$^{-1}$)", 1),
                                       ("noface", "Rows without face detection (%)", 100)]):
    a = ax[i]
    for j, (g, c) in enumerate([("TD", TD_C), ("ASD", ASD_C)]):
        v = Q[Q.grp == g][col].values * scale
        a.boxplot(v, positions=[j], widths=0.45, showfliers=False, medianprops=dict(color="#0b0b0b", lw=1.2),
                  boxprops=dict(color="#52514e", lw=0.8), whiskerprops=dict(color="#52514e", lw=0.8),
                  capprops=dict(color="#52514e", lw=0.8))
        a.scatter(j + rng.uniform(-0.17, 0.17, len(v)), v, s=14, color=c, edgecolor="white", linewidth=0.5,
                  zorder=3, alpha=0.95)
    a.set_xticks([0, 1]); a.set_xticklabels(["TD (n = 36)", "ASD (n = 36)"])
    a.set_ylabel(lab); a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    a.set_title(["(a) Frame rate per recording", "(b) Face-detection loss per recording"][i], loc="left")
ax[0].axhspan(6, 10.5, color="#f1f0ec", zorder=0)
ax[0].text(0.5, 6.25, "TD range", va="bottom", ha="center", fontsize=7, color="#52514e")
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_qc.pdf")); plt.close(fig)

# ---------- example recording ----------
pid = "TD_1001"; d = A[A.pid == pid]; t = T[T.pid == pid]
fig, ax = plt.subplots(3, 1, figsize=(7.2, 4.0), sharex=True)
series = [("fy", "Eye-centre y (px)\n(axis inverted)"), ("head_yaw", "Head yaw (°)"), ("ear", "Mean EAR")]
for a, (col, lab) in zip(ax, series):
    for _, r in t.iterrows():
        if r.t0 > 60: break
        a.axvspan(r.t0, r.t1, color="#f1f0ec", lw=0, zorder=0)
    a.plot(d.timestamp, d[col], color=TD_C, lw=0.9)
    a.set_ylabel(lab); a.yaxis.grid(True, color=GRID, lw=0.5)
    if col == "fy": a.invert_yaxis()
abbr = {"MIDDLE": "M", "LEFT": "L", "RIGHT": "R", "UP": "U", "DOWN": "D", "BLINK": "B"}
for _, r in t.iterrows():
    if r.t0 > 60: break
    ax[0].text((r.t0 + r.t1) / 2, 1.04, abbr[r.cmd], transform=ax[0].get_xaxis_transform(), ha="center",
               va="bottom", fontsize=7, color="#52514e")
ax[-1].set_xlim(0, 60); ax[-1].set_xlabel("Time from start of task (s)")
fig.tight_layout(h_pad=0.6); fig.savefig(os.path.join(out, "fig_example.pdf")); plt.close(fig)

# ---------- command response ----------
Op = A[A.blink_state == "OPEN"]
M = Op.groupby(["pid", "command"])[["head_yaw", "head_pitch", "fx", "fy"]].median().unstack()
iod = A.groupby("pid").iod.median()
def rel(v, c, norm=False):
    x = M[(v, c)] - M[(v, "MIDDLE")]
    return x / iod if norm else x
R = {}
tests = [("yaw_R_L", rel("head_yaw", "RIGHT") - rel("head_yaw", "LEFT")),
         ("pitch_D_U", rel("head_pitch", "DOWN") - rel("head_pitch", "UP")),
         ("fy_D_U", (rel("fy", "DOWN") - rel("fy", "UP")) / iod),
         ("fx_R_L", (rel("fx", "RIGHT") - rel("fx", "LEFT")) / iod)]
for k, x in tests:
    x = x.dropna(); w = stats.wilcoxon(x)
    R[k] = dict(median=float(x.median()), frac_pos=float((x > 0).mean()), p=float(w.pvalue), n=int(len(x)))
R["fy_D_U_px"] = float((rel("fy", "DOWN") - rel("fy", "UP")).median())
B = A.assign(b=A.blink_state == "BOTH_BLINK").groupby(["pid", "command"]).b.mean().unstack()
x = B["BLINK"] - B[["MIDDLE", "LEFT", "RIGHT", "UP"]].mean(axis=1)
R["bothblink_BLINK_vs_dir"] = dict(median=float(x.median()), frac_pos=float((x > 0).mean()), p=float(stats.wilcoxon(x).pvalue))
E = A.groupby(["pid", "command"]).ear.mean().unstack()
x = E["BLINK"] - E[["MIDDLE", "LEFT", "RIGHT", "UP"]].mean(axis=1)
R["ear_BLINK_vs_dir"] = dict(median=float(x.median()), frac_neg=float((x < 0).mean()), p=float(stats.wilcoxon(x).pvalue))
x = B["DOWN"] - B[["MIDDLE", "LEFT", "RIGHT", "UP"]].mean(axis=1)
R["bothblink_DOWN_vs_dir"] = dict(median=float(x.median()), frac_pos=float((x > 0).mean()), p=float(stats.wilcoxon(x).pvalue))
R["bothblink_rowpct_by_cmd"] = (pd.crosstab(A.blink_state, A.command, normalize="columns").loc["BOTH_BLINK"] * 100).round(1).to_dict()
S["response"] = R

fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.55]))
panels = [("(a) Head yaw", rel("head_yaw", "LEFT"), rel("head_yaw", "RIGHT"), ["LEFT", "RIGHT"], "Change from MIDDLE (°)"),
          ("(b) Head pitch", rel("head_pitch", "UP"), rel("head_pitch", "DOWN"), ["UP", "DOWN"], "Change from MIDDLE (°)"),
          ("(c) Eye-centre y", rel("fy", "UP", True), rel("fy", "DOWN", True), ["UP", "DOWN"], "Change from MIDDLE (IOD)")]
for a, (title, v1, v2, labs, yl) in zip(ax[:3], panels):
    v1, v2 = v1.dropna(), v2.dropna()
    for i, v in enumerate([v1, v2]):
        a.boxplot(v, positions=[i], widths=0.5, showfliers=False, medianprops=dict(color="#0b0b0b", lw=1.2),
                  boxprops=dict(color="#52514e", lw=0.8), whiskerprops=dict(color="#52514e", lw=0.8),
                  capprops=dict(color="#52514e", lw=0.8))
    common = v1.index.intersection(v2.index)
    for p in common:
        c = ASD_C if p.startswith("ASD") else TD_C
        a.plot([0, 1], [v1[p], v2[p]], color=c, lw=0.35, alpha=0.45, zorder=1)
    a.axhline(0, color="#8a94a6", lw=0.6, ls="--", zorder=0)
    lo, hi = np.percentile(np.r_[v1, v2], [2, 98]); pad = (hi - lo) * 0.15
    a.set_ylim(lo - pad, hi + pad)
    a.set_xticks([0, 1]); a.set_xticklabels(labs); a.set_title(title, loc="left"); a.set_ylabel(yl)
    a.yaxis.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True)
ax[2].invert_yaxis()
a = ax[3]
order = ["MIDDLE", "LEFT", "RIGHT", "UP", "DOWN", "BLINK"]
for g, c, off in [("TD", TD_C, -0.19), ("ASD", ASD_C, 0.19)]:
    Bg = B[B.index.str.startswith(g)][order] * 100
    m = Bg.mean(); se = Bg.std() / np.sqrt(len(Bg))
    a.bar(np.arange(6) + off, m, width=0.36, color=c, label=g, edgecolor="white", linewidth=0.6)
    a.errorbar(np.arange(6) + off, m, yerr=1.96 * se, fmt="none", ecolor="#52514e", elinewidth=0.7, capsize=1.5)
a.set_xticks(range(6)); a.set_xticklabels(["M", "L", "R", "U", "D", "B"])
a.set_xlabel("Command"); a.set_ylabel("BOTH_BLINK rows (%)"); a.set_title("(d) BOTH_BLINK flag", loc="left")
a.yaxis.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True); a.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(w_pad=0.8); fig.savefig(os.path.join(out, "fig_response.pdf")); plt.close(fig)


# ---------- class balance and cohort composition ----------
# Group-level cohort composition from the study records (Table 4 of the data article).
COHORT = {"ASD": {"sex": [("Boys", 29), ("Girls", 7)],
                  "setting": [("Autism school", 24), ("Autism\ncentre", 12)]},
          "TD": {"sex": [("Boys", 23), ("Girls", 13)],
                 "setting": [("General school", 32), ("Home", 4)]}}
GCOL = {"TD": TD_C, "ASD": ASD_C}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
for k, (key, title) in enumerate([("sex", "(a) Children by sex"), ("setting", "(b) Children by recruitment setting")]):
    a = ax[k]
    for i, g in enumerate(["TD", "ASD"]):
        left = 0
        for j, (lab, n) in enumerate(COHORT[g][key]):
            a.barh(i, n, left=left, height=0.55, color=GCOL[g], alpha=1.0 if j == 0 else 0.45,
                   edgecolor="white", linewidth=1.5)
            if n >= 6:
                a.text(left + n / 2, i, f"{lab}\n{n}" if "\n" not in lab else f"{lab} {n}", ha="center", va="center", fontsize=6.6,
                       color="white" if j == 0 else "#0b0b0b")
            else:
                a.text(left + n + 0.6, i, f"{lab} {n}", ha="left", va="center", fontsize=6.6, color="#0b0b0b")
            left += n
    a.set_yticks([0, 1]); a.set_yticklabels(["TD", "ASD"]); a.set_xlim(0, 41)
    a.set_xlabel("Children (n)"); a.set_title(title, loc="left"); a.xaxis.grid(True, color=GRID, lw=0.5)
    a.set_axisbelow(True)
a = ax[2]
x = np.arange(6)
for g, off in [("TD", -0.19), ("ASD", 0.19)]:
    v = A[A.grp == g].command.value_counts().reindex(CMDS) / 1000
    a.bar(x + off, v.values, width=0.36, color=GCOL[g], label=f"{g} ({int(v.sum()*1000):,} rows)",
          edgecolor="white", linewidth=0.6)
a.set_xticks(x); a.set_xticklabels(["M", "L", "R", "U", "D", "B"]); a.set_xlabel("Command")
a.set_ylabel("Rows (thousands)"); a.set_title("(c) Rows by command and group", loc="left")
a.yaxis.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=6.6, loc="upper left", bbox_to_anchor=(0, 1.02))
a.set_ylim(0, 8.2)
fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(out, "fig_balance.pdf")); plt.close(fig)
S["rows_by_group_cmd"] = pd.crosstab(A.grp, A.command).to_dict()

# ---------- signal distributions (each child weighted equally) ----------
Op = A[A.blink_state == "OPEN"].copy()
Op["w"] = 1.0 / Op.groupby("pid").pid.transform("size")
panels = [("fx", "Eye-centre x (px)"), ("fy", "Eye-centre y (px)"), ("ear", "Mean eye aspect ratio"),
          ("head_yaw", "Head yaw (°)"), ("head_pitch", "Head pitch (°)"), ("head_roll", "Head roll (°)")]
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.0))
D = {}
for a, (col, lab) in zip(ax.ravel(), panels):
    v = Op[col].dropna(); lo, hi = np.percentile(v, [0.5, 99.5])
    bins = np.linspace(lo, hi, 45)
    for g in ["TD", "ASD"]:
        s = Op[(Op.grp == g) & Op[col].notna()]
        m = s[col].between(lo, hi)
        h, e = np.histogram(s[col][m], bins=bins, weights=s.w[m], density=True)
        a.step(e[:-1], h, where="post", color=GCOL[g], lw=1.2, label=g)
        a.fill_between(e[:-1], h, step="post", color=GCOL[g], alpha=0.12, lw=0)
    a.set_xlabel(lab); a.set_yticks([]); a.spines["left"].set_visible(False)
    a.xaxis.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True)
    med = Op.groupby(["grp", "pid"])[col].median().groupby("grp").median()
    D[col] = med.round(3).to_dict()
ax[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
fig.text(0.004, 0.5, "Density", rotation=90, va="center", fontsize=8, color="#0b0b0b")
fig.tight_layout(rect=(0.015, 0, 1, 1), h_pad=1.0); fig.savefig(os.path.join(out, "fig_distributions.pdf")); plt.close(fig)
S["median_of_participant_medians"] = D


# ---------- summary statistics of every variable (Tables 5 and 6 of the article) ----------
NUM = ["timestamp", "left_eye_x", "left_eye_y", "right_eye_x", "right_eye_y", "left_pupil_x", "left_pupil_y",
       "right_pupil_x", "right_pupil_y", "ear_left", "ear_right", "head_yaw", "head_pitch", "head_roll"]
rows = []
for c in NUM:
    v = A[c]
    rows.append(dict(variable=c, n=int(v.notna().sum()), missing=int(v.isna().sum()), mean=v.mean(), sd=v.std(),
                     min=v.min(), p25=v.quantile(.25), median=v.median(), p75=v.quantile(.75), max=v.max()))
pd.DataFrame(rows).round(3).to_csv(os.path.join(out, "summary_statistics.csv"), index=False)
cat = []
for c in ["command", "blink_state"]:
    ct = pd.crosstab(A[c], A.grp)
    for lev, r in ct.iterrows():
        cat.append(dict(variable=c, level=lev, ASD=int(r.get("ASD", 0)), TD=int(r.get("TD", 0)),
                        total=int(r.sum()), percent=round(100 * r.sum() / len(A), 1)))
pd.DataFrame(cat).to_csv(os.path.join(out, "categorical_counts.csv"), index=False)

json.dump(S, open(os.path.join(out, "stats.json"), "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float))
