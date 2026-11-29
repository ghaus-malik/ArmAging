"""Figures and summary tables from results/ (runs locally, no GPU needed).

Writes results/summary.json, results/summary.md and docs/fig_*.png."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "docs")
os.makedirs(FIG, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "axes.titlesize": 11, "axes.titlecolor": TXT, "legend.frameon": False})
FACTORS = ["weak", "friction", "offset", "lag", "camera"]
UNITS = {"weak": "servo weakening (fraction)", "friction": "extra joint friction (N m)",
         "offset": "calibration offset (deg, 3 joints)", "lag": "control lag (100 ms steps)",
         "camera": "wrist camera drift (mm and deg)"}
POLS = ["s1", "s2", "s3"]


def load(p):
    with open(p) as f:
        return json.load(f)


def auc(score, label):
    """Probability a failing week scores above a working week (ties count half)."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


summary, md = {}, []

# ------------------------------------------------------------------ 1. sensitivity
sens = load(os.path.join(RES, "sensitivity.json"))
mx = load(os.path.join(RES, "max_levels.json"))["max_levels"]
fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
summary["sensitivity"] = {}
md += ["## Sensitivity (one factor at a time, 512 episodes per policy)", "",
       "| factor | level | s1 | s2 | s3 | mean |", "|---|---|---|---|---|---|"]
for ax, f in zip(axes, FACTORS):
    lv = sorted({v["level"] for v in sens.values() if v["factor"] == f})
    S = np.array([[sens[f"{f}|{l}|{p}"]["success"] for p in POLS] for l in lv])
    ax.fill_between(lv, S.min(1), S.max(1), color=C[0], alpha=0.18, lw=0)
    ax.plot(lv, S.mean(1), color=C[0], marker="o", ms=4)
    ax.set_title(f)
    ax.set_xlabel(UNITS[f], fontsize=8.5)
    ax.set_ylim(-0.03, 1.05)
    summary["sensitivity"][f] = {str(l): S[i].tolist() for i, l in enumerate(lv)}
    for i, l in enumerate(lv):
        md.append(f"| {f} | {l} | " + " | ".join(f"{x:.3f}" for x in S[i]) + f" | {S[i].mean():.3f} |")
axes[0].set_ylabel("task success")
fig.suptitle("Each aging factor alone: mean success of 3 frozen policies (band = min to max)", color=TXT, x=0.01,
             ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_sensitivity.png"), dpi=150)
plt.close(fig)
md += ["", f"Maximum levels used for the timeline: {mx}", ""]

# ------------------------------------------------------------------ 2. timeline
arms = [load(p) for p in sorted(glob.glob(os.path.join(RES, "timeline", "arm*.json")))]
W = len(arms[0]["weeks"])
succ = np.array([[[wk["success"][p]["success"] for p in POLS] for wk in a["weeks"]] for a in arms])  # [A, W, 3]
fig, ax = plt.subplots(figsize=(7.5, 4))
for a in range(len(arms)):
    ax.plot(range(W), succ[a, :, 0], color="#bdbdbd", lw=0.8, alpha=0.7, zorder=1)
for i, p in enumerate(POLS):
    ax.plot(range(W), succ[:, :, i].mean(0), color=C[i], marker="o", ms=5, label=f"policy {p} (mean of {len(arms)} arms)",
            zorder=3)
ax.text(W - 1 + 0.1, succ[:, -1, :].mean(), f"{succ[:, -1, :].mean():.2f}", color=TXT, va="center", fontsize=9)
ax.set_xlabel("week")
ax.set_ylabel("task success")
ax.set_ylim(-0.03, 1.05)
ax.set_title(f"Frozen policies on {len(arms)} randomly aging arms (grey = each arm, policy s1)", loc="left")
ax.legend(loc="lower left", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_timeline.png"), dpi=150)
plt.close(fig)
lag_on = np.array([[wk["aging"]["lag"] > 0 for wk in a["weeks"]] for a in arms])
summary["timeline"] = dict(n_arms=len(arms), mean_by_week=succ.mean((0, 2)).tolist(),
                           mean_by_week_per_policy={p: succ[:, :, i].mean(0).tolist() for i, p in enumerate(POLS)},
                           arms_with_lag_by_week8=int(lag_on[:, -1].sum()),
                           week8_mean_lag=float(succ[lag_on[:, -1], -1].mean()) if lag_on[:, -1].any() else None,
                           week8_mean_nolag=float(succ[~lag_on[:, -1], -1].mean()) if (~lag_on[:, -1]).any() else None)
md += [f"## Timeline ({len(arms)} arms, 9 weeks, 256 episodes per policy per week)", "",
       "| week | " + " | ".join(POLS) + " | mean | arms with lag |", "|---|---|---|---|---|---|"]
for w in range(W):
    md.append(f"| {w} | " + " | ".join(f"{succ[:, w, i].mean():.3f}" for i in range(3))
              + f" | {succ[:, w].mean():.3f} | {int(lag_on[:, w].sum())} |")
t = summary["timeline"]
md += ["", f"Week 8: {t['arms_with_lag_by_week8']} arms have lag, mean success {t['week8_mean_lag']:.3f}; "
           f"the other {len(arms) - t['arms_with_lag_by_week8']} have mean success {t['week8_mean_nolag']:.3f}.", ""]

# ------------------------------------------------------------------ 3. attribution
base8 = succ[:, -1, :]                                                     # [A, 3]
att = np.array([[[a["attribution"][f][p] for p in POLS] for f in FACTORS] for a in arms])  # [A, F, 3]
gain = (att - base8[:, None, :]).mean((0, 2))
fig, ax = plt.subplots(figsize=(7, 3.2))
order = np.argsort(gain)
ax.barh([FACTORS[i] for i in order], gain[order], color=C[0], height=0.55)
for y, i in enumerate(order):
    ax.text(max(gain[i], 0) + 0.005, y, f"{gain[i]:+.3f}", va="center", fontsize=9, color=TXT)
ax.set_xlabel("success gained at week 8 by restoring this factor alone")
ax.set_title(f"What broke the policies? Week-8 repair of one factor (mean of {len(arms)} arms x 3 policies)", loc="left",
             fontsize=10)
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_attribution.png"), dpi=150)
plt.close(fig)
summary["attribution"] = dict(week8_success=float(base8.mean()), gain={f: float(g) for f, g in zip(FACTORS, gain)})
md += ["## Week-8 attribution (restore one factor, keep the rest aged)", "",
       f"Week-8 success with everything aged: {base8.mean():.3f}", "", "| factor restored | success | gain |", "|---|---|---|"]
for i, f in enumerate(FACTORS):
    md.append(f"| {f} | {att[:, i].mean():.3f} | {gain[i]:+.3f} |")
md.append("")

# ------------------------------------------------------------------ 4. probe as an early warning
noise = None
npz = os.path.join(RES, "probe_week0.npz")
if os.path.exists(npz):
    noise = float(np.load(npz)["noise"])
rows = []   # (arm, week, track ratio, lag, image change, s1 success, week-0 s1 success)
for a in arms:
    p0 = a["weeks"][0]["probe"]
    for wk in a["weeks"][1:]:
        pr = wk["probe"]
        rows.append((a["arm"], wk["week"], pr["tracking_error"] / p0["tracking_error"], pr["lag_steps"],
                     pr["image_change"], np.mean([wk["success"][p]["success"] for p in POLS])))
rows = np.array(rows)
fail = rows[:, 5] < 0.5
summary["probe"] = dict(n_weeks=len(rows), n_fail=int(fail.sum()), image_noise_floor=noise,
                        auc={"tracking_ratio": auc(rows[:, 2], fail), "lag_steps": auc(rows[:, 3], fail),
                             "image_change": auc(rows[:, 4], fail)})
# lead time: weeks from first probe alarm (vs week 0) to first failing week, per arm
thr_path = os.path.join(RES, "probe_threshold.json")
thr_img = load(thr_path)["image_threshold"] if os.path.exists(thr_path) else np.inf
leads = []
for a in arms:
    p0 = a["weeks"][0]["probe"]
    al = [w["week"] for w in a["weeks"][1:] if w["probe"]["tracking_error"] > 1.5 * p0["tracking_error"]
          or w["probe"]["lag_steps"] > 0 or w["probe"]["image_change"] > thr_img]
    fl = [w["week"] for w in a["weeks"][1:] if np.mean([w["success"][p]["success"] for p in POLS]) < 0.5]
    if fl:
        leads.append((fl[0] - al[0]) if al else None)
alarm = (rows[:, 2] > 1.5) | (rows[:, 3] > 0) | (rows[:, 4] > thr_img)
tp, fp, fn = int((alarm & fail).sum()), int((alarm & ~fail).sum()), int((~alarm & fail).sum())
summary["probe"].update(alarm_rule=dict(tp=tp, fp=fp, fn=fn, tn=int((~alarm & ~fail).sum()),
                                        precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1)),
                        lead_weeks=leads)
lag_only = rows[:, 3] > 0
summary["probe"]["lag_only_rule"] = dict(precision=float((lag_only & fail).sum() / max(lag_only.sum(), 1)),
                                         recall=float((lag_only & fail).sum() / max(fail.sum(), 1)))
pr = summary["probe"]
md += ["## Daily probe as a failure warning", "",
       f"Unit: one arm-week (weeks 1 to 8, {pr['n_weeks']} total). Failure = mean success of the 3 policies below 0.5 "
       f"({pr['n_fail']} arm-weeks).", "",
       "| probe signal | AUC for failure |", "|---|---|"]
md += [f"| {k} | {v:.3f} |" for k, v in pr["auc"].items()]
ar = pr["alarm_rule"]
md += ["", f"Alarm rule (tracking error > 1.5x week 0, or any lag, or image change > {thr_img:.2f}, the change from a 2 mm / 2 deg camera drift): "
           f"precision {ar['precision']:.2f}, recall {ar['recall']:.2f} (TP {ar['tp']}, FP {ar['fp']}, FN {ar['fn']}, TN {ar['tn']}).",
       f"Lag alone: precision {pr['lag_only_rule']['precision']:.2f}, recall {pr['lag_only_rule']['recall']:.2f}.",
       f"Lead time (first failing week minus first alarm week, arms that fail): {leads}", ""]

# ------------------------------------------------------------------ 5. responses
resp = [load(p) for p in sorted(glob.glob(os.path.join(RES, "responses", "arm*.json")))]
STRAT = ["none", "recalibrate", "refresh_2w", "refresh_alarm", "robust"]
LABEL = {"none": "do nothing", "recalibrate": "weekly recalibration", "refresh_2w": "fine-tune every 2 weeks",
         "refresh_alarm": "fine-tune when probe alarms", "robust": "one aging-robust policy"}
done = [r for r in resp if all(s in r for s in STRAT)]
if done:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    summary["responses"] = dict(n_arms=len(done))
    md += [f"## Responses (policy s1, {len(done)} arms)", "",
           "| response | mean success weeks 0-8 | week-8 success | refreshes per arm | GPU minutes per arm |",
           "|---|---|---|---|---|"]
    for i, s in enumerate(STRAT):
        S = np.array([r[s]["success"] for r in done])
        ref = np.mean([r[s]["refreshes"] for r in done])
        mins = np.mean([r[s]["minutes"] for r in done])
        if s == "robust":
            mins = done[0][s]["minutes"]   # trained once for all arms
        ax.plot(range(S.shape[1]), S.mean(0), color=C[i], marker="o", ms=4, label=LABEL[s])
        summary["responses"][s] = dict(mean=float(S.mean()), week8=float(S[:, -1].mean()), refreshes=float(ref),
                                       minutes=float(mins), by_week=S.mean(0).tolist())
        md.append(f"| {LABEL[s]} | {S.mean():.3f} | {S[:, -1].mean():.3f} | {ref:.1f} | "
                  f"{mins:.1f}{' (once, shared)' if s == 'robust' else ''} |")
    ax.set_xlabel("week")
    ax.set_ylabel("task success (policy s1)")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(f"What to do about aging ({len(done)} arms)", loc="left")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_responses.png"), dpi=150)
    plt.close(fig)
    md.append("")

with open(os.path.join(RES, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
with open(os.path.join(RES, "summary.md"), "w") as f:
    f.write("# ArmAging results (generated by scripts/05_analyze.py)\n\n" + "\n".join(md))
print("\n".join(md))
