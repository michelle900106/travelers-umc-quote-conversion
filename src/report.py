"""Presentation numbers and charts for the v3 model.

Evaluation uses the v3 blend's out-of-fold predictions on train + validate (outputs/24_oof_v3.npz),
so every scored row was unseen by the model that scored it.
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score
import cvlab as L
import features as F
import members as M

OUT = "outputs/deck"
import os
os.makedirs(OUT, exist_ok=True)

BG, INK, INK2, GRID = "#F6F5F1", "#13233A", "#52514E", "#DEDCD5"
BLUE, ORANGE, AQUA, VIOLET, GRAY = "#2A78D6", "#EB6834", "#1BAF7A", "#6250D6", "#B9B7AF"
plt.rcParams.update({"font.family": "Arial", "font.size": 15, "axes.facecolor": BG, "figure.facecolor": BG, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 17, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left"})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


pool, y, levels = L.load_pool()
d = np.load("outputs/24_oof_v3.npz")
assert (d["y"] == y).all()
p = np.mean([d[k] for k in ("lgb", "xgb", "cat", "glm")], axis=0)
base_rate = y.mean()
nums = {}


def p_at_top(yy, pp, q=0.1):
    k = int(np.ceil(len(yy) * q))
    return float(yy[np.argsort(-pp, kind="stable")[:k]].mean())


nums["oof_auc"] = roc_auc_score(y, p)
nums["oof_p_at_10"] = p_at_top(y, p)
nums["base_rate"] = float(base_rate)
rng = np.random.default_rng(0)
boots = [(roc_auc_score(y[i], p[i]), p_at_top(y[i], p[i])) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
nums["auc_ci"], nums["p10_ci"] = np.percentile(np.array(boots), [2.5, 97.5], axis=0).T.round(4).tolist()
nums["members_auc"] = {k: roc_auc_score(y, d[k]) for k in ("lgb", "xgb", "cat", "glm", "logit")}

# Decile lift and calibration
dec = 10 - pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).to_numpy()
t = pd.DataFrame({"y": y, "p": p, "dec": dec}).groupby("dec").agg(n=("y", "size"), conv=("y", "sum"), obs=("y", "mean"), pred=("p", "mean"))
t["lift"] = t.obs / base_rate
t["cum_capture"] = t.conv.cumsum() / t.conv.sum()
t.round(4).to_csv(f"{OUT}/decile_table.csv")
nums["deciles"] = t.round(4).reset_index().to_dict("records")
nums["top30_capture"] = float(t.cum_capture.loc[3])
nums["top10_lift"] = float(t.lift.loc[1])
nums["bottom30_rate"] = float(t.loc[[8, 9, 10], "conv"].sum() / t.loc[[8, 9, 10], "n"].sum())

fig, ax = plt.subplots(figsize=(8.6, 6.4))
ax.bar(t.index, t.obs, color=[BLUE] * 3 + [GRAY] * 7, width=0.72)
ax.axhline(base_rate, color=INK, lw=1.6, ls=(0, (4, 3)))
ax.text(10.45, base_rate + 0.006, f"Average {base_rate:.1%}", ha="right", color=INK, fontsize=14)
for i, v in t.obs.items():
    ax.text(i, v + 0.005, f"{v:.0%}", ha="center", color=INK, fontsize=13)
ax.set_xticks(range(1, 11))
ax.set_xlabel("Score decile (1 = highest predicted conversion)")
ax.set_ylabel("Observed conversion rate")
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_title("Observed conversion by score decile")
save(fig, "lift")

fig, ax = plt.subplots(figsize=(7.4, 6.4))
lim = max(t.pred.max(), t.obs.max()) * 1.1
ax.plot([0, lim], [0, lim], color=GRAY, lw=1.6, ls=(0, (4, 3)))
ax.plot(t.pred, t.obs, color=BLUE, lw=2, marker="o", ms=10, markeredgecolor=BG, markeredgewidth=2)
ax.text(lim * 0.97, lim * 0.9, "Perfect calibration", color=INK2, ha="right", fontsize=13, rotation=40)
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_xlabel("Mean predicted conversion (by decile)")
ax.set_ylabel("Observed conversion")
ax.set_title("Predicted vs observed, by score decile")
save(fig, "calibration")
nums["calib_max_abs_gap_pp"] = float((t.pred - t.obs).abs().max() * 100)

# Segment checks; gender is never a model input, used here only to check fairness.
seg = pool[["QUOTE_YEAR", "STATE_CD", "QUOTE_CHANNEL"]].copy()
seg["GENDER_MIX"] = np.concatenate([F.load_gender("train", pool.iloc[:22122]), F.load_gender("validate", pool.iloc[22122:])])
seg["AGE_BAND"] = pd.cut(pool.DRV_AGE_MEAN, [0, 35, 50.5, 200], labels=["under 35", "35-50", "over 50"]).astype(str)
rows = []
for c in seg.columns:
    for k, idx in seg.groupby(c).groups.items():
        i = np.asarray(idx)
        rows.append(dict(segment=c, level=str(k), n=len(i), observed=y[i].mean(), predicted=p[i].mean(), auc=roc_auc_score(y[i], p[i]), share_in_top_decile=(dec[i] == 1).mean()))
s = pd.DataFrame(rows).round(4)
s.to_csv(f"{OUT}/segments.csv", index=False)
nums["segments"] = s.to_dict("records")

# SHAP on a LightGBM fit to the full pool, grouped into business families.
Xf = F.to_model_frame(pool, M.FEATS, levels)
for c in M.TE:
    Xf[f"TE_{c}"], _ = F.target_encode(pool, y, [pool.iloc[:1]], c)
m = lgb.LGBMClassifier(**M.LGB_P, random_state=1).fit(Xf, y)
sv = pd.DataFrame(m.booster_.predict(Xf, pred_contrib=True)[:, :-1], columns=Xf.columns)
fam = {
    "Household age 35-50": ["AGE_WINDOW", "AGE_PEAK_35_50", "ADULT_AGE_DIST42"],
    "Vehicles vs drivers": ["VEH_MINUS_DRV", "VEH_LT_DRV", "VEH_DRV_CLOSE", "VEHDIFF_X_ERA", "VEH_ROWS"],
    "Drivers & dependents": ["NUM_DRIVERS", "DRV_DEPENDENT_CNT", "DRV_YOUNG_CNT", "DRV_X_ERA", "DRV3_OK_X_ERA"],
    "Education (from 2017)": ["DRV_EDU_SHARE", "EDU_X_ERA", "EDU_MAJORITY_X_ERA", "EDU_23_X_ERA", "EDUN_X_ERA"],
    "Prior carrier": ["PRIOR_CARRIER_GRP", "TE_CARRIER_YEAR"],
    "Location (ZIP area)": ["TE_ZIP3", "ZIP_QUOTES", "NY_X_ERA"],
    "Price level": ["PREM_X_EARLY", "PREMIUM_PER_DRIVER", "EXPECTED_LOG_PREMIUM"],
    "Catastrophe zone": ["CAT_ZONE", "CAT_X_2016"],
    "Credit score": ["CREDIT_X_EARLY"],
    "Coverage package": ["COV_PKG_TYPE", "COV_X_2016"],
    "Discount & home bundle": ["DISCOUNT_IND", "DISC_X_2016", "HOME_X_2016"],
    "Vehicle make & profile": ["VEH1_MAKE", "TE_VEH1_MAKE", "VEH1_AGE", "VEH_SAFETY_MIN", "VEH_MAKE_NUNIQUE"],
    "Quote year": ["QUOTE_YEAR", "ERA_2017P", "IS_2016"],
    "Driver safety & parking": ["DRV_SAFETY_MEAN", "PRIMARY_PARKING"],
}
mapped = sum(fam.values(), [])
missing = [c for c in sv.columns if c not in mapped]
assert not missing, missing
g = pd.Series({k: sv[v].sum(axis=1).abs().mean() for k, v in fam.items()}).sort_values()
g = g / g.sum()
nums["shap_families"] = g.sort_values(ascending=False).round(4).to_dict()
fig, ax = plt.subplots(figsize=(9.2, 7.2))
ax.barh(g.index, g.values, color=BLUE, height=0.66)
for i, v in enumerate(g.values):
    ax.text(v + 0.003, i, f"{v:.0%}", va="center", color=INK, fontsize=13)
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_xlabel("Share of mean |SHAP| (LightGBM member, grouped)")
ax.grid(axis="y", visible=False)
ax.set_title("What drives the predicted conversion")
save(fig, "shap")

# Finding charts from raw conversion rates
r = pool.assign(y=y)
age = r[r.DRV_AGE_MEAN.between(25, 65)].groupby(r.DRV_AGE_MEAN.round().clip(25, 65)).y.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(8.6, 6.0))
ax.bar(age.index, age["mean"], color=[BLUE if 35 <= a <= 50 else GRAY for a in age.index], width=0.8)
ax.axhline(base_rate, color=INK, lw=1.6, ls=(0, (4, 3)))
ax.text(65.4, base_rate + 0.006, f"Average {base_rate:.1%}", ha="right", color=INK, fontsize=14)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_xlabel("Average age of drivers on the quote")
ax.set_ylabel("Conversion rate")
ax.set_title("Conversion by average driver age")
save(fig, "age")
nums["age_in_window"] = float(r.loc[r.DRV_AGE_MEAN.between(34.5, 50.5), "y"].mean())
nums["age_out_window"] = float(r.loc[~r.DRV_AGE_MEAN.between(34.5, 50.5), "y"].mean())

vd = r.groupby(r.VEH_MINUS_DRV.clip(-3, 4)).y.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(8.6, 6.0))
ax.bar(vd.index, vd["mean"], color=[ORANGE if i < 0 else BLUE for i in vd.index], width=0.72)
for i, v in vd["mean"].items():
    ax.text(i, v + 0.004, f"{v:.0%}", ha="center", color=INK, fontsize=13)
ax.set_xticks(vd.index)
ax.set_xticklabels(["≤ -3", "-2", "-1", "0", "+1", "+2", "+3", "≥ +4"])
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_xlabel("Vehicles minus drivers on the quote")
ax.set_ylabel("Conversion rate")
ax.set_title("Conversion by vehicles minus drivers")
save(fig, "vehicles_drivers")
nums["veh_lt_drv_rate"] = float(r.loc[r.VEH_MINUS_DRV < 0, "y"].mean())
nums["veh_close_rate"] = float(r.loc[r.VEH_MINUS_DRV.between(0, 1), "y"].mean())
nums["veh_lt_drv_share"] = float((r.VEH_MINUS_DRV < 0).mean())

dt = pd.to_datetime(r.QUOTE_DT)
r["H"] = dt.dt.year.astype(str) + (np.where(dt.dt.month > 6, " H2", " H1"))
flags = {"Discount applied": r.DISCOUNT_IND == "Yes", "Has home policy": r.HOME_POLICY_IND == "Y", "Two-thirds+ drivers higher-ed": r.DRV_EDU_SHARE >= 0.66,
         "Premium in lowest 40%": r.QUOTED_AMT < r.QUOTED_AMT.quantile(0.4)}
eff = pd.DataFrame({k: r[v].groupby(r.H).y.mean() - r[~v].groupby(r.H).y.mean() for k, v in flags.items()}) * 100
eff.round(2).to_csv(f"{OUT}/regime_effects.csv")
nums["regime_effects_pp"] = eff.round(1).to_dict()
fig, ax = plt.subplots(figsize=(11.5, 6.0))
cols = [BLUE, ORANGE, AQUA, VIOLET]
x = np.arange(len(eff))
for (k, v), c in zip(eff.items(), cols):
    ax.plot(x, v.values, color=c, lw=2.4, marker="o", ms=8, markeredgecolor=BG, markeredgewidth=2, label=k)
ax.axhline(0, color=INK2, lw=1)
ax.axvspan(3.5, 7.5, color="#E9E7E0", zorder=0)
ax.text(7.4, eff.values.min() - 0.2, "2017 onward", color=INK2, fontsize=13, ha="right", va="top")
ax.set_ylim(eff.values.min() - 1.4, eff.values.max() + 1.2)
ax.set_xticks(x)
ax.set_xticklabels(eff.index)
ax.set_ylabel("Conversion lift (percentage points)")
ax.legend(frameon=False, loc="upper left", fontsize=13, ncol=2, bbox_to_anchor=(0, -0.12))
ax.set_title("Lift in conversion vs quotes without the trait, by half-year")
save(fig, "regime")

pr = r.groupby(pd.qcut(r.QUOTED_AMT, 5, labels=["Lowest 20%", "2nd", "3rd", "4th", "Highest 20%"]), observed=True).y.mean()
cz = r.groupby("CAT_ZONE").y.mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
axes[0].bar(range(5), pr.values, color=BLUE, width=0.7)
axes[0].set_xticks(range(5))
axes[0].set_xticklabels(pr.index, fontsize=13)
axes[0].set_title("By quoted premium (quintile)")
axes[1].bar(range(5), cz.values, color=BLUE, width=0.7)
axes[1].set_xticks(range(5))
axes[1].set_xticklabels([f"Zone {int(z)}" for z in cz.index], fontsize=13)
axes[1].set_title("By catastrophe zone")
for a, vals in ((axes[0], pr.values), (axes[1], cz.values)):
    for i, v in enumerate(vals):
        a.text(i, v + 0.004, f"{v:.0%}", ha="center", color=INK, fontsize=13)
    a.axhline(base_rate, color=INK, lw=1.4, ls=(0, (4, 3)))
axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
axes[0].set_ylabel("Conversion rate")
save(fig, "price_risk")

ch = r.groupby("QUOTE_CHANNEL").y.mean()
mq = r.groupby("MULTI_QUOTE_IND").y.mean()
nums["channel_rates"] = ch.round(4).to_dict()
nums["multi_quote_rates"] = {str(k): v for k, v in mq.round(4).items()}
nums["premium_quintile_rates"] = pr.round(4).to_dict()
nums["cat_zone_rates"] = cz.round(4).to_dict()
nums["state_rates"] = r.groupby("STATE_CD").y.mean().round(4).to_dict()
nums["carrier_rates"] = r.groupby(r.PRIOR_CARRIER_GRP.fillna("Missing")).y.mean().round(4).to_dict()

abl = pd.Series({"Policy\nfields only": 0.63333, "+ Driver\ntable": 0.66767, "+ Vehicle\ntable": 0.67497, "+ Dates\n& ratios": 0.68337, "+ ZIP-area\nencoding": 0.69109,
                 "Variable\nselection": 0.69488, "+ Year\ninteractions": 0.70294})
fig, ax = plt.subplots(figsize=(11.5, 6.0))
ax.bar(range(len(abl)), abl.values, color=[GRAY] + [BLUE] * (len(abl) - 1), width=0.66)
for i, v in enumerate(abl.values):
    ax.text(i, v + 0.0015, f"{v:.3f}", ha="center", color=INK, fontsize=13)
ax.set_ylim(0.6, 0.715)
ax.set_xticks(range(len(abl)))
ax.set_xticklabels(abl.index, fontsize=13)
ax.set_ylabel("Cross-validated AUC (training split)")
ax.set_title("Each feature step, same 10 folds")
save(fig, "feature_journey")

json.dump(nums, open(f"{OUT}/numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in nums.items() if k not in ("deciles", "segments")}, indent=1, default=float))
print(t.round(4).to_string())
print(s.to_string(index=False))
