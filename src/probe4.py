"""Round 2 hunt on train + validate: driver/vehicle pairing, regime timing, exact thresholds, vehicle-level signal, ordering artifacts."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import features as F

pd.set_option("display.width", 220, "display.max_columns", 60, "display.max_rows", 200)
Y = F.TARGET
t = pd.concat([F.load_split("train"), F.load_split("validate")], ignore_index=True)
oof = np.load("outputs/14_oof_pool.npy")
t["oof"], t["res"] = oof, t[Y] - oof
dt = pd.to_datetime(t.QUOTE_DT)

print("### Drivers x vehicle rows: rate")
print(t.pivot_table(index="NUM_DRIVERS", columns="VEH_ROWS", values=Y, aggfunc="mean").round(3).to_string())
print(t.pivot_table(index="NUM_DRIVERS", columns="VEH_ROWS", values=Y, aggfunc="size").to_string())
print("### same, residual")
print(t.pivot_table(index="NUM_DRIVERS", columns="VEH_ROWS", values="res", aggfunc="mean").round(3).to_string())
print("### Adults x vehicle rows: rate")
print(t.pivot_table(index=t.ADULT_CNT.fillna(0), columns="VEH_ROWS", values=Y, aggfunc="mean").round(3).to_string())
print("### Rows minus drivers")
print(t.groupby(t.VEH_ROWS - t.NUM_DRIVERS)[Y].agg(["size", "mean"]).round(3).T.to_string())
print("### TOTAL_NUM_VEH minus drivers")
print(t.groupby(t.TOTAL_NUM_VEH - t.NUM_DRIVERS)[Y].agg(["size", "mean"]).round(3).T.to_string())

print("\n### Regime timing: half-year effect sizes (rate with minus rate without)")
t["H"] = dt.dt.year.astype(str) + "H" + ((dt.dt.month > 6) + 1).astype(str)
flags = {"edu_major": t.DRV_EDU_SHARE > .5, "discount": t.DISCOUNT_IND == "Yes", "home": t.HOME_POLICY_IND == "Y", "cheap": t.QUOTED_AMT < t.QUOTED_AMT.quantile(.4),
         "credit_hi": t.CREDIT_SCORE > 680, "age_peak": t.DRV_AGE_MEAN.between(35, 50), "cov_low": t.COV_PKG_TYPE == "Low", "cov_high": t.COV_PKG_TYPE == "High",
         "cat45": t.CAT_ZONE >= 4, "multi": t.MULTI_QUOTE_IND == 1, "online": t.QUOTE_CHANNEL == "online", "agent": t.QUOTE_CHANNEL == "agent", "aggreg": t.QUOTE_CHANNEL == "aggregator",
         "drv4p": t.NUM_DRIVERS >= 4, "ny": t.STATE_CD == "NY", "fl": t.STATE_CD == "FL", "fast_fu": t.DAYS_TO_FOLLOWUP <= 7}
print(pd.DataFrame({k: t[v].groupby(t.H)[Y].mean() - t[~v].groupby(t.H)[Y].mean() for k, v in flags.items()}).round(3).T.to_string())

print("\n### Exact thresholds")
print("mean age, single years:", t.groupby(t.DRV_AGE_MEAN.round().clip(26, 62))[Y].mean().round(3).to_dict())
print("adult age, single-driver only:", t[t.NUM_DRIVERS == 1].groupby(t.DRV_AGE_MEAN.round().clip(26, 62))[Y].mean().round(3).to_dict())
print("edu share by era:"); print(t.pivot_table(index=t.DRV_EDU_SHARE.round(2), columns=t.QUOTE_YEAR >= 2017, values=Y, aggfunc=["mean", "size"]).round(3).to_string())
print("credit deciles", t.groupby(pd.qcut(t.CREDIT_SCORE, 10), observed=True)[Y].mean().round(3).to_dict())

print("\n### Ordering artifacts (understanding only, never model inputs)")
idn = t.POLICY_ID.str.extract(r"(\d+)")[0].astype(int)
print("file row vs target AUC (train part):", round(roc_auc_score(t[Y][:22122], np.arange(22122)), 4))
print("ID within-state AUC:", {s: round(roc_auc_score(g[Y], idn[g.index]), 3) for s, g in t.groupby("STATE_CD")})
print("ID residual corr:", round(np.corrcoef(idn.rank(), t.res)[0, 1], 4))
print("ID vs date corr within NY:", round(np.corrcoef(idn[t.STATE_CD == "NY"].rank(), dt[t.STATE_CD == "NY"].rank())[0, 1], 4))

print("\n### Vehicle table: per-vehicle signal")
vs = []
for n in ("train", "validate"):
    v = pd.read_csv(F.SPLITS[n][0] / F.SPLITS[n][3], low_memory=False)
    vs.append(v)
v = pd.concat(vs).merge(t[["POLICY_ID", Y, "res"]], on="POLICY_ID")
v["MAKE"] = v.MAKE_MODEL.str.split(" : ").str[0].str.strip()
v["MODEL"] = v.MAKE_MODEL.str.split(" : ").str[1].str.strip()
print(v.groupby("MAKE").agg(n=("res", "size"), rate=(Y, "mean"), res=("res", "mean")).round(3).sort_values("res").T.to_string())
m = v.groupby("MAKE_MODEL").agg(n=("res", "size"), pol=("POLICY_ID", "nunique"), rate=(Y, "mean"), res=("res", "mean")).query("n>=150")
m["z"] = m.res / (0.31 / np.sqrt(m.pol))
print(m.sort_values("z").round(3).head(10).to_string()); print(m.sort_values("z").round(3).tail(10).to_string())
print(len(m), "models with n>=150; sd of z", round(m.z.std(), 2))
print(v.groupby("COLOR", dropna=False).agg(n=("res", "size"), rate=(Y, "mean"), res=("res", "mean")).round(3).T.to_string())
