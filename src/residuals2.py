"""Second residual scan using the round-2 features, adding cross-table relations and raw ownership detail."""
import itertools
import numpy as np
import pandas as pd
import config as C
import cvlab as L
import features as F

pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200)
pool, y, levels = L.load_pool()
folds = L.make_folds(y, seed=31)
s, oof = L.lgb_scores(pool, y, levels, folds, C.FEATURES, return_oof=True)
L.report("round2 baseline", s)
np.save("outputs/17_oof_pool.npy", oof)

rows_by_own = {}
for n in ("train", "validate"):
    v = pd.read_csv(F.SPLITS[n][0] / F.SPLITS[n][3], usecols=["POLICY_ID", "OWNERSHIP_TYPE", "CAR_NO"])
    rows_by_own[n] = v
v = pd.concat(rows_by_own.values())
own = v.pivot_table(index="POLICY_ID", columns="OWNERSHIP_TYPE", values="CAR_NO", aggfunc="size", fill_value=0)
for k, nm in [("owned", "NUM_OWNED_VEH"), ("loaned", "NUM_LOANED_VEH"), ("leased", "NUM_LEASED_VEH")]:
    pool[f"ROWS_{k}"] = pool.POLICY_ID.map(own[k]).fillna(0)
    pool[f"DIFF_{k}"] = pool[f"ROWS_{k}"] - pool[nm]
pool["TOTAL_MINUS_DRV"] = pool.TOTAL_NUM_VEH - pool.NUM_DRIVERS
pool["ADULT_N"] = pool.ADULT_CNT.fillna(0)
pool["VEH_MINUS_ADULT"] = pool.VEH_ROWS - pool.ADULT_N
pool["MILES_PER_DRV"] = pool.VEH_MILES_SUM / pool.NUM_DRIVERS
pool["COMMUTE_VS_MILES"] = pool.DRV_COMMUTE_MEAN * 250 / pool.VEH_MILES_MEAN
pool["PREM_PER_MILE"] = pool.QUOTED_AMT / pool.VEH_MILES_SUM
pool["AGE_MINUS_VEHAGE"] = pool.DRV_AGE_MEAN - pool.VEH_AGE_MEAN
pool["SAFETY_GAP"] = pool.DRV_SAFETY_MAX - pool.DRV_SAFETY_MIN
pool["ACCFREE_VS_AGE"] = pool.DRV_ACCFREE_MEAN / pool.DRV_AGE_MEAN

bins = pd.DataFrame(index=pool.index)
num = ["CREDIT_SCORE", "CAT_ZONE", "QUOTED_AMT", "PRICE_GAP", "DRV_AGE_MEAN", "ADULT_AGE_MEAN", "ADULT_AGE_SPREAD", "DRV_EDU_SHARE", "DRV_SAFETY_MEAN", "DRV_COMMUTE_MEAN", "DRV_ACCFREE_MIN", "DRV_ACCFREE_MEAN",
       "DRV_MALE_SHARE", "DRV_MARRIED_SHARE", "DRV_OWNER_SHARE", "VEH_AGE_MEAN", "VEH_MILES_MEAN", "VEH_SAFETY_MEAN", "VEH_ANTITHEFT_SHARE", "VEH_GARAGE_SHARE", "DAYS_TO_FOLLOWUP",
       "NUM_DRIVERS", "TOTAL_NUM_VEH", "VEH_ROWS", "VEH_MINUS_DRV", "TOTAL_MINUS_DRV", "VEH_MINUS_ADULT", "ADULT_N", "DRV_DEPENDENT_CNT", "PRIOR_CLAIMS_CNT",
       "NUM_LOANED_VEH", "NUM_LEASED_VEH", "NUM_OWNED_VEH", "DIFF_owned", "DIFF_loaned", "DIFF_leased", "ROWS_owned", "ROWS_loaned", "ROWS_leased", "QUOTE_MONTH", "QUOTE_DOW",
       "MILES_PER_DRV", "COMMUTE_VS_MILES", "PREM_PER_MILE", "AGE_MINUS_VEHAGE", "SAFETY_GAP", "ACCFREE_VS_AGE", "ZIP3_QUOTES"]
for c in num:
    s_ = pool[c]
    bins[c] = s_.astype(str) if s_.nunique() <= 7 else pd.qcut(s_, 5, duplicates="drop").astype(str)
for c in ["QUOTE_YEAR", "MULTI_QUOTE_IND", "STATE_CD", "COV_PKG_TYPE", "DISCOUNT_IND", "HOME_POLICY_IND", "PRIOR_CARRIER_GRP", "PRIMARY_PARKING", "QUOTE_CHANNEL", "VEH1_OWNERSHIP", "DRV_TELEMATICS_ANY"]:
    bins[c] = pool[c].astype(str)

r, v_ = y - oof, oof * (1 - oof)
rows = []
for a in bins.columns:
    g = pd.DataFrame({"k": bins[a], "r": r, "v": v_}).groupby("k").agg(n=("r", "size"), s=("r", "sum"), var=("v", "sum"))
    for k, x in g[g.n >= 150].iterrows():
        rows.append(dict(a=a, av=k, b="", bv="", n=int(x.n), gap=x.s / x.n, z=x.s / np.sqrt(x["var"])))
for a, b in itertools.combinations(bins.columns, 2):
    g = pd.DataFrame({"a": bins[a], "b": bins[b], "r": r, "v": v_}).groupby(["a", "b"]).agg(n=("r", "size"), s=("r", "sum"), var=("v", "sum"))
    for (ka, kb), x in g[g.n >= 100].iterrows():
        rows.append(dict(a=a, av=ka, b=b, bv=kb, n=int(x.n), gap=x.s / x.n, z=x.s / np.sqrt(x["var"])))
t = pd.DataFrame(rows)
t["abs_z"] = t.z.abs()
t = t.sort_values("abs_z", ascending=False)
t.round(4).to_csv("outputs/17_residual_cells.csv", index=False)
print(len(t), "cells; noise max |z| about", round(float(np.sqrt(2 * np.log(len(t)))), 2))
print(t.head(35).drop(columns="abs_z").round(3).to_string(index=False))
print(t.groupby(["a", "b"]).abs_z.agg(top="max", n="size", gt3=lambda x: (x > 3).sum()).sort_values(["gt3", "top"], ascending=False).head(20).round(2).to_string())
print(t[t.b == ""].head(15).drop(columns=["b", "bv", "abs_z"]).round(3).to_string(index=False))
