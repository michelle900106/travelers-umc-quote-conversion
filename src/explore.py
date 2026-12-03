"""SEMMA Sample + Explore: split integrity, data quality, target signal, leakage checks."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

pd.set_option("display.width", 200, "display.max_columns", 100, "display.max_rows", 200, "display.max_colwidth", 90)
ROOT = Path(__file__).resolve().parents[1] / "2026-travelers-umc"
TR, VA, HO = (ROOT / f"2026-travelers-umc-{s}" / s for s in ("training", "validation", "holdout"))


def rd(p):
    return pd.read_csv(p, low_memory=False)


pol = {"tr": rd(TR / "policies_train.csv"),
       "va": rd(VA / "policies_validate_features.csv").merge(rd(VA / "policies_validate_target.csv"), on="POLICY_ID"),
       "ho": rd(HO / "policies_holdout_features.csv")}
drv = {"tr": rd(TR / "drivers_train.csv"), "va": rd(VA / "drivers_validate.csv"), "ho": rd(HO / "drivers_holdout.csv")}
veh = {"tr": rd(TR / "vehicles_train.csv"), "va": rd(VA / "vehicles_validate.csv"), "ho": rd(HO / "vehicles_holdout.csv")}

print("### 1. SAMPLE: split integrity")
ids = {k: set(v.POLICY_ID) for k, v in pol.items()}
print("id overlap tr&va, tr&ho, va&ho:", len(ids["tr"] & ids["va"]), len(ids["tr"] & ids["ho"]), len(ids["va"] & ids["ho"]))
for k, v in pol.items():
    d = pd.to_datetime(v.QUOTE_DT)
    print(k, v.shape, "rate", round(v.CONVERT_IND.mean(), 4) if "CONVERT_IND" in v else None,
          d.min().date(), d.max().date(), "dup ids", v.POLICY_ID.duplicated().sum(), "year", d.dt.year.value_counts().sort_index().to_dict())
    print("   dup rows ignoring id:", v.drop(columns=["POLICY_ID"]).duplicated().sum(),
          "| drv/veh ids missing:", len(set(v.POLICY_ID) - set(drv[k].POLICY_ID)), len(set(v.POLICY_ID) - set(veh[k].POLICY_ID)))

print("\n### 2. Train vs holdout drift (numeric KS, top)")
num = pol["tr"].select_dtypes("number").columns.drop("CONVERT_IND")
print(pd.Series({c: ks_2samp(pol["tr"][c].dropna(), pol["ho"][c].dropna()).statistic for c in num}).sort_values(ascending=False).head(6).round(4).to_dict())

t = pd.concat([pol["tr"], pol["va"]], ignore_index=True)
y = t.CONVERT_IND
print("\n### 3. Redundancy checks")
print("MONTHLY*12/QUOTED:", (t.MONTHLY_PREMIUM * 12 / t.QUOTED_AMT).describe()[["min", "max"]].round(4).to_dict())
print("CREDIT_SCALED/CREDIT:", (t.CREDIT_SCORE_SCALED / t.CREDIT_SCORE).describe()[["min", "max"]].round(5).to_dict())
d0, v0 = drv["tr"], veh["tr"]
print("AGE_MONTHS/AGE:", (d0.DRIVER_AGE_MONTHS / d0.DRIVER_AGE).describe()[["min", "max"]].round(3).to_dict())
print("SAFETY_ADJ-RATING:", (d0.SAFETY_SCORE_ADJ - d0.SAFETY_RATING).describe()[["min", "max"]].round(3).to_dict(), "ratio", (d0.SAFETY_SCORE_ADJ / d0.SAFETY_RATING.replace(0, np.nan)).describe()[["min", "max"]].round(3).to_dict())
print("VEH_MONTHS/AGE:", (v0.VEHICLE_AGE_MONTHS / v0.VEHICLE_AGE.replace(0, np.nan)).describe()[["min", "max"]].round(3).to_dict())
print(v0.groupby("VEHICLE_AGE").DEPRECIATION_FACTOR.agg(["mean", "nunique"]).round(3).T.to_string())
print("veh sum matches:", ((t.NUM_LOANED_VEH + t.NUM_OWNED_VEH + t.NUM_LEASED_VEH) == t.TOTAL_NUM_VEH).mean().round(4))
dc = pd.concat(drv.values()).groupby("POLICY_ID").size(); vc = pd.concat(veh.values()).groupby("POLICY_ID").size()
print("NUM_DRIVERS==rows:", (t.NUM_DRIVERS == t.POLICY_ID.map(dc)).mean().round(4), "TOTAL_NUM_VEH==rows:", (t.TOTAL_NUM_VEH == t.POLICY_ID.map(vc)).mean().round(4))

print("\n### 4. Numeric ranges / anomalies")
print(t.select_dtypes("number").describe().T[["min", "1%" if False else "25%", "50%", "75%", "max"]].round(2))
print(d0.select_dtypes("number").describe().T[["min", "25%", "50%", "75%", "max"]].round(2))
print(v0.select_dtypes("number").describe().T[["min", "25%", "50%", "75%", "max"]].round(2))

print("\n### 5. Univariate AUC, policy numeric (train+validate)")
res = {}
for c in num:
    m = t[c].notna()
    res[c] = roc_auc_score(y[m], t.loc[m, c])
print(pd.Series(res).sort_values(key=lambda s: (s - .5).abs(), ascending=False).round(4).to_string())

print("\n### 6. Conversion by category")
for c in ["QUOTE_CHANNEL", "MULTI_QUOTE_IND", "STATE_CD", "COV_PKG_TYPE", "DISCOUNT_IND", "HOME_POLICY_IND", "PRIMARY_PARKING",
          "PRIOR_CARRIER_GRP", "CAT_ZONE", "PRIOR_CLAIMS_CNT", "NUM_DRIVERS", "TOTAL_NUM_VEH"]:
    print(t.groupby(c, dropna=False).CONVERT_IND.agg(n="size", rate="mean").round(4).T.to_string())

print("\n### 7. Leakage suspects")
print("DAYS_TO_FOLLOWUP bins:")
print(t.groupby(pd.cut(t.DAYS_TO_FOLLOWUP, [0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60])).CONVERT_IND.agg(n="size", rate="mean").round(4).T.to_string())
idn = t.POLICY_ID.str.extract(r"(\d+)")[0].astype(int)
print("POLICY_ID numeric AUC:", round(roc_auc_score(y, idn), 4), "| range", idn.min(), idn.max())
tt = pol["tr"]
print("CALL_NOTE missing vs conversion:", tt.groupby(tt.CALL_NOTE.isna()).CONVERT_IND.agg(["size", "mean"]).round(4).to_dict())
print(tt.CALL_NOTE.value_counts().head(12).to_string())
print(tt.groupby("CONVERT_IND").CALL_NOTE.apply(lambda s: s.dropna().sample(6, random_state=1).tolist()).to_dict())

print("\n### 8. Time pattern")
d = pd.to_datetime(t.QUOTE_DT)
print(t.groupby(d.dt.year).CONVERT_IND.agg(["size", "mean"]).round(4).T.to_string())
print(t.groupby(d.dt.month).CONVERT_IND.mean().round(3).to_dict())
print(t.groupby(d.dt.dayofweek).CONVERT_IND.mean().round(3).to_dict())
