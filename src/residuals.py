"""Residual hunt on train + validate: where does the v1 recipe's out-of-fold prediction miss, by pair of binned variables?

Validate has now been scored once, so it joins the CV pool for extra power. Holdout stays unlabeled.
"""
import itertools
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
import config as C
import features as F

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200)
pool = pd.concat([F.load_split("train"), F.load_split("validate")], ignore_index=True)
pool, = F.add_price_gap(pool)
pool, = F.add_market_context(pool)
y = pool[F.TARGET].to_numpy().astype(int)
levels = F.category_levels(pool)
P = dict(objective="binary", verbose=-1, n_jobs=6, subsample_freq=1, max_cat_to_onehot=8, min_data_per_group=100, **json.load(open("outputs/params_v1.json"))["lgb"])

N_REP = 3
cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REP, random_state=99).split(pool, y))
oof = np.zeros(len(y))
aucs = []
for f, (tr, te) in enumerate(cv):
    a, b = pool.iloc[tr], pool.iloc[te]
    Xa, Xb = F.to_model_frame(a, C.FEATURES, levels), F.to_model_frame(b, C.FEATURES, levels)
    o, (pb,) = F.target_encode(a, y[tr], [b], "ZIP3")
    Xa["TE_ZIP3"], Xb["TE_ZIP3"] = o, pb
    p = lgb.LGBMClassifier(**P, random_state=f).fit(Xa, y[tr]).predict_proba(Xb)[:, 1]
    oof[te] += p / N_REP
    aucs.append(roc_auc_score(y[te], p))
print(f"pooled CV AUC {np.mean(aucs):.5f}  fold sd {np.std(aucs):.4f}", flush=True)
np.save("outputs/14_oof_pool.npy", oof)

bins = pd.DataFrame(index=pool.index)
num = ["CREDIT_SCORE", "CAT_ZONE", "QUOTED_AMT", "PRICE_GAP", "DRV_AGE_MEAN", "ADULT_AGE_MEAN", "DRV_EDU_SHARE", "DRV_SAFETY_MEAN", "DRV_COMMUTE_MEAN", "DRV_ACCFREE_MIN",
       "DRV_MALE_SHARE", "DRV_MARRIED_SHARE", "DRV_OWNER_SHARE", "VEH_AGE_MEAN", "VEH_MILES_MEAN", "VEH_SAFETY_MEAN", "VEH_ANTITHEFT_SHARE", "VEH_GARAGE_SHARE",
       "DAYS_TO_FOLLOWUP", "NUM_DRIVERS", "TOTAL_NUM_VEH", "VEH_ROWS", "PRIOR_CLAIMS_CNT", "NUM_LOANED_VEH", "NUM_LEASED_VEH", "QUOTE_MONTH", "QUOTE_DOW"]
for c in num:
    s = pool[c]
    bins[c] = s.astype(str) if s.nunique() <= 7 else pd.qcut(s, 5, duplicates="drop").astype(str)
for c in ["QUOTE_YEAR", "MULTI_QUOTE_IND", "STATE_CD", "COV_PKG_TYPE", "DISCOUNT_IND", "HOME_POLICY_IND", "PRIOR_CARRIER_GRP", "PRIMARY_PARKING", "QUOTE_CHANNEL",
          "VEH1_OWNERSHIP", "VEH1_COLOR", "DRV_TELEMATICS_ANY"]:
    bins[c] = pool[c].astype(str)

r = y - oof
v = oof * (1 - oof)
rows = []
for a in bins.columns:
    g = pd.DataFrame({"k": bins[a], "r": r, "v": v}).groupby("k").agg(n=("r", "size"), s=("r", "sum"), var=("v", "sum"))
    for k, x in g[g.n >= 150].iterrows():
        rows.append(dict(a=a, av=k, b="", bv="", n=int(x.n), obs_minus_pred=x.s / x.n, z=x.s / np.sqrt(x["var"])))
for a, b in itertools.combinations(bins.columns, 2):
    g = pd.DataFrame({"a": bins[a], "b": bins[b], "r": r, "v": v}).groupby(["a", "b"]).agg(n=("r", "size"), s=("r", "sum"), var=("v", "sum"))
    for (ka, kb), x in g[g.n >= 100].iterrows():
        rows.append(dict(a=a, av=ka, b=b, bv=kb, n=int(x.n), obs_minus_pred=x.s / x.n, z=x.s / np.sqrt(x["var"])))
t = pd.DataFrame(rows)
t["abs_z"] = t.z.abs()
t = t.sort_values("abs_z", ascending=False)
t.round(4).to_csv("outputs/14_residual_cells.csv", index=False)
print(len(t), "cells; expected max |z| under pure noise about", round(float(np.sqrt(2 * np.log(len(t)))), 2))
print(t.head(45).drop(columns="abs_z").round(3).to_string(index=False))
s = t.groupby(["a", "b"]).abs_z.agg(top="max", n="size", gt3=lambda x: (x > 3).sum()).sort_values("gt3", ascending=False)
print(s.head(25).round(2).to_string())
