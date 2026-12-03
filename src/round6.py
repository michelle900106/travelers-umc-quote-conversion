"""Round 6: row-level (multi-instance) scores, era-weighted training, ZIP smoothing, and a by-era residual scan."""
import itertools
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import config as C
import cvlab as L
import features as F

pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200)
P = dict(objective="binary", verbose=-1, n_jobs=14, subsample_freq=1, max_cat_to_onehot=8, min_data_per_group=100, **json.load(open("outputs/params_v2.json"))["lgb"])
pool, y, levels = L.load_pool()
folds = L.make_folds(y, repeats=2, seed=2027)
NREP = 2


def frames(tr, te, smooth=50):
    a, b = pool.iloc[tr], pool.iloc[te]
    Xa, Xb = F.to_model_frame(a, C.FEATURES_V2, levels), F.to_model_frame(b, C.FEATURES_V2, levels)
    for c in C.TE_COLS_V2:
        o, (pb,) = F.target_encode(a, y[tr], [b], c, smooth=smooth if c == "ZIP3" else 50)
        Xa[f"TE_{c}"], Xb[f"TE_{c}"] = o, pb
    return Xa, Xb


def scored(fit_fn):
    s, oof = [], np.zeros(len(y))
    for f, (tr, te) in enumerate(folds):
        p = fit_fn(f, tr, te)
        s.append(roc_auc_score(y[te], p))
        oof[te] += p / NREP
    return np.array(s), oof


base, oof = scored(lambda f, tr, te: (lambda Xa, Xb: lgb.LGBMClassifier(**P, random_state=f).fit(Xa, y[tr]).predict_proba(Xb)[:, 1])(*frames(tr, te)))
L.report("v2 LightGBM", base)
np.save("outputs/21_oof_pool.npy", oof)

for sm in (10, 25, 100, 200):
    a, _ = scored(lambda f, tr, te: (lambda Xa, Xb: lgb.LGBMClassifier(**P, random_state=f).fit(Xa, y[tr]).predict_proba(Xb)[:, 1])(*frames(tr, te, sm)))
    L.report(f"ZIP3 TE smooth={sm}", a, base)


def era_fit(w):
    def run(f, tr, te):
        Xa, Xb = frames(tr, te)
        yr_a, yr_b = pool.QUOTE_YEAR.to_numpy()[tr], pool.QUOTE_YEAR.to_numpy()[te]
        ea, eb = np.clip(yr_a, 2015, 2017), np.clip(yr_b, 2015, 2017)
        p = np.zeros(len(te))
        for e in (2015, 2016, 2017):
            m = lgb.LGBMClassifier(**P, random_state=f).fit(Xa, y[tr], sample_weight=np.where(ea == e, 1.0, w))
            p[eb == e] = m.predict_proba(Xb[eb == e])[:, 1]
        return p
    return run


for w in (0.2, 0.5):
    a, o = scored(era_fit(w))
    L.report(f"era-weighted w={w}", a, base)
    L.report(f"  blended with v2 w={w}", np.array([roc_auc_score(y[te], (oof + o)[te]) for _, te in folds]), np.array([roc_auc_score(y[te], oof[te]) for _, te in folds]))

# Multi-instance: score each driver and vehicle with the policy label, nested by policy so no row sees its own policy's label.
idx = pd.Series(np.arange(len(pool)), index=pool.POLICY_ID)
ctx = pool.set_index("POLICY_ID")[["QUOTE_YEAR", "NUM_DRIVERS", "VEH_ROWS"]]


def table(i):
    t = pd.concat([pd.read_csv(F.SPLITS[n][0] / F.SPLITS[n][i], low_memory=False) for n in ("train", "validate")], ignore_index=True)
    t["PIDX"] = t.POLICY_ID.map(idx).to_numpy()
    return t.join(ctx, on="POLICY_ID")


drv, veh = table(2), table(3)
drv["ROW"] = drv.groupby("POLICY_ID").cumcount()
drv.loc[drv.DRIVER_AGE > 100, "DRIVER_AGE"] = np.nan
veh["MAKE"] = veh.MAKE_MODEL.str.split(" : ").str[0].str.strip()
for t, cs in ((drv, ["GENDER", "LIVING_STATUS", "MARITAL_STATUS"]), (veh, ["OWNERSHIP_TYPE", "COLOR", "MAKE", "MAKE_MODEL"])):
    for c in cs:
        t[c] = t[c].astype("category")
DRV_X = ["GENDER", "LIVING_STATUS", "DRIVER_AGE", "SAFETY_RATING", "HIGH_EDU_IND", "MARITAL_STATUS", "COMMUTE_MILES_DAILY", "TELEMATICS_OPT_IN", "ACCIDENT_FREE_YRS", "ROW", "QUOTE_YEAR", "NUM_DRIVERS", "VEH_ROWS"]
VEH_X = ["CAR_NO", "OWNERSHIP_TYPE", "COLOR", "VEHICLE_AGE", "MAKE", "MAKE_MODEL", "ANNUAL_MILEAGE", "ANTI_THEFT_IND", "SAFETY_FEATURE_SCORE", "GARAGE_IND", "QUOTE_YEAR", "NUM_DRIVERS", "VEH_ROWS"]
ROWP = dict(objective="binary", learning_rate=0.05, n_estimators=150, num_leaves=15, min_child_samples=200, colsample_bytree=0.6, subsample=0.8, subsample_freq=1,
            reg_lambda=10, cat_smooth=50, min_data_per_group=200, cat_l2=20, verbose=-1, n_jobs=14)


def row_scores(t, xs, tr, te):
    """Returns per-row score: nested out-of-fold for training policies, full-fit for test policies."""
    label = y[t.PIDX.to_numpy()]
    in_tr = np.isin(t.PIDX.to_numpy(), tr)
    in_te = np.isin(t.PIDX.to_numpy(), te)
    out = np.full(len(t), np.nan)
    rows = np.where(in_tr)[0]
    for a, b in GroupKFold(3).split(rows, groups=t.PIDX.to_numpy()[rows]):
        m = lgb.LGBMClassifier(**ROWP).fit(t.iloc[rows[a]][xs], label[rows[a]])
        out[rows[b]] = m.predict_proba(t.iloc[rows[b]][xs])[:, 1]
    m = lgb.LGBMClassifier(**ROWP).fit(t.iloc[rows][xs], label[rows])
    out[in_te] = m.predict_proba(t[in_te][xs])[:, 1]
    return pd.Series(out).groupby(t.PIDX.to_numpy()).agg(["mean", "max", "min"])


def mil_fit(use_d, use_v):
    def run(f, tr, te):
        Xa, Xb = frames(tr, te)
        for flag, t, xs, nm in ((use_d, drv, DRV_X, "DMIL"), (use_v, veh, VEH_X, "VMIL")):
            if flag:
                g = row_scores(t, xs, tr, te)
                for c in g.columns:
                    Xa[f"{nm}_{c}"] = g[c].reindex(tr).to_numpy()
                    Xb[f"{nm}_{c}"] = g[c].reindex(te).to_numpy()
        return lgb.LGBMClassifier(**P, random_state=f).fit(Xa, y[tr]).predict_proba(Xb)[:, 1]
    return run


for nm, d, v in (("+driver MIL", True, False), ("+vehicle MIL", False, True), ("+both MIL", True, True)):
    a, _ = scored(mil_fit(d, v))
    L.report(nm, a, base)

r, var = y - oof, oof * (1 - oof)
cols = {"AGEW": pool.AGE_WINDOW, "EDU": (pool.DRV_EDU_SHARE > .5).astype(int), "CAT": pool.CAT_ZONE, "COV": pool.COV_PKG_TYPE, "DISC": pool.DISCOUNT_IND, "HOME": pool.HOME_POLICY_IND,
        "CHAN": pool.QUOTE_CHANNEL, "MULTI": pool.MULTI_QUOTE_IND, "STATE": pool.STATE_CD, "CARR": pool.PRIOR_CARRIER_GRP, "PARK": pool.PRIMARY_PARKING, "CLOSE": pool.VEH_DRV_CLOSE, "LT": pool.VEH_LT_DRV,
        "CRED": pd.qcut(pool.CREDIT_SCORE, 4), "PREM": pd.qcut(pool.QUOTED_AMT, 4), "GAP": pd.qcut(pool.PRICE_GAP, 4), "DRV": pool.NUM_DRIVERS.clip(upper=4), "CLAIM": pool.PRIOR_CLAIMS_CNT.clip(upper=2),
        "FU": pd.cut(pool.DAYS_TO_FOLLOWUP, [0, 7, 21, 60]), "TELE": pool.DRV_TELEMATICS_ANY, "SAFE": pd.qcut(pool.DRV_SAFETY_MEAN, 3), "ACC": pd.qcut(pool.DRV_ACCFREE_MIN, 3, duplicates="drop")}
b = pd.DataFrame({k: v.astype(str) for k, v in cols.items()})
era = np.clip(pool.QUOTE_YEAR.to_numpy(), 2015, 2017)
rows = []
for e, (p1, p2) in itertools.product((2015, 2016, 2017), itertools.combinations(b.columns, 2)):
    m = era == e
    g = pd.DataFrame({"a": b.loc[m, p1], "b": b.loc[m, p2], "r": r[m], "v": var[m]}).groupby(["a", "b"]).agg(n=("r", "size"), s=("r", "sum"), var=("v", "sum"))
    for (ka, kb), x in g[g.n >= 80].iterrows():
        rows.append(dict(era=e, a=p1, av=ka, b=p2, bv=kb, n=int(x.n), gap=x.s / x.n, z=x.s / np.sqrt(x["var"])))
t = pd.DataFrame(rows)
t["az"] = t.z.abs()
t = t.sort_values("az", ascending=False)
t.round(4).to_csv("outputs/21_triple_cells.csv", index=False)
print(len(t), "cells; noise max |z| about", round(float(np.sqrt(2 * np.log(len(t)))), 2))
print(t.head(20).drop(columns="az").round(3).to_string(index=False))
