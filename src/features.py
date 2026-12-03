"""SEMMA Modify: turn the three relational tables into one policy-level modeling table.

Everything here is computed without the target. Target encoding lives in `target_encode`
and must only ever be fit inside a training fold.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1] / "2026-travelers-umc"
SPLITS = {
    "train": (ROOT / "2026-travelers-umc-training/training", "policies_train.csv", "drivers_train.csv", "vehicles_train.csv"),
    "validate": (ROOT / "2026-travelers-umc-validation/validation", "policies_validate_features.csv", "drivers_validate.csv", "vehicles_validate.csv"),
    "holdout": (ROOT / "2026-travelers-umc-holdout/holdout", "policies_holdout_features.csv", "drivers_holdout.csv", "vehicles_holdout.csv"),
}
TARGET = "CONVERT_IND"
# POLICY_ID encodes state block, CALL_NOTE is train-only, the rest are constant or exact rescalings.
NEVER_FEATURES = ["POLICY_ID", "CALL_NOTE", "SPLIT_FLAG", TARGET, "QUOTE_DT", "MONTHLY_PREMIUM", "CREDIT_SCORE_SCALED"]
CATEGORICALS = ["STATE_CD", "COV_PKG_TYPE", "DISCOUNT_IND", "HOME_POLICY_IND", "PRIOR_CARRIER_GRP", "PRIMARY_PARKING", "QUOTE_CHANNEL",
                "VEH1_OWNERSHIP", "VEH1_COLOR", "VEH1_MAKE"]


def _agg_drivers(d):
    d = d.copy()
    d.loc[d.DRIVER_AGE > 100, "DRIVER_AGE"] = np.nan
    d["YOUNG"] = (d.DRIVER_AGE < 25).astype(float)
    d["SENIOR"] = (d.DRIVER_AGE >= 65).astype(float)
    d["MALE"] = (d.GENDER == "M").astype(float)
    d["MARRIED"] = (d.MARITAL_STATUS == "married").astype(float)
    d["OWNER"] = (d.LIVING_STATUS == "own").astype(float)
    d["RENTER"] = (d.LIVING_STATUS == "rent").astype(float)
    d["DEPENDENT"] = (d.LIVING_STATUS == "dependent").astype(float)
    g = d.groupby("POLICY_ID")
    out = g.agg(
        DRV_AGE_MEAN=("DRIVER_AGE", "mean"), DRV_AGE_MIN=("DRIVER_AGE", "min"), DRV_AGE_MAX=("DRIVER_AGE", "max"),
        DRV_YOUNG_CNT=("YOUNG", "sum"), DRV_SENIOR_CNT=("SENIOR", "sum"), DRV_DEPENDENT_CNT=("DEPENDENT", "sum"),
        DRV_MALE_SHARE=("MALE", "mean"), DRV_MARRIED_SHARE=("MARRIED", "mean"), DRV_OWNER_SHARE=("OWNER", "mean"),
        DRV_RENTER_SHARE=("RENTER", "mean"), DRV_EDU_SHARE=("HIGH_EDU_IND", "mean"),
        DRV_SAFETY_MEAN=("SAFETY_RATING", "mean"), DRV_SAFETY_MIN=("SAFETY_RATING", "min"), DRV_SAFETY_MAX=("SAFETY_RATING", "max"),
        DRV_COMMUTE_MEAN=("COMMUTE_MILES_DAILY", "mean"), DRV_COMMUTE_MAX=("COMMUTE_MILES_DAILY", "max"),
        DRV_TELEMATICS_ANY=("TELEMATICS_OPT_IN", "max"), DRV_ACCFREE_MIN=("ACCIDENT_FREE_YRS", "min"), DRV_ACCFREE_MEAN=("ACCIDENT_FREE_YRS", "mean"),
    )
    # A policy is 1-2 adults plus 18-25 year old dependents, so averaging over everyone blurs the policyholder signal.
    a = d[d.LIVING_STATUS != "dependent"].groupby("POLICY_ID")
    adults = a.agg(
        ADULT_CNT=("DRIVER_AGE", "size"), ADULT_AGE_MEAN=("DRIVER_AGE", "mean"), ADULT_AGE_MIN=("DRIVER_AGE", "min"), ADULT_AGE_MAX=("DRIVER_AGE", "max"),
        ADULT_EDU_SUM=("HIGH_EDU_IND", "sum"), ADULT_EDU_SHARE=("HIGH_EDU_IND", "mean"), ADULT_SAFETY_MEAN=("SAFETY_RATING", "mean"),
        ADULT_ACCFREE_MIN=("ACCIDENT_FREE_YRS", "min"), ADULT_COMMUTE_MEAN=("COMMUTE_MILES_DAILY", "mean"), ADULT_MARRIED_SHARE=("MARRIED", "mean"),
        ADULT_OWNER_SHARE=("OWNER", "mean"), ADULT_MALE_SHARE=("MALE", "mean"),
    )
    dep = d[d.LIVING_STATUS == "dependent"].groupby("POLICY_ID").agg(DEP_AGE_MEAN=("DRIVER_AGE", "mean"), DEP_EDU_SUM=("HIGH_EDU_IND", "sum"))
    d["ROW"] = d.groupby("POLICY_ID").cumcount()
    first = d[d.ROW == 0].set_index("POLICY_ID")
    out = out.join(adults).join(dep)
    out["DRV1_AGE"] = first.DRIVER_AGE
    out["DRV1_EDU"] = first.HIGH_EDU_IND
    out["DRV1_SAFETY"] = first.SAFETY_RATING
    out["ADULT_AGE_SPREAD"] = out.ADULT_AGE_MAX - out.ADULT_AGE_MIN
    out["ADULT_AGE_DIST42"] = (out.ADULT_AGE_MEAN - 42).abs()
    out["EDU_TOTAL"] = out.ADULT_EDU_SUM.fillna(0) + out.DEP_EDU_SUM.fillna(0)
    return out


def _agg_vehicles(v):
    v = v.copy()
    v["MAKE"] = v.MAKE_MODEL.str.split(" : ").str[0].str.strip()
    v["IS_LOANED"] = (v.OWNERSHIP_TYPE == "loaned").astype(float)
    v["IS_LEASED"] = (v.OWNERSHIP_TYPE == "leased").astype(float)
    g = v.groupby("POLICY_ID")
    out = g.agg(
        VEH_ROWS=("CAR_NO", "size"), VEH_AGE_MEAN=("VEHICLE_AGE", "mean"), VEH_AGE_MIN=("VEHICLE_AGE", "min"), VEH_AGE_MAX=("VEHICLE_AGE", "max"),
        VEH_MILES_MEAN=("ANNUAL_MILEAGE", "mean"), VEH_MILES_SUM=("ANNUAL_MILEAGE", "sum"), VEH_SAFETY_MEAN=("SAFETY_FEATURE_SCORE", "mean"),
        VEH_SAFETY_MIN=("SAFETY_FEATURE_SCORE", "min"), VEH_ANTITHEFT_SHARE=("ANTI_THEFT_IND", "mean"), VEH_GARAGE_SHARE=("GARAGE_IND", "mean"),
        VEH_LOANED_SHARE=("IS_LOANED", "mean"), VEH_LEASED_SHARE=("IS_LEASED", "mean"), VEH_MAKE_NUNIQUE=("MAKE", "nunique"),
    )
    p = v.sort_values("CAR_NO").drop_duplicates("POLICY_ID").set_index("POLICY_ID")
    out["VEH1_AGE"] = p.VEHICLE_AGE
    out["VEH1_MILES"] = p.ANNUAL_MILEAGE
    out["VEH1_SAFETY"] = p.SAFETY_FEATURE_SCORE
    out["VEH1_OWNERSHIP"] = p.OWNERSHIP_TYPE
    out["VEH1_COLOR"] = p.COLOR
    out["VEH1_MAKE"] = p.MAKE
    out["VEH1_MAKE_MODEL"] = p.MAKE_MODEL
    return out


def load_split(name):
    folder, pf, df, vf = SPLITS[name]
    p = pd.read_csv(folder / pf, low_memory=False)
    if name == "validate":
        p = p.merge(pd.read_csv(folder / "policies_validate_target.csv"), on="POLICY_ID", validate="1:1")
    d = pd.read_csv(folder / df, low_memory=False)
    v = pd.read_csv(folder / vf, low_memory=False)
    out = p.merge(_agg_drivers(d), left_on="POLICY_ID", right_index=True, how="left", validate="1:1")
    out = out.merge(_agg_vehicles(v), left_on="POLICY_ID", right_index=True, how="left", validate="1:1")
    assert len(out) == len(p)
    return _add_policy_features(out)


def load_gender(name, policies):
    """Policy-level gender mix. Reporting only: used for the fairness check, never as a model input."""
    d = pd.read_csv(SPLITS[name][0] / SPLITS[name][2], usecols=["POLICY_ID", "GENDER"])
    share = (d.GENDER == "M").groupby(d.POLICY_ID).mean()
    return policies.POLICY_ID.map(share).map(lambda s: "all_male" if s == 1 else ("all_female" if s == 0 else "mixed")).to_numpy()


def _add_policy_features(t):
    t = t.copy()
    dt = pd.to_datetime(t.QUOTE_DT)
    t["QUOTE_YEAR"] = dt.dt.year
    t["QUOTE_MONTH"] = dt.dt.month
    t["QUOTE_DOW"] = dt.dt.dayofweek
    t["LOG_PREMIUM"] = np.log(t.QUOTED_AMT)
    t["ZIP3"] = (t.ZIP_CD // 100).astype("Int64").astype("string")
    t["ZIP_CD"] = t.ZIP_CD.astype("Int64").astype("string")
    t["PREMIUM_PER_DRIVER"] = t.QUOTED_AMT / t.NUM_DRIVERS
    t["PREMIUM_PER_VEH"] = t.QUOTED_AMT / t.TOTAL_NUM_VEH
    t["VEH_PER_DRIVER"] = t.TOTAL_NUM_VEH / t.NUM_DRIVERS
    t["VEH_ROWS_MINUS_TOTAL"] = t.VEH_ROWS - t.TOTAL_NUM_VEH
    # Drivers of conversion shift by quote year (see outputs/08_probe_year_log.txt), so spell the crosses out for the trees.
    era = (t.QUOTE_YEAR >= 2017).astype(float)
    t["ERA_2017P"] = era
    t["EDU_X_ERA"] = t.DRV_EDU_SHARE * era
    t["EDU_MAJORITY_X_ERA"] = (t.DRV_EDU_SHARE > 0.5).astype(float) * era
    t["DISC_X_2016"] = ((t.DISCOUNT_IND == "Yes") & (t.QUOTE_YEAR == 2016)).astype(float)
    t["HOME_X_2016"] = ((t.HOME_POLICY_IND == "Y") & (t.QUOTE_YEAR == 2016)).astype(float)
    t["PREM_X_EARLY"] = t.LOG_PREMIUM * (1 - era)
    t["AGE_PEAK_35_50"] = t.DRV_AGE_MEAN.between(35, 50).astype(float)
    # Round 2, from outputs/15_probe_log.txt: conversion steps down when drivers outnumber vehicles, and 2016 amplifies several effects.
    t["VEH_MINUS_DRV"] = t.VEH_ROWS - t.NUM_DRIVERS
    t["VEH_LT_DRV"] = (t.VEH_MINUS_DRV < 0).astype(float)
    t["VEH_DRV_CLOSE"] = t.VEH_MINUS_DRV.between(0, 1).astype(float)
    t["AGE_WINDOW"] = t.DRV_AGE_MEAN.between(34.5, 50.5).astype(float)
    is16 = (t.QUOTE_YEAR == 2016).astype(float)
    early = (t.QUOTE_YEAR <= 2016).astype(float)
    t["IS_2016"] = is16
    t["COV_ORD"] = t.COV_PKG_TYPE.map({"Low": 0.0, "Medium": 1.0, "High": 2.0})
    t["COV_X_2016"] = t.COV_ORD * is16
    t["CAT_X_2016"] = t.CAT_ZONE * is16
    t["CREDIT_X_EARLY"] = t.CREDIT_SCORE * early
    t["NY_X_ERA"] = (t.STATE_CD == "NY").astype(float) * era
    t["FL_X_ERA"] = (t.STATE_CD == "FL").astype(float) * era
    # Round 3, from outputs/22_probe_edu_log.txt: the 2017+ education step sits at two thirds, and 3-driver policies with enough vehicles rise after 2017.
    t["EDU_23_X_ERA"] = (t.DRV_EDU_SHARE >= 0.66).astype(float) * era
    t["DRV_X_ERA"] = t.NUM_DRIVERS * era
    t["DRV3_OK_X_ERA"] = ((t.NUM_DRIVERS == 3) & (t.VEH_MINUS_DRV >= 0)).astype(float) * era
    t["VEHDIFF_X_ERA"] = t.VEH_MINUS_DRV * era
    t["EDUN_X_ERA"] = t.EDU_TOTAL * era
    # High-cardinality crosses, for target encoding only.
    era3 = np.select([t.QUOTE_YEAR <= 2015, t.QUOTE_YEAR == 2016], ["15", "16"], "17")
    t["ZIP3_ERA3"] = t.ZIP3.astype(object).astype(str) + "_" + era3
    t["CARRIER_ERA3"] = t.PRIOR_CARRIER_GRP.astype(object).astype(str) + "_" + era3
    t["CARRIER_YEAR"] = t.PRIOR_CARRIER_GRP.astype(object).astype(str) + "_" + t.QUOTE_YEAR.astype(str)
    t["STATE_YEAR"] = t.STATE_CD.astype(object).astype(str) + "_" + t.QUOTE_YEAR.astype(str)
    t["CAT_STATE"] = t.STATE_CD.astype(object).astype(str) + "_" + t.CAT_ZONE.astype(str)
    return t


# Rating inputs only: the "expected premium" a carrier would charge this risk.
_PRICE_INPUTS = ["STATE_CD", "COV_PKG_TYPE", "CREDIT_SCORE", "CAT_ZONE", "PRIOR_CLAIMS_CNT", "NUM_DRIVERS", "TOTAL_NUM_VEH", "QUOTE_YEAR",
                 "DRV_AGE_MEAN", "DRV_AGE_MIN", "DRV_SAFETY_MEAN", "DRV_ACCFREE_MIN", "VEH_AGE_MEAN", "VEH_MILES_MEAN", "HOME_POLICY_IND", "DISCOUNT_IND"]


def _price_matrix(df):
    x = df[_PRICE_INPUTS].copy()
    for c in x.select_dtypes(exclude="number").columns:
        x[c] = x[c].astype("category")
    return x


def add_price_gap(fit_df, *other_dfs, n_splits=5, seed=7):
    """PRICE_GAP = actual log premium minus the expected log premium for similar risks.

    Cross-fitted on fit_df so a row's own premium never shapes its expected premium.
    Uses no target, so it is safe to compute outside the CV loop.
    """
    params = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, n_estimators=300, verbose=-1, random_state=seed, n_jobs=8)
    fit_df = fit_df.copy()
    others = [o.copy() for o in other_dfs]
    cats = {c: fit_df[c].astype("category").cat.categories for c in ["STATE_CD", "COV_PKG_TYPE", "HOME_POLICY_IND", "DISCOUNT_IND"]}

    def mat(df):
        x = _price_matrix(df)
        for c, k in cats.items():
            x[c] = pd.Categorical(df[c], categories=k)
        return x

    X, known = mat(fit_df), fit_df.LOG_PREMIUM.notna().to_numpy()
    oof = np.full(len(fit_df), np.nan)
    other_preds = [np.zeros(len(o)) for o in others]
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(X):
        tr = tr[known[tr]]
        m = lgb.LGBMRegressor(**params).fit(X.iloc[tr], fit_df.LOG_PREMIUM.iloc[tr])
        oof[te] = m.predict(X.iloc[te])
        for i, o in enumerate(others):
            other_preds[i] += m.predict(mat(o)) / n_splits
    fit_df["EXPECTED_LOG_PREMIUM"] = oof
    fit_df["PRICE_GAP"] = fit_df.LOG_PREMIUM - oof
    for o, pr in zip(others, other_preds):
        o["EXPECTED_LOG_PREMIUM"] = pr
        o["PRICE_GAP"] = o.LOG_PREMIUM - pr
    return (fit_df, *others)


def add_market_context(fit_df, *other_dfs):
    """Unlabeled market statistics learned from fit_df: how this quote sits within its ZIP and rating cell."""
    dfs = [d.copy() for d in (fit_df, *other_dfs)]
    src = dfs[0]
    cell = src.groupby(["STATE_CD", "COV_PKG_TYPE"]).LOG_PREMIUM.median().rename("CELL_LOG_PREM")
    z3_prem = src.groupby("ZIP3").LOG_PREMIUM.median()
    z3_credit = src.groupby("ZIP3").CREDIT_SCORE.mean()
    z3_size = src.groupby("ZIP3").size()
    zip_size = src.groupby("ZIP_CD").size()
    state_credit = src.groupby("STATE_CD").CREDIT_SCORE.mean()
    for d in dfs:
        d["PREM_VS_CELL"] = d.LOG_PREMIUM - d.join(cell, on=["STATE_CD", "COV_PKG_TYPE"]).CELL_LOG_PREM
        d["ZIP3_LOG_PREM"] = d.ZIP3.map(z3_prem).astype(float)
        d["PREM_VS_ZIP3"] = d.LOG_PREMIUM - d.ZIP3_LOG_PREM
        d["ZIP3_CREDIT"] = d.ZIP3.map(z3_credit).astype(float)
        d["CREDIT_VS_ZIP3"] = d.CREDIT_SCORE - d.ZIP3_CREDIT
        d["CREDIT_VS_STATE"] = d.CREDIT_SCORE - d.STATE_CD.map(state_credit).astype(float)
        d["ZIP3_QUOTES"] = d.ZIP3.map(z3_size).astype(float)
        d["ZIP_QUOTES"] = d.ZIP_CD.map(zip_size).astype(float)
    return tuple(dfs)


def target_encode(fit_df, y, apply_dfs, col, smooth=50, n_splits=5, seed=11):
    """Smoothed target mean. Fit rows get out-of-fold values so a row never sees its own label."""
    prior = float(np.mean(y))
    s = fit_df[col].astype("object")
    y = pd.Series(np.asarray(y, dtype=float), index=fit_df.index)

    def enc(train_s, train_y, target_s):
        st = train_y.groupby(train_s).agg(["sum", "count"])
        return target_s.map((st["sum"] + prior * smooth) / (st["count"] + smooth)).astype(float).fillna(prior)

    oof = pd.Series(np.nan, index=fit_df.index)
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(s):
        oof.iloc[te] = enc(s.iloc[tr], y.iloc[tr], s.iloc[te]).to_numpy()
    return oof.to_numpy(), [enc(s, y, d[col].astype("object")).to_numpy() for d in apply_dfs]


def base_columns(df):
    drop = set(NEVER_FEATURES) | {"ZIP_CD", "ZIP3", "VEH1_MAKE_MODEL", "ZIP3_ERA3", "CARRIER_ERA3", "CARRIER_YEAR", "STATE_YEAR", "CAT_STATE"}
    return [c for c in df.columns if c not in drop]


def to_model_frame(df, cols, categories):
    x = df[cols].copy()
    for c in cols:
        if c in CATEGORICALS:
            x[c] = pd.Categorical(x[c], categories=categories[c])
    return x


def category_levels(df):
    return {c: pd.Index(sorted(df[c].dropna().unique())) for c in CATEGORICALS}
