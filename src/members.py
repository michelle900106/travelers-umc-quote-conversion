"""Model members for the v3 blend: LightGBM, XGBoost, CatBoost, spline logit, and a compact step GLM."""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
import config as C
import features as F

P = json.load(open("outputs/params_v2.json"))
LGB_P = dict(objective="binary", verbose=-1, n_jobs=14, subsample_freq=1, max_cat_to_onehot=8, min_data_per_group=100, **P["lgb"])
XGB_P = dict(tree_method="hist", enable_categorical=True, max_cat_to_onehot=8, n_jobs=14, **P["xgb"])
CAT_P = dict(iterations=800, learning_rate=0.03, depth=4, l2_leaf_reg=8, rsm=0.5, verbose=0, thread_count=14, allow_writing_files=False)
FEATS = C.FEATURES_V3
TE = C.TE_COLS_V2
CATS = [c for c in FEATS if c in F.CATEGORICALS]
NUMS = [c for c in FEATS if c not in F.CATEGORICALS] + [f"TE_{c}" for c in TE]
GLM_NUM = ["AGE_WINDOW", "VEH_LT_DRV", "VEH_DRV_CLOSE", "EDU_23_X_ERA", "EDU_MAJORITY_X_ERA", "DRV3_OK_X_ERA", "DISC_X_2016", "HOME_X_2016", "COV_X_2016", "CAT_X_2016",
           "PREM_X_EARLY", "CREDIT_X_EARLY", "NY_X_ERA", "ERA_2017P", "IS_2016", "DRV_X_ERA", "ZIP_QUOTES", "DRV_SAFETY_MEAN", "VEH_SAFETY_MIN", "TE_ZIP3", "TE_VEH1_MAKE", "TE_CARRIER_YEAR"]
GLM_CAT = ["PRIOR_CARRIER_GRP", "COV_PKG_TYPE", "DISCOUNT_IND", "PRIMARY_PARKING"]


def as_object(X):
    X = X.copy()
    for c in CATS:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing")
    return X


def glm_frame(X, extra):
    g = as_object(X)[[c for c in GLM_NUM + GLM_CAT if c in X.columns]].copy()
    g["CAT_HIGH"] = (X.CAT_ZONE >= 4).astype(float)
    g["CAT_NUM"] = X.CAT_ZONE.astype(float)
    g["DRV_4P"] = (X.NUM_DRIVERS >= 4).astype(float)
    g["DRV_NUM"] = X.NUM_DRIVERS.astype(float)
    g["LOG_PREM"] = extra.LOG_PREMIUM.to_numpy()
    g["CREDIT"] = extra.CREDIT_SCORE.to_numpy()
    return g


def fit_glm(Xa, ya, Xb, extra_a, extra_b):
    a, b = glm_frame(Xa, extra_a), glm_frame(Xb, extra_b)
    nums = [c for c in a.columns if c not in GLM_CAT]
    prep = ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
                              ("c", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore")), GLM_CAT)])
    return make_pipeline(prep, LogisticRegression(C=0.3, max_iter=3000)).fit(a, ya).predict_proba(b)[:, 1]


def fit_spline(Xa, ya, Xb):
    num = make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=5, degree=2, include_bias=False, extrapolation="constant"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore", min_frequency=30))
    m = make_pipeline(ColumnTransformer([("n", num, NUMS), ("c", cat, CATS)]), LogisticRegression(C=0.03, max_iter=3000))
    return m.fit(as_object(Xa), ya).predict_proba(as_object(Xb))[:, 1]


def predict_members(Xa, ya, Xb, extra_a, extra_b, seeds=(1, 2, 3), cat_seeds=(1,)):
    return {"lgb": np.mean([lgb.LGBMClassifier(**LGB_P, random_state=s).fit(Xa, ya).predict_proba(Xb)[:, 1] for s in seeds], axis=0),
            "xgb": np.mean([xgb.XGBClassifier(**XGB_P, random_state=s).fit(Xa, ya).predict_proba(Xb)[:, 1] for s in seeds], axis=0),
            "cat": np.mean([CatBoostClassifier(**CAT_P, random_seed=s, cat_features=CATS).fit(as_object(Xa), ya).predict_proba(as_object(Xb))[:, 1] for s in cat_seeds], axis=0),
            "logit": fit_spline(Xa, ya, Xb),
            "glm": fit_glm(Xa, ya, Xb, extra_a, extra_b)}
