"""Member comparison and blend on v2 features: LightGBM, XGBoost, CatBoost, spline logit, on fresh folds of train + validate."""
import itertools
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
import config as C
import cvlab as L
import features as F

P = json.load(open("outputs/params_v2.json"))
LGB_P = dict(objective="binary", verbose=-1, n_jobs=14, subsample_freq=1, max_cat_to_onehot=8, min_data_per_group=100, **P["lgb"])
XGB_P = dict(tree_method="hist", enable_categorical=True, max_cat_to_onehot=8, n_jobs=14, **P["xgb"])
CAT_P = dict(iterations=800, learning_rate=0.03, depth=4, l2_leaf_reg=8, rsm=0.5, verbose=0, thread_count=14, allow_writing_files=False)
pool, y, levels = L.load_pool()
folds = L.make_folds(y, repeats=1, seed=555)
cats = [c for c in C.FEATURES_V2 if c in F.CATEGORICALS]
te_names = [f"TE_{c}" for c in C.TE_COLS_V2]
nums = [c for c in C.FEATURES_V2 if c not in F.CATEGORICALS] + te_names


def as_object(X):
    X = X.copy()
    for c in cats:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing")
    return X


def logit():
    num = make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=5, degree=2, include_bias=False, extrapolation="constant"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore", min_frequency=30))
    return make_pipeline(ColumnTransformer([("n", num, nums), ("c", cat, cats)]), LogisticRegression(C=0.03, max_iter=3000))


oof = {k: np.zeros(len(y)) for k in ("lgb", "xgb", "cat", "logit")}
for f, (tr, te) in enumerate(folds):
    Xa, Xb = L.fold_frames(pool, y, levels, tr, te, C.FEATURES_V2, C.TE_COLS_V2)
    ya = y[tr]
    oof["lgb"][te] = np.mean([lgb.LGBMClassifier(**LGB_P, random_state=s).fit(Xa, ya).predict_proba(Xb)[:, 1] for s in (1, 2, 3)], axis=0)
    oof["xgb"][te] = np.mean([xgb.XGBClassifier(**XGB_P, random_state=s).fit(Xa, ya).predict_proba(Xb)[:, 1] for s in (1, 2, 3)], axis=0)
    oof["cat"][te] = CatBoostClassifier(**CAT_P, random_seed=f, cat_features=cats).fit(as_object(Xa), ya).predict_proba(as_object(Xb))[:, 1]
    oof["logit"][te] = logit().fit(as_object(Xa), ya).predict_proba(as_object(Xb))[:, 1]
    print("fold", f, {k: round(roc_auc_score(y[te], v[te]), 4) for k, v in oof.items()}, flush=True)
np.savez("outputs/19_oof_v2.npz", y=y, **oof)


def fold_mean(p):
    return np.array([roc_auc_score(y[te], p[te]) for _, te in folds])


def top(p):
    k = int(np.ceil(len(y) * .1))
    return y[np.argsort(-p, kind="stable")[:k]].mean()


members = list(oof)
for k in members:
    a = fold_mean(oof[k])
    print(f"{k:6s} auc {a.mean():.5f} sd {a.std():.4f} p@10 {top(oof[k]):.4f}")
rows = []
for w in itertools.product([0, 1, 2, 3], repeat=4):
    if sum(w) == 0:
        continue
    p = sum(wi * oof[k] for wi, k in zip(w, members)) / sum(w)
    rows.append((*w, fold_mean(p).mean(), top(p)))
t = pd.DataFrame(rows, columns=[*members, "auc", "p10"]).sort_values("auc", ascending=False)
t.round(5).to_csv("outputs/19_blends.csv", index=False)
print(t.head(10).round(5).to_string(index=False))
print("equal", t[(t.lgb == 1) & (t.xgb == 1) & (t.cat == 1) & (t.logit == 1)].round(5).to_string(index=False))
print("no logit", t[(t.lgb == 1) & (t.xgb == 1) & (t.cat == 1) & (t.logit == 0)].round(5).to_string(index=False))
