"""Submission v2: 2:2:2:1 blend of LightGBM, XGBoost, CatBoost and spline logit, fit on train + validate."""
import json
import warnings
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

warnings.filterwarnings("ignore")
P = json.load(open("outputs/params_v2.json"))
LGB_P = dict(objective="binary", verbose=-1, n_jobs=14, subsample_freq=1, max_cat_to_onehot=8, min_data_per_group=100, **P["lgb"])
XGB_P = dict(tree_method="hist", enable_categorical=True, max_cat_to_onehot=8, n_jobs=14, **P["xgb"])
CAT_P = dict(iterations=800, learning_rate=0.03, depth=4, l2_leaf_reg=8, rsm=0.5, verbose=0, thread_count=14, allow_writing_files=False)
WEIGHTS = dict(lgb=2, xgb=2, cat=2, logit=1)
cats = [c for c in C.FEATURES_V2 if c in F.CATEGORICALS]
nums = [c for c in C.FEATURES_V2 if c not in F.CATEGORICALS] + [f"TE_{c}" for c in C.TE_COLS_V2]


def as_object(X):
    X = X.copy()
    for c in cats:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing")
    return X


def logit():
    num = make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=5, degree=2, include_bias=False, extrapolation="constant"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore", min_frequency=30))
    return make_pipeline(ColumnTransformer([("n", num, nums), ("c", cat, cats)]), LogisticRegression(C=0.03, max_iter=3000))


# Shuffled-label check: any leak through features or target encoding would keep AUC above 0.5.
pool, y, levels = L.load_pool()
rng = np.random.default_rng(3)
y_fake = rng.permutation(y)
fake = L.lgb_scores(pool, y_fake, levels, L.make_folds(y_fake, repeats=1, seed=9), C.FEATURES_V2, te_cols=C.TE_COLS_V2, n_rep=1)
print(f"shuffled-label CV AUC {fake.mean():.4f} (should be about 0.5)", flush=True)

fit = pd.concat([F.load_split("train"), F.load_split("validate")], ignore_index=True)
ho = F.load_split("holdout")
fit, ho = F.add_price_gap(fit, ho)
fit, ho = F.add_market_context(fit, ho)
levels = F.category_levels(fit)
y = fit[F.TARGET].to_numpy().astype(int)
Xf, Xh = F.to_model_frame(fit, C.FEATURES_V2, levels), F.to_model_frame(ho, C.FEATURES_V2, levels)
for c in C.TE_COLS_V2:
    o, (ph,) = F.target_encode(fit, y, [ho], c)
    Xf[f"TE_{c}"], Xh[f"TE_{c}"] = o, ph

seeds = [1, 2, 3, 4, 5]
p = {"lgb": np.mean([lgb.LGBMClassifier(**LGB_P, random_state=s).fit(Xf, y).predict_proba(Xh)[:, 1] for s in seeds], axis=0),
     "xgb": np.mean([xgb.XGBClassifier(**XGB_P, random_state=s).fit(Xf, y).predict_proba(Xh)[:, 1] for s in seeds], axis=0),
     "cat": np.mean([CatBoostClassifier(**CAT_P, random_seed=s, cat_features=cats).fit(as_object(Xf), y).predict_proba(as_object(Xh))[:, 1] for s in seeds[:3]], axis=0),
     "logit": logit().fit(as_object(Xf), y).predict_proba(as_object(Xh))[:, 1]}
blend = sum(WEIGHTS[k] * p[k] for k in WEIGHTS) / sum(WEIGHTS.values())
sub = pd.DataFrame({"POLICY_ID": ho.POLICY_ID, "CONVERT_IND_PRED": blend})
assert len(sub) == 7375 and sub.POLICY_ID.is_unique and sub.CONVERT_IND_PRED.between(0, 1).all() and sub.CONVERT_IND_PRED.notna().all()
sub.to_csv("outputs/submission_v2.csv", index=False)
sub.to_csv("outputs/submission.csv", index=False)
pd.DataFrame(p).assign(POLICY_ID=ho.POLICY_ID.to_numpy()).to_csv("outputs/holdout_member_predictions_v2.csv", index=False)

v1 = pd.read_csv("outputs/submission_v1.csv").set_index("POLICY_ID").CONVERT_IND_PRED
h = pd.read_csv(F.SPLITS["holdout"][0] / F.SPLITS["holdout"][1], usecols=["POLICY_ID"])
ex = pd.read_csv(F.ROOT / "sample_submission.csv")
print("rows", len(sub), "| columns same as sample:", list(sub.columns) == list(ex.columns), "| ids match:", set(sub.POLICY_ID) == set(h.POLICY_ID), "| nulls:", int(sub.isna().sum().sum()))
print(sub.CONVERT_IND_PRED.describe().round(4).to_string())
print("spearman with v1:", round(sub.set_index("POLICY_ID").CONVERT_IND_PRED.corr(v1, method="spearman"), 4))
print(pd.DataFrame(p).corr(method="spearman").round(3).to_string())
