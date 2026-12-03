"""SEMMA Model: compare model families on identical folds of the training split. Validate stays untouched."""
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import config as C
import features as F

warnings.filterwarnings("ignore")
train, = F.add_price_gap(F.load_split("train"))
train, = F.add_market_context(train)
y = train[F.TARGET].to_numpy().astype(int)
levels = F.category_levels(train)
cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(train, y))
cats = [c for c in C.FEATURES if c in F.CATEGORICALS]
nums = [c for c in C.FEATURES if c not in F.CATEGORICALS]
print(len(C.FEATURES), "features;", len(cats), "categorical")


def frames(tr, te):
    a, b = train.iloc[tr], train.iloc[te]
    Xa, Xb = F.to_model_frame(a, C.FEATURES, levels), F.to_model_frame(b, C.FEATURES, levels)
    oof, (pb,) = F.target_encode(a, y[tr], [b], "ZIP3")
    Xa["TE_ZIP3"], Xb["TE_ZIP3"] = oof, pb
    return Xa, Xb


def sk_prep(spline):
    num_steps = [SimpleImputer(strategy="median", add_indicator=False)]
    num_steps += [SplineTransformer(n_knots=6, degree=3, include_bias=False, extrapolation="constant"), StandardScaler()] if spline else [StandardScaler()]
    return ColumnTransformer([("n", make_pipeline(*num_steps), nums + ["TE_ZIP3"]),
                              ("c", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore", min_frequency=30)), cats)])


def as_object(X):
    X = X.copy()
    for c in cats:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing")
    return X


def fit_lr(Xa, ya, Xb, s, spline=False):
    m = make_pipeline(sk_prep(spline), LogisticRegression(C=0.05 if spline else 0.1, max_iter=2000))
    return m.fit(as_object(Xa), ya).predict_proba(as_object(Xb))[:, 1]


def fit_tree(Xa, ya, Xb, s):
    m = make_pipeline(sk_prep(False), DecisionTreeClassifier(max_depth=6, min_samples_leaf=80, random_state=s))
    return m.fit(as_object(Xa), ya).predict_proba(as_object(Xb))[:, 1]


def fit_rf(Xa, ya, Xb, s):
    m = make_pipeline(sk_prep(False), RandomForestClassifier(n_estimators=500, min_samples_leaf=15, max_features=0.25, n_jobs=-1, random_state=s))
    return m.fit(as_object(Xa), ya).predict_proba(as_object(Xb))[:, 1]


def fit_lgb(Xa, ya, Xb, s):
    return lgb.LGBMClassifier(**C.LGB_BASE, random_state=s).fit(Xa, ya).predict_proba(Xb)[:, 1]


def fit_xgb(Xa, ya, Xb, s):
    m = xgb.XGBClassifier(n_estimators=320, learning_rate=0.03, max_depth=4, min_child_weight=10, subsample=0.8, colsample_bytree=0.4, reg_lambda=5,
                          tree_method="hist", enable_categorical=True, max_cat_to_onehot=8, eval_metric="auc", n_jobs=8, random_state=s)
    return m.fit(Xa, ya).predict_proba(Xb)[:, 1]


def fit_cat(Xa, ya, Xb, s):
    m = CatBoostClassifier(iterations=700, learning_rate=0.03, depth=5, l2_leaf_reg=6, rsm=0.5, random_seed=s, verbose=0, thread_count=12,
                           cat_features=cats, allow_writing_files=False)
    return m.fit(as_object(Xa), ya).predict_proba(as_object(Xb))[:, 1]


MODELS = {"tree": fit_tree, "logit": fit_lr, "logit_spline": lambda *a: fit_lr(*a, spline=True), "rf": fit_rf, "lgb": fit_lgb, "xgb": fit_xgb, "cat": fit_cat}


def top_decile_precision(yt, p):
    k = int(np.ceil(len(yt) * 0.1))
    return yt[np.argsort(-p, kind="stable")[:k]].mean()


res, oof = [], {k: np.zeros((2, len(y))) for k in MODELS}
for name, fit in MODELS.items():
    t0, a, pp = time.time(), [], []
    for f, (tr, te) in enumerate(cv):
        Xa, Xb = frames(tr, te)
        p = fit(Xa, y[tr], Xb, f)
        oof[name][f // 5, te] = p
        a.append(roc_auc_score(y[te], p))
        pp.append(top_decile_precision(y[te], p))
    res.append(dict(model=name, auc=round(float(np.mean(a)), 5), sd=round(float(np.std(a)), 4), p_at_10=round(float(np.mean(pp)), 4), secs=int(time.time() - t0)))
    print(res[-1], flush=True)
pd.DataFrame(res).to_csv("outputs/10_model_comparison.csv", index=False)
np.savez("outputs/10_oof.npz", y=y, **oof)


def blend_auc(w):
    b = sum(wi * pd.DataFrame(oof[k].T).rank().to_numpy() for k, wi in w.items())
    s = []
    for f, (tr, te) in enumerate(cv):
        r = pd.Series(b[te, f // 5])
        s.append(roc_auc_score(y[te], r))
    return round(float(np.mean(s)), 5)


for w in [dict(lgb=1, xgb=1), dict(lgb=1, cat=1), dict(xgb=1, cat=1), dict(lgb=1, xgb=1, cat=1), dict(lgb=1, xgb=1, cat=1, logit_spline=1), dict(cat=1, logit_spline=1)]:
    print("blend", w, blend_auc(w))
