"""Stopping test: can a booster starting from the v3 blend learn anything more from the full feature pool?

The blend's out-of-fold score is the init score, so trees only fit what it has not explained.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import config as C
import cvlab as L
import features as F

pool, y, levels = L.load_pool()
d = np.load("outputs/24_oof_v3.npz")
blend = np.mean([d[k] for k in ("lgb", "xgb", "cat", "glm")], axis=0)
assert (d["y"] == y).all()
lo = np.log(blend / (1 - blend))
wide = [c for c in F.base_columns(pool) if c != "DAYS_TO_FOLLOWUP"]
print(len(wide), "features in the pool", flush=True)
folds = L.make_folds(y, repeats=3, seed=77)
base = np.array([roc_auc_score(y[te], lo[te]) for _, te in folds])
L.report("v3 blend (fold mean)", base)

BASEP = dict(objective="binary", subsample=0.8, subsample_freq=1, colsample_bytree=0.3, min_child_samples=80, reg_lambda=10, cat_smooth=50, cat_l2=20,
             min_data_per_group=100, max_cat_to_onehot=8, verbose=-1, n_jobs=14)
cached = [(F.to_model_frame(pool.iloc[tr], wide, levels), F.to_model_frame(pool.iloc[te], wide, levels)) for tr, te in folds]
gain = np.zeros(len(wide))
best_name, best_mean = None, -1
for name, extra in [("stumps lr.02 n200", dict(num_leaves=2, learning_rate=0.02, n_estimators=200)), ("leaves4 lr.02 n100", dict(num_leaves=4, learning_rate=0.02, n_estimators=100)),
                    ("leaves4 lr.02 n300", dict(num_leaves=4, learning_rate=0.02, n_estimators=300)), ("leaves8 lr.02 n100", dict(num_leaves=8, learning_rate=0.02, n_estimators=100)),
                    ("leaves8 lr.02 n300", dict(num_leaves=8, learning_rate=0.02, n_estimators=300))]:
    s, g = [], np.zeros(len(wide))
    for f, (tr, te) in enumerate(folds):
        Xa, Xb = cached[f]
        m = lgb.LGBMClassifier(**BASEP, **extra, random_state=f).fit(Xa, y[tr], init_score=lo[tr])
        s.append(roc_auc_score(y[te], lo[te] + m.predict(Xb, raw_score=True)))
        g += m.booster_.feature_importance("gain")
    a = np.array(s)
    L.report(name, a, base)
    if a.mean() > best_mean:
        best_mean, best_name, gain = a.mean(), name, g
print("top gain in", best_name)
print(pd.Series(gain / gain.sum(), index=wide).sort_values(ascending=False).head(15).round(4).to_string())
