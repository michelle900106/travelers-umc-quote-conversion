"""Optuna tuning for LightGBM and XGBoost on the training split, with folds unrelated to those used for selection."""
import json
import warnings
import numpy as np
import optuna
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
import config as C
import features as F

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
train, = F.add_price_gap(F.load_split("train"))
train, = F.add_market_context(train)
y = train[F.TARGET].to_numpy().astype(int)
levels = F.category_levels(train)
cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=777).split(train, y))
cached = []
for tr, te in cv:
    a, b = train.iloc[tr], train.iloc[te]
    Xa, Xb = F.to_model_frame(a, C.FEATURES, levels), F.to_model_frame(b, C.FEATURES, levels)
    oof, (pb,) = F.target_encode(a, y[tr], [b], "ZIP3")
    Xa["TE_ZIP3"], Xb["TE_ZIP3"] = oof, pb
    cached.append((Xa, y[tr], Xb, y[te]))


def lgb_obj(t):
    p = dict(objective="binary", verbose=-1, n_jobs=8, subsample_freq=1, max_cat_to_onehot=8, min_data_per_group=100,
             learning_rate=t.suggest_float("learning_rate", 0.01, 0.06, log=True), n_estimators=t.suggest_int("n_estimators", 150, 1000, step=50),
             num_leaves=t.suggest_int("num_leaves", 4, 31), min_child_samples=t.suggest_int("min_child_samples", 20, 200),
             subsample=t.suggest_float("subsample", 0.5, 1.0), colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 0.8),
             reg_lambda=t.suggest_float("reg_lambda", 0.5, 50, log=True), reg_alpha=t.suggest_float("reg_alpha", 0.01, 10, log=True),
             cat_smooth=t.suggest_float("cat_smooth", 5, 100), cat_l2=t.suggest_float("cat_l2", 1, 50))
    return np.mean([roc_auc_score(yb, lgb.LGBMClassifier(**p, random_state=i).fit(Xa, ya).predict_proba(Xb)[:, 1]) for i, (Xa, ya, Xb, yb) in enumerate(cached)])


def xgb_obj(t):
    p = dict(tree_method="hist", enable_categorical=True, max_cat_to_onehot=8, n_jobs=8,
             learning_rate=t.suggest_float("learning_rate", 0.01, 0.06, log=True), n_estimators=t.suggest_int("n_estimators", 150, 1000, step=50),
             max_depth=t.suggest_int("max_depth", 2, 6), min_child_weight=t.suggest_float("min_child_weight", 1, 40), subsample=t.suggest_float("subsample", 0.5, 1.0),
             colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 0.8), reg_lambda=t.suggest_float("reg_lambda", 0.5, 50, log=True),
             reg_alpha=t.suggest_float("reg_alpha", 0.01, 10, log=True), gamma=t.suggest_float("gamma", 0, 3))
    return np.mean([roc_auc_score(yb, xgb.XGBClassifier(**p, random_state=i).fit(Xa, ya).predict_proba(Xb)[:, 1]) for i, (Xa, ya, Xb, yb) in enumerate(cached)])


out = {}
for name, obj, n in [("lgb", lgb_obj, 120), ("xgb", xgb_obj, 80)]:
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
    st.optimize(obj, n_trials=n, show_progress_bar=False)
    out[name] = st.best_params
    print(name, "best cv auc", round(st.best_value, 5), st.best_params, flush=True)
json.dump(out, open("outputs/tuned_params.json", "w"), indent=1)
