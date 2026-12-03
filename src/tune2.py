"""Time-boxed Optuna tuning on the v2 feature set, using train + validate CV."""
import json
import numpy as np
import optuna
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score
import config as C
import cvlab as L

optuna.logging.set_verbosity(optuna.logging.WARNING)
pool, y, levels = L.load_pool()
folds = L.make_folds(y, repeats=2, seed=808)
cached = [(*L.fold_frames(pool, y, levels, tr, te, C.FEATURES_V2, C.TE_COLS_V2), y[tr], y[te]) for tr, te in folds]


def lgb_obj(t):
    p = dict(objective="binary", verbose=-1, n_jobs=14, subsample_freq=1, max_cat_to_onehot=8, min_data_per_group=100,
             learning_rate=t.suggest_float("learning_rate", 0.008, 0.05, log=True), n_estimators=t.suggest_int("n_estimators", 150, 900, step=50),
             num_leaves=t.suggest_int("num_leaves", 3, 24), min_child_samples=t.suggest_int("min_child_samples", 20, 250),
             subsample=t.suggest_float("subsample", 0.5, 1.0), colsample_bytree=t.suggest_float("colsample_bytree", 0.15, 0.7),
             reg_lambda=t.suggest_float("reg_lambda", 0.5, 50, log=True), reg_alpha=t.suggest_float("reg_alpha", 0.01, 10, log=True),
             cat_smooth=t.suggest_float("cat_smooth", 5, 100), cat_l2=t.suggest_float("cat_l2", 1, 50))
    return np.mean([roc_auc_score(yb, lgb.LGBMClassifier(**p, random_state=i).fit(Xa, ya).predict_proba(Xb)[:, 1]) for i, (Xa, Xb, ya, yb) in enumerate(cached)])


def xgb_obj(t):
    p = dict(tree_method="hist", enable_categorical=True, max_cat_to_onehot=8, n_jobs=14,
             learning_rate=t.suggest_float("learning_rate", 0.01, 0.05, log=True), n_estimators=t.suggest_int("n_estimators", 150, 800, step=50),
             max_depth=t.suggest_int("max_depth", 2, 5), min_child_weight=t.suggest_float("min_child_weight", 1, 40), subsample=t.suggest_float("subsample", 0.5, 1.0),
             colsample_bytree=t.suggest_float("colsample_bytree", 0.15, 0.7), reg_lambda=t.suggest_float("reg_lambda", 0.5, 50, log=True),
             reg_alpha=t.suggest_float("reg_alpha", 0.01, 10, log=True), gamma=t.suggest_float("gamma", 0, 3))
    return np.mean([roc_auc_score(yb, xgb.XGBClassifier(**p, random_state=i).fit(Xa, ya).predict_proba(Xb)[:, 1]) for i, (Xa, Xb, ya, yb) in enumerate(cached)])


out = {}
for name, obj, trials, secs in [("lgb", lgb_obj, 100, 420), ("xgb", xgb_obj, 60, 480)]:
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2))
    st.optimize(obj, n_trials=trials, timeout=secs)
    out[name] = st.best_params
    print(name, "trials", len(st.trials), "best cv auc", round(st.best_value, 5), st.best_params, flush=True)
json.dump(out, open("outputs/params_v2.json", "w"), indent=1)
