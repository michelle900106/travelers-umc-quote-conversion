"""SEMMA Assess + delivery.

Stage 1: fit on train, score validate (labels unseen until now) for the honest performance estimate.
Stage 2: refit the same recipe on train + validate, predict holdout, write the submission.
"""
import json
import sys
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
import config as C
import features as F

warnings.filterwarnings("ignore")
TUNED = json.load(open("outputs/tuned_params.json"))
SEEDS = [11, 22, 33]
CAT_SEEDS = [11]
LGB_P = dict(objective="binary", verbose=-1, n_jobs=8, subsample_freq=1, max_cat_to_onehot=8, min_data_per_group=100, **TUNED["lgb"])
XGB_P = dict(tree_method="hist", enable_categorical=True, max_cat_to_onehot=8, n_jobs=8, **TUNED["xgb"])
CAT_P = dict(iterations=700, learning_rate=0.03, depth=5, l2_leaf_reg=6, rsm=0.5, verbose=0, thread_count=14, allow_writing_files=False)


def prepare(fit, apply_df):
    """Learn every data-derived step on `fit` only, then apply to `apply_df`."""
    fit, apply_df = F.add_price_gap(fit, apply_df)
    fit, apply_df = F.add_market_context(fit, apply_df)
    levels = F.category_levels(fit)
    y = fit[F.TARGET].to_numpy().astype(int)
    Xf, Xa = F.to_model_frame(fit, C.FEATURES, levels), F.to_model_frame(apply_df, C.FEATURES, levels)
    oof, (pa,) = F.target_encode(fit, y, [apply_df], "ZIP3")
    Xf["TE_ZIP3"], Xa["TE_ZIP3"] = oof, pa
    return Xf, y, Xa


def as_object(X, cats):
    X = X.copy()
    for c in cats:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing")
    return X


def predict_all(Xf, y, Xa):
    cats = [c for c in C.FEATURES if c in F.CATEGORICALS]
    p = {"lgb": np.zeros(len(Xa)), "xgb": np.zeros(len(Xa)), "cat": np.zeros(len(Xa))}
    models = {}
    for s in SEEDS:
        m = lgb.LGBMClassifier(**LGB_P, random_state=s).fit(Xf, y)
        p["lgb"] += m.predict_proba(Xa)[:, 1] / len(SEEDS)
        models["lgb"] = m
        p["xgb"] += xgb.XGBClassifier(**XGB_P, random_state=s).fit(Xf, y).predict_proba(Xa)[:, 1] / len(SEEDS)
    for s in CAT_SEEDS:
        p["cat"] += CatBoostClassifier(**CAT_P, random_seed=s, cat_features=cats).fit(as_object(Xf, cats), y).predict_proba(as_object(Xa, cats))[:, 1] / len(CAT_SEEDS)
    p["blend"] = (p["lgb"] + p["xgb"] + p["cat"]) / 3
    return p, models


def top_decile(y, p):
    k = int(np.ceil(len(y) * 0.1))
    return y[np.argsort(-p, kind="stable")[:k]].mean()


def stage_assess():
    tr, va = F.load_split("train"), F.load_split("validate")
    Xf, y, Xv = prepare(tr, va)
    yv = va[F.TARGET].to_numpy().astype(int)
    p, models = predict_all(Xf, y, Xv)
    rows = [dict(model=k, auc=roc_auc_score(yv, v), p_at_top_decile=top_decile(yv, v), lift_top_decile=top_decile(yv, v) / yv.mean(),
                 pr_auc=average_precision_score(yv, v), logloss=log_loss(yv, v), brier=brier_score_loss(yv, v)) for k, v in p.items()]
    t = pd.DataFrame(rows).round(5)
    t.to_csv("outputs/12_validation_scores.csv", index=False)
    print(t.to_string(index=False))

    b, rng = p["blend"], np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(yv), len(yv))
        boots.append((roc_auc_score(yv[i], b[i]), top_decile(yv[i], b[i])))
    q = np.percentile(np.array(boots), [2.5, 97.5], axis=0).round(4)
    print("95% bootstrap CI AUC", q[:, 0], "P@10", q[:, 1])
    print("mean predicted", round(b.mean(), 4), "observed", round(yv.mean(), 4))

    out = va[["POLICY_ID", "QUOTE_YEAR", "STATE_CD", "QUOTE_CHANNEL", "CREDIT_SCORE", "DRV_AGE_MEAN"]].copy()
    out["y"], out["p"] = yv, b
    for k in ("lgb", "xgb", "cat"):
        out[f"p_{k}"] = p[k]
    out["GENDER_MIX"] = F.load_gender("validate", va)
    out.to_csv("outputs/12_validation_predictions.csv", index=False)

    out["decile"] = 10 - pd.qcut(out.p.rank(method="first"), 10, labels=False)
    g = out.groupby("decile").agg(n=("y", "size"), converters=("y", "sum"), obs=("y", "mean"), pred=("p", "mean"), min_score=("p", "min"), max_score=("p", "max"))
    g["lift"] = g.obs / yv.mean()
    g["cum_capture"] = g.converters.cumsum() / g.converters.sum()
    g.round(4).to_csv("outputs/12_decile_table.csv")
    print(g.round(4).to_string())

    print("\nSegment AUC / calibration on validate")
    seg = []
    for c in ["QUOTE_YEAR", "STATE_CD", "QUOTE_CHANNEL", "GENDER_MIX"]:
        for k, d in out.groupby(c):
            if d.y.sum() >= 15:
                seg.append(dict(segment=c, level=k, n=len(d), obs=d.y.mean(), pred=d.p.mean(), auc=roc_auc_score(d.y, d.p), share_flagged=(d.decile == 1).mean()))
    s = pd.DataFrame(seg).round(4)
    s.to_csv("outputs/12_segment_checks.csv", index=False)
    print(s.to_string(index=False))

    import shap
    sample = Xv.sample(min(3000, len(Xv)), random_state=0)
    sv = models["lgb"].booster_.predict(sample, pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(sv).mean(axis=0), index=sample.columns).sort_values(ascending=False)
    imp.round(5).to_csv("outputs/12_shap_importance.csv", header=["mean_abs_shap"])
    print(imp.head(15).round(4).to_string())
    print("shap version check", shap.__version__)


def stage_submit():
    tr, va, ho = F.load_split("train"), F.load_split("validate"), F.load_split("holdout")
    fit = pd.concat([tr, va], ignore_index=True)
    Xf, y, Xh = prepare(fit, ho)
    p, _ = predict_all(Xf, y, Xh)
    sub = pd.DataFrame({"POLICY_ID": ho.POLICY_ID, "CONVERT_IND_PRED": p["blend"]})
    assert len(sub) == 7375 and sub.POLICY_ID.is_unique and sub.CONVERT_IND_PRED.between(0, 1).all() and sub.CONVERT_IND_PRED.notna().all()
    sub.to_csv("outputs/submission.csv", index=False)
    pd.DataFrame(p).assign(POLICY_ID=ho.POLICY_ID.to_numpy()).to_csv("outputs/holdout_member_predictions.csv", index=False)
    print(sub.CONVERT_IND_PRED.describe().round(4).to_string())
    print("corr among members", pd.DataFrame(p).corr(method="spearman").round(3).to_string())


if __name__ == "__main__":
    {"assess": stage_assess, "submit": stage_submit}[sys.argv[1]]()
