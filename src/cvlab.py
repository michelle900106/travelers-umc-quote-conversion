"""Shared CV harness on train + validate. Every comparison is paired on the same folds and seeds."""
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
import config as C
import features as F

warnings.filterwarnings("ignore")
FAST = dict(C.LGB_BASE)
FAST.update(n_jobs=12)


def load_pool():
    pool = pd.concat([F.load_split("train"), F.load_split("validate")], ignore_index=True)
    pool, = F.add_price_gap(pool)
    pool, = F.add_market_context(pool)
    return pool, pool[F.TARGET].to_numpy().astype(int), F.category_levels(pool)


def make_folds(y, repeats=3, seed=2026):
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(np.zeros(len(y)), y))


def fold_frames(pool, y, levels, tr, te, cols, te_cols=("ZIP3",), smooth=50):
    a, b = pool.iloc[tr], pool.iloc[te]
    Xa, Xb = F.to_model_frame(a, cols, levels), F.to_model_frame(b, cols, levels)
    for c in te_cols:
        o, (pb,) = F.target_encode(a, y[tr], [b], c, smooth=smooth)
        Xa[f"TE_{c}"], Xb[f"TE_{c}"] = o, pb
    return Xa, Xb


def lgb_scores(pool, y, levels, folds, cols, params=FAST, te_cols=("ZIP3",), n_rep=3, return_oof=False, smooth=50):
    scores, oof = [], np.zeros(len(y))
    for f, (tr, te) in enumerate(folds):
        Xa, Xb = fold_frames(pool, y, levels, tr, te, cols, te_cols, smooth)
        p = lgb.LGBMClassifier(**params, random_state=f).fit(Xa, y[tr]).predict_proba(Xb)[:, 1]
        scores.append(roc_auc_score(y[te], p))
        oof[te] += p / n_rep
    return (np.array(scores), oof) if return_oof else np.array(scores)


def report(name, a, base=None):
    txt = f"{name:34s} {a.mean():.5f}"
    if base is not None:
        d = a - base
        txt += f"  diff {d.mean():+.5f} +/- {d.std(ddof=1) / np.sqrt(len(d)):.5f}"
    print(txt, flush=True)
