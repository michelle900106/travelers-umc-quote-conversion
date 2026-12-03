"""v3 member comparison and blend on fresh folds of train + validate. Uses the same folds as blend2 for a v2 vs v3 comparison."""
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import cvlab as L
import members as M

pool, y, levels = L.load_pool()
folds = L.make_folds(y, repeats=1, seed=555)
oof = {k: np.zeros(len(y)) for k in ("lgb", "xgb", "cat", "logit", "glm")}
for f, (tr, te) in enumerate(folds):
    Xa, Xb = L.fold_frames(pool, y, levels, tr, te, M.FEATS, M.TE)
    p = M.predict_members(Xa, y[tr], Xb, pool.iloc[tr], pool.iloc[te])
    for k, v in p.items():
        oof[k][te] = v
    print("fold", f, {k: round(roc_auc_score(y[te], v[te]), 4) for k, v in oof.items()}, flush=True)
np.savez("outputs/24_oof_v3.npz", y=y, **oof)


def fold_mean(p):
    return np.mean([roc_auc_score(y[te], p[te]) for _, te in folds])


def top(p):
    return y[np.argsort(-p, kind="stable")[:int(np.ceil(len(y) * .1))]].mean()


names = list(oof)
for k in names:
    print(f"{k:6s} auc {fold_mean(oof[k]):.5f} p@10 {top(oof[k]):.4f}")
rows = [(*w, fold_mean(sum(a * oof[k] for a, k in zip(w, names)) / sum(w)), top(sum(a * oof[k] for a, k in zip(w, names)) / sum(w)))
        for w in itertools.product([0, 1, 2], repeat=5) if sum(w)]
t = pd.DataFrame(rows, columns=[*names, "auc", "p10"]).sort_values("auc", ascending=False)
t.round(5).to_csv("outputs/24_blends.csv", index=False)
print(t.head(10).round(5).to_string(index=False))
print(t[(t.lgb == 2) & (t.xgb == 2) & (t.cat == 2) & (t.logit == 1) & (t.glm == 0)].round(5).to_string(index=False))
print(t[(t.lgb == 2) & (t.xgb == 2) & (t.cat == 2) & (t.logit == 1) & (t.glm == 1)].round(5).to_string(index=False))
