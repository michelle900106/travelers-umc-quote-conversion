"""Round 5: era-aware target encodings, then re-selection on the expanded list, paired on train + validate CV."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import config as C
import cvlab as L

pool, y, levels = L.load_pool()
folds = L.make_folds(y)
base = L.lgb_scores(pool, y, levels, folds, C.FEATURES)
L.report("round2 features", base)
for name, te in [("TE zip3+zip3_era", ("ZIP3", "ZIP3_ERA3")), ("TE zip3+carrier_era", ("ZIP3", "CARRIER_ERA3")), ("TE zip3+carrier_year", ("ZIP3", "CARRIER_YEAR")),
                 ("TE zip3+state_year", ("ZIP3", "STATE_YEAR")), ("TE zip3+cat_state", ("ZIP3", "CAT_STATE")), ("TE zip3+make", ("ZIP3", "VEH1_MAKE"))]:
    L.report(name, L.lgb_scores(pool, y, levels, folds, C.FEATURES, te_cols=te), base)

# Re-selection: drop-column evidence from permutation on folds unrelated to the scoring folds.
sel = L.make_folds(y, repeats=2, seed=404)
names = C.FEATURES + ["TE_ZIP3"]
drops = {c: [] for c in names}
rng = np.random.default_rng(1)
for f, (tr, te) in enumerate(sel):
    Xa, Xb = L.fold_frames(pool, y, levels, tr, te, C.FEATURES)
    m = lgb.LGBMClassifier(**L.FAST, random_state=f).fit(Xa, y[tr])
    b0 = roc_auc_score(y[te], m.predict_proba(Xb)[:, 1])
    for c in names:
        keep, d = Xb[c].copy(), []
        for _ in range(3):
            sh = keep.iloc[rng.permutation(len(keep))]
            sh.index = keep.index
            Xb[c] = sh
            d.append(b0 - roc_auc_score(y[te], m.predict_proba(Xb)[:, 1]))
        Xb[c] = keep
        drops[c].append(np.mean(d))
imp = pd.DataFrame(drops).T
res = pd.DataFrame({"drop": imp.mean(axis=1), "t": imp.mean(axis=1) / (imp.std(axis=1, ddof=1) / np.sqrt(imp.shape[1]))}).sort_values("drop", ascending=False)
res.round(5).to_csv("outputs/18_permutation_round2.csv")
print(res.round(5).to_string())
for t in [1, 2, 3]:
    use = [c for c in res.index[res.t > t] if c != "TE_ZIP3"]
    L.report(f"keep t>{t} (n={len(use)})", L.lgb_scores(pool, y, levels, folds, use), base)
