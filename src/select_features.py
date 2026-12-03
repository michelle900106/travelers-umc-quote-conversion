"""Variable selection: permutation importance measured on out-of-fold data, then CV the shortlisted sets. Training split only."""
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
import features as F

warnings.filterwarnings("ignore")
train, = F.add_price_gap(F.load_split("train"))
train, = F.add_market_context(train)
y = train[F.TARGET].to_numpy()
levels = F.category_levels(train)
cols = [c for c in F.base_columns(train) if c != "DAYS_TO_FOLLOWUP"]
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
              reg_lambda=5.0, cat_smooth=30, min_data_per_group=100, cat_l2=10, max_cat_to_onehot=8, n_estimators=230, verbose=-1, n_jobs=8)
# Different seed from the scoring CV below, so the shortlist is not scored on the folds that picked it.
sel_cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2024).split(train, y))
score_cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(train, y))


def frames(tr, te, use):
    a, b = train.iloc[tr], train.iloc[te]
    Xa, Xb = F.to_model_frame(a, use, levels), F.to_model_frame(b, use, levels)
    oof, (pb,) = F.target_encode(a, y[tr], [b], "ZIP3")
    Xa["TE_ZIP3"], Xb["TE_ZIP3"] = oof, pb
    return Xa, Xb


names = cols + ["TE_ZIP3"]
rng = np.random.default_rng(0)
drops = {c: [] for c in names}
for f, (tr, te) in enumerate(sel_cv):
    Xa, Xb = frames(tr, te, cols)
    m = lgb.LGBMClassifier(**PARAMS, random_state=f).fit(Xa, y[tr])
    base = roc_auc_score(y[te], m.predict_proba(Xb)[:, 1])
    for c in names:
        keep = Xb[c].copy()
        d = []
        for _ in range(3):
            shuffled = keep.iloc[rng.permutation(len(keep))]
            shuffled.index = keep.index
            Xb[c] = shuffled
            d.append(base - roc_auc_score(y[te], m.predict_proba(Xb)[:, 1]))
        Xb[c] = keep
        drops[c].append(np.mean(d))
    print("fold", f, round(base, 4), flush=True)

imp = pd.DataFrame(drops).T
res = pd.DataFrame({"mean_drop": imp.mean(axis=1), "t": imp.mean(axis=1) / (imp.std(axis=1, ddof=1) / np.sqrt(imp.shape[1]))}).sort_values("mean_drop", ascending=False)
res.round(5).to_csv("outputs/07_permutation_importance.csv")
print(res.head(45).round(5).to_string())


def cv_auc(use):
    s = []
    for f, (tr, te) in enumerate(score_cv):
        Xa, Xb = frames(tr, te, use)
        m = lgb.LGBMClassifier(**PARAMS, random_state=f).fit(Xa, y[tr])
        s.append(roc_auc_score(y[te], m.predict_proba(Xb)[:, 1]))
    return round(float(np.mean(s)), 5), round(float(np.std(s)), 4)


print("all", len(cols), cv_auc(cols))
out = []
for t in [3, 2, 1, 0.5]:
    use = [c for c in res.index[res.t > t] if c != "TE_ZIP3"]
    r = cv_auc(use)
    out.append(dict(t=t, n=len(use) + 1, auc=r[0], sd=r[1]))
    print(out[-1], flush=True)
pd.DataFrame(out).to_csv("outputs/07_selection_curve.csv", index=False)
