"""Round 3: do the explicit year crosses beat the shortlist? Same scoring folds as the selection curve. Training split only."""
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
imp = pd.read_csv("outputs/07_permutation_importance.csv", index_col=0)
short = [c for c in imp.index[imp.t > 2] if c != "TE_ZIP3"]
print(len(short), short)
crosses = ["ERA_2017P", "EDU_X_ERA", "EDU_MAJORITY_X_ERA", "DISC_X_2016", "HOME_X_2016", "PREM_X_EARLY", "AGE_PEAK_35_50"]
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
              reg_lambda=5.0, cat_smooth=30, min_data_per_group=100, cat_l2=10, max_cat_to_onehot=8, n_estimators=230, verbose=-1, n_jobs=8)
cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(train, y))


def fold_aucs(use):
    s = []
    for f, (tr, te) in enumerate(cv):
        a, b = train.iloc[tr], train.iloc[te]
        Xa, Xb = F.to_model_frame(a, use, levels), F.to_model_frame(b, use, levels)
        oof, (pb,) = F.target_encode(a, y[tr], [b], "ZIP3")
        Xa["TE_ZIP3"], Xb["TE_ZIP3"] = oof, pb
        m = lgb.LGBMClassifier(**PARAMS, random_state=f).fit(Xa, y[tr])
        s.append(roc_auc_score(y[te], m.predict_proba(Xb)[:, 1]))
    return np.array(s)


base = fold_aucs(short)
print("shortlist", round(base.mean(), 5))
sets = {"+all crosses": short + crosses,
        "+era+edu": short + ["ERA_2017P", "EDU_X_ERA", "EDU_MAJORITY_X_ERA"],
        "+disc/home": short + ["DISC_X_2016", "HOME_X_2016"],
        "+prem early": short + ["PREM_X_EARLY"],
        "+age peak": short + ["AGE_PEAK_35_50"],
        "+home raw+quoted": short + ["HOME_POLICY_IND", "QUOTED_AMT", "ERA_2017P", "EDU_X_ERA", "DISC_X_2016", "HOME_X_2016"]}
for k, c in sets.items():
    a = fold_aucs(c)
    print(f"{k:22s} {a.mean():.5f}  paired diff {(a - base).mean():+.5f} +/- {(a - base).std(ddof=1) / np.sqrt(len(a)):.5f}", flush=True)
