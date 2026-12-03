"""Which engineered features carry the lift, and what do their response curves look like?"""
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import features as F

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 60, "display.max_rows", 200)
train, = F.add_price_gap(F.load_split("train"))
y = train[F.TARGET].to_numpy()
levels = F.category_levels(train)
cols = [c for c in F.base_columns(train) if c != "DAYS_TO_FOLLOWUP"]
X = F.to_model_frame(train, cols, levels)
oof_gain = np.zeros(len(cols))
oof = np.zeros(len(y))
for i, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(X, y)):
    m = lgb.LGBMClassifier(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.4, reg_lambda=5, cat_smooth=30, n_estimators=350, verbose=-1, n_jobs=8, random_state=i).fit(X.iloc[tr], y[tr])
    oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    oof_gain += m.booster_.feature_importance("gain")
print("cv auc", round(roc_auc_score(y, oof), 4))
imp = pd.Series(oof_gain / oof_gain.sum(), index=cols).sort_values(ascending=False)
print(imp.head(30).round(4).to_string())

print("\n### Response curves")
for c in imp.index[:14]:
    s = train[c]
    if s.dtype == "object" or str(s.dtype) in ("str", "string") or s.nunique() <= 12:
        print(train.groupby(c, dropna=False)[F.TARGET].agg(n="size", rate="mean").round(3).T.to_string())
    else:
        print(c, train.groupby(pd.qcut(s, 8, duplicates="drop"), observed=True)[F.TARGET].mean().round(3).to_dict())

print("\n### Date detail")
dt = pd.to_datetime(train.QUOTE_DT)
print("year", train.groupby(dt.dt.year)[F.TARGET].mean().round(3).to_dict())
print("quarter", train.groupby(dt.dt.to_period("Q").astype(str))[F.TARGET].agg(["size", "mean"]).round(3).T.to_string())
print("day of month", train.groupby(dt.dt.day)[F.TARGET].mean().round(3).to_dict())

print("\n### ZIP3 / state")
z = train.groupby(["STATE_CD", "ZIP3"], dropna=False)[F.TARGET].agg(n="size", rate="mean").query("n>=100").round(3)
print(z.sort_values("rate").to_string())
print("zip per state", train.groupby("STATE_CD").ZIP_CD.nunique().to_dict(), "zip3", train.groupby("STATE_CD").ZIP3.nunique().to_dict())
