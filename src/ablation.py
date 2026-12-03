"""Feature-set ablation with repeated stratified CV on the training split only.

Validate stays untouched here. Target encoding is refit inside each fold.
"""
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
import features as F

warnings.filterwarnings("ignore")
train = F.load_split("train")
print("price-gap R2 check")
train, = F.add_price_gap(train)
m = train.LOG_PREMIUM.notna()
print("  oof R2 of expected log premium:", round(1 - ((train.PRICE_GAP[m]) ** 2).mean() / train.LOG_PREMIUM[m].var(), 4))
y = train[F.TARGET].to_numpy()
levels = F.category_levels(train)
all_cols = F.base_columns(train)
print(len(all_cols), "base columns")

raw_policy = ["QUOTED_AMT", "CREDIT_SCORE", "CAT_ZONE", "NUM_DRIVERS", "NUM_LOANED_VEH", "NUM_OWNED_VEH", "NUM_LEASED_VEH", "TOTAL_NUM_VEH",
              "PRIOR_CLAIMS_CNT", "MULTI_QUOTE_IND", "STATE_CD", "COV_PKG_TYPE", "DISCOUNT_IND", "HOME_POLICY_IND", "PRIOR_CARRIER_GRP",
              "PRIMARY_PARKING", "QUOTE_CHANNEL"]
drv = [c for c in all_cols if c.startswith("DRV_")]
veh = [c for c in all_cols if c.startswith("VEH") and c != "VEH_PER_DRIVER"]
dates = ["QUOTE_YEAR", "QUOTE_MONTH", "QUOTE_DOW"]
ratios = ["PREMIUM_PER_DRIVER", "PREMIUM_PER_VEH", "VEH_PER_DRIVER"]
gap = ["PRICE_GAP", "EXPECTED_LOG_PREMIUM"]
fu = ["DAYS_TO_FOLLOWUP"]
core = raw_policy + drv + veh + dates + ratios + gap

SETS = {
    "A raw policy": (raw_policy, []),
    "B +drivers": (raw_policy + drv, []),
    "C +vehicles": (raw_policy + drv + veh, []),
    "D +dates+ratios": (raw_policy + drv + veh + dates + ratios, []),
    "E +price gap": (core, []),
    "F +followup": (core + fu, []),
    "G +TE zip3": (core, ["ZIP3"]),
    "H +TE zip": (core, ["ZIP_CD"]),
    "I +TE make_model": (core, ["VEH1_MAKE_MODEL"]),
    "J core only policy+gap": (raw_policy + gap, []),
    "K J+dates": (raw_policy + gap + dates, []),
}
PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
              reg_lambda=5.0, cat_smooth=30, min_data_per_group=100, cat_l2=10, max_cat_to_onehot=8, n_estimators=2000, verbose=-1, n_jobs=8)
cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(train, y))


def run(cols, te_cols):
    fold_scores, iters = [], []
    for i, (tr, te) in enumerate(cv):
        a, b = train.iloc[tr], train.iloc[te]
        Xa, Xb = F.to_model_frame(a, cols, levels), F.to_model_frame(b, cols, levels)
        for c in te_cols:
            oof, (pb,) = F.target_encode(a, y[tr], [b], c)
            Xa[f"TE_{c}"], Xb[f"TE_{c}"] = oof, pb
        mdl = lgb.LGBMClassifier(**PARAMS, random_state=i).fit(Xa, y[tr], eval_set=[(Xb, y[te])], eval_metric="auc",
                                                               callbacks=[lgb.early_stopping(150, verbose=False)])
        fold_scores.append(roc_auc_score(y[te], mdl.predict_proba(Xb)[:, 1]))
        iters.append(mdl.best_iteration_)
    return np.mean(fold_scores), np.std(fold_scores), int(np.mean(iters))


rows = []
for name, (cols, te) in SETS.items():
    t0 = time.time()
    mean, sd, it = run(cols, te)
    rows.append(dict(set=name, n=len(cols) + len(te), auc=round(mean, 5), sd=round(sd, 4), iters=it))
    print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv("outputs/03_ablation.csv", index=False)
