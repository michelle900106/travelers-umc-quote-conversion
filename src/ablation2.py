"""Round 2 ablation: household split of the driver table, market context, and candidate pruning. Training split only."""
import time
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
allc = [c for c in F.base_columns(train) if c != "DAYS_TO_FOLLOWUP"]
household = [c for c in allc if c.startswith(("ADULT_", "DEP_", "DRV1_")) or c == "EDU_TOTAL"]
market = ["PREM_VS_CELL", "ZIP3_LOG_PREM", "PREM_VS_ZIP3", "ZIP3_CREDIT", "CREDIT_VS_ZIP3", "CREDIT_VS_STATE", "ZIP3_QUOTES", "ZIP_QUOTES"]
base = [c for c in allc if c not in household + market]
veh_detail = [c for c in base if c.startswith("VEH") and c not in ("VEH_PER_DRIVER", "VEH_ROWS", "VEH_ROWS_MINUS_TOTAL")]
print(len(allc), len(base), len(household), len(market), len(veh_detail))

SETS = {
    "base+TEzip3": (base, ["ZIP3"]),
    "+household": (base + household, ["ZIP3"]),
    "+market": (base + market, ["ZIP3"]),
    "+household+market": (allc, ["ZIP3"]),
    "all +TE make": (allc, ["ZIP3", "VEH1_MAKE"]),
    "all no TE": (allc, []),
    "all minus veh detail": ([c for c in allc if c not in veh_detail], ["ZIP3"]),
    "all minus VEH_ROWS": ([c for c in allc if c not in ("VEH_ROWS", "VEH_ROWS_MINUS_TOTAL")], ["ZIP3"]),
}
PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
              reg_lambda=5.0, cat_smooth=30, min_data_per_group=100, cat_l2=10, max_cat_to_onehot=8, n_estimators=2000, verbose=-1, n_jobs=8)
cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(train, y))


def run(cols, te_cols):
    scores, iters = [], []
    for i, (tr, te) in enumerate(cv):
        a, b = train.iloc[tr], train.iloc[te]
        Xa, Xb = F.to_model_frame(a, cols, levels), F.to_model_frame(b, cols, levels)
        for c in te_cols:
            oof, (pb,) = F.target_encode(a, y[tr], [b], c)
            Xa[f"TE_{c}"], Xb[f"TE_{c}"] = oof, pb
        mdl = lgb.LGBMClassifier(**PARAMS, random_state=i).fit(Xa, y[tr], eval_set=[(Xb, y[te])], eval_metric="auc",
                                                               callbacks=[lgb.early_stopping(150, verbose=False)])
        scores.append(roc_auc_score(y[te], mdl.predict_proba(Xb)[:, 1]))
        iters.append(mdl.best_iteration_)
    return np.mean(scores), np.std(scores), int(np.mean(iters))


rows = []
for name, (cols, te) in SETS.items():
    t0 = time.time()
    mean, sd, it = run(cols, te)
    rows.append(dict(set=name, n=len(cols) + len(te), auc=round(float(mean), 5), sd=round(float(sd), 4), iters=it))
    print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv("outputs/06_ablation2.csv", index=False)
