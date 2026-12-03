"""Submission v3: equal blend of LightGBM, XGBoost, CatBoost and the compact GLM, fit on train + validate."""
import warnings
import numpy as np
import pandas as pd
import cvlab as L
import features as F
import members as M

warnings.filterwarnings("ignore")
# Shuffled-label check through the full feature and target-encoding path.
pool, y, levels = L.load_pool()
y_fake = np.random.default_rng(3).permutation(y)
fake = L.lgb_scores(pool, y_fake, levels, L.make_folds(y_fake, repeats=1, seed=9), M.FEATS, te_cols=M.TE, n_rep=1)
print(f"shuffled-label CV AUC {fake.mean():.4f} (should be about 0.5)", flush=True)

fit = pd.concat([F.load_split("train"), F.load_split("validate")], ignore_index=True)
ho = F.load_split("holdout")
fit, ho = F.add_price_gap(fit, ho)
fit, ho = F.add_market_context(fit, ho)
levels = F.category_levels(fit)
y = fit[F.TARGET].to_numpy().astype(int)
Xf, Xh = F.to_model_frame(fit, M.FEATS, levels), F.to_model_frame(ho, M.FEATS, levels)
for c in M.TE:
    o, (ph,) = F.target_encode(fit, y, [ho], c)
    Xf[f"TE_{c}"], Xh[f"TE_{c}"] = o, ph

p = M.predict_members(Xf, y, Xh, fit, ho, seeds=(1, 2, 3, 4, 5), cat_seeds=(1, 2, 3))
blend = np.mean([p[k] for k in ("lgb", "xgb", "cat", "glm")], axis=0)
sub = pd.DataFrame({"POLICY_ID": ho.POLICY_ID, "CONVERT_IND_PRED": blend})
assert len(sub) == 7375 and sub.POLICY_ID.is_unique and sub.CONVERT_IND_PRED.between(0, 1).all() and sub.CONVERT_IND_PRED.notna().all()
sub.to_csv("outputs/submission_v3.csv", index=False)
sub.to_csv("outputs/submission.csv", index=False)
pd.DataFrame(p).assign(POLICY_ID=ho.POLICY_ID.to_numpy()).to_csv("outputs/holdout_member_predictions_v3.csv", index=False)

h = pd.read_csv(F.SPLITS["holdout"][0] / F.SPLITS["holdout"][1], usecols=["POLICY_ID"])
ex = pd.read_csv(F.ROOT / "sample_submission.csv")
print("rows", len(sub), "| columns same as sample:", list(sub.columns) == list(ex.columns), "| ids match:", set(sub.POLICY_ID) == set(h.POLICY_ID), "| nulls:", int(sub.isna().sum().sum()))
print(sub.CONVERT_IND_PRED.describe().round(4).to_string())
v2 = pd.read_csv("outputs/submission_v2.csv").set_index("POLICY_ID").CONVERT_IND_PRED
print("spearman with v2:", round(sub.set_index("POLICY_ID").CONVERT_IND_PRED.corr(v2, method="spearman"), 4))
