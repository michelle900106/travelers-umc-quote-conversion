"""Round 7: refined education threshold and 3-driver regime, plus cheap additions, paired on train + validate CV."""
import json
import config as C
import cvlab as L

P = dict(objective="binary", verbose=-1, n_jobs=14, subsample_freq=1, max_cat_to_onehot=8, min_data_per_group=100, **json.load(open("outputs/params_v2.json"))["lgb"])
pool, y, levels = L.load_pool()
folds = L.make_folds(y, repeats=4, seed=1234)


def run(cols, smooth=50):
    return L.lgb_scores(pool, y, levels, folds, cols, params=P, te_cols=C.TE_COLS_V2, n_rep=4, smooth=smooth)


base = run(C.FEATURES_V2)
L.report("v2", base)
new = ["EDU_23_X_ERA", "DRV_X_ERA", "DRV3_OK_X_ERA", "VEHDIFF_X_ERA", "EDUN_X_ERA"]
for c in new:
    L.report("+" + c, run(C.FEATURES_V2 + [c]), base)
L.report("+edu23+drv3", run(C.FEATURES_V2 + ["EDU_23_X_ERA", "DRV3_OK_X_ERA"]), base)
L.report("+edu23+drv3+drvera", run(C.FEATURES_V2 + ["EDU_23_X_ERA", "DRV3_OK_X_ERA", "DRV_X_ERA"]), base)
L.report("+all", run(C.FEATURES_V2 + new), base)
L.report("+all, smooth 100", run(C.FEATURES_V2 + new, 100), base)
L.report("+all, drop EDU_MAJORITY", run([c for c in C.FEATURES_V2 if c != "EDU_MAJORITY_X_ERA"] + new), base)
