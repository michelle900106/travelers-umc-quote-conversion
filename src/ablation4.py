"""Round 4: value of the driver/vehicle pairing and wider year crosses, paired on train + validate CV."""
import config as C
import cvlab as L

pool, y, levels = L.load_pool()
folds = L.make_folds(y)
v1 = C.FEATURES
base = L.lgb_scores(pool, y, levels, folds, v1)
L.report("v1 features", base)
pair = ["VEH_MINUS_DRV", "VEH_LT_DRV", "VEH_DRV_CLOSE"]
crosses16 = ["IS_2016", "COV_ORD", "COV_X_2016", "CAT_X_2016"]
early = ["CREDIT_X_EARLY"]
state = ["NY_X_ERA", "FL_X_ERA"]
age = ["AGE_WINDOW"]
for name, add in [("+pair", pair), ("+2016 crosses", crosses16), ("+credit early", early), ("+state era", state), ("+age window", age),
                  ("+all new", pair + crosses16 + early + state + age)]:
    L.report(name, L.lgb_scores(pool, y, levels, folds, v1 + add), base)
