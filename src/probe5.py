"""Is the 2017+ education effect about count rather than share, and who are the under-predicted 3-driver policies?"""
import numpy as np
import pandas as pd
import features as F

pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200)
Y = F.TARGET
t = pd.concat([F.load_split("train"), F.load_split("validate")], ignore_index=True)
t["res"] = t[Y] - np.load("outputs/21_oof_pool.npy")
t["ERA"] = np.where(t.QUOTE_YEAR >= 2017, "17+", "early")
t["EDU_N"] = t.EDU_TOTAL
t["ADULT_EDU"] = t.ADULT_EDU_SUM.fillna(0)
t["DEP_EDU"] = t.DEP_EDU_SUM.fillna(0)
t["DRV"] = t.NUM_DRIVERS.clip(upper=5)
for e, g in t.groupby("ERA"):
    print(f"\n=== {e}: rate by NUM_DRIVERS x education count")
    print(g.pivot_table(index="DRV", columns="EDU_N", values=Y, aggfunc="mean").round(3).to_string())
    print(g.pivot_table(index="DRV", columns="EDU_N", values=Y, aggfunc="size").to_string())
    print("residual")
    print(g.pivot_table(index="DRV", columns="EDU_N", values="res", aggfunc="mean").round(3).to_string())

e = t[t.ERA == "17+"]
print("\n=== 17+: adults' edu x dependents' edu, rate (n)")
print(e.pivot_table(index="ADULT_EDU", columns="DEP_EDU", values=Y, aggfunc="mean").round(3).to_string())
print(e.pivot_table(index="ADULT_EDU", columns="DEP_EDU", values=Y, aggfunc="size").to_string())
print("\n=== 17+: 3-driver policies")
d3 = e[e.NUM_DRIVERS == 3]
for c in ["ADULT_CNT", "DRV_DEPENDENT_CNT", "EDU_N", "VEH_MINUS_DRV", "AGE_WINDOW", "HOME_POLICY_IND", "DISCOUNT_IND", "COV_PKG_TYPE", "CAT_ZONE"]:
    print(d3.groupby(c, dropna=False).agg(n=(Y, "size"), rate=(Y, "mean"), res=("res", "mean")).round(3).T.to_string())
print("\n=== Yearly: 3 drivers vs others among policies with enough vehicles")
ok = t[t.VEH_MINUS_DRV >= 0]
print(ok.pivot_table(index="QUOTE_YEAR", columns="DRV", values=Y, aggfunc="mean").round(3).to_string())
print(ok.pivot_table(index="QUOTE_YEAR", columns="DRV", values="res", aggfunc="mean").round(3).to_string())
