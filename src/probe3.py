"""Why does QUOTE_YEAR matter so much? Cross it with the strongest features."""
import numpy as np
import pandas as pd
import features as F

pd.set_option("display.width", 200, "display.max_columns", 60, "display.max_rows", 200)
t = F.load_split("train")
Y = F.TARGET
t["AGEB"] = pd.cut(t.DRV_AGE_MEAN, [15, 26, 31, 36, 41, 46, 52, 58, 100])
t["EDUB"] = pd.cut(t.DRV_EDU_SHARE, [-.01, 0, .34, .51, .99, 1], labels=["0", "<=1/3", "1/2", "2/3-", "1"])
t["CREDB"] = pd.qcut(t.CREDIT_SCORE, 5)
t["PREMB"] = pd.qcut(t.QUOTED_AMT, 5)
t["YEARQ"] = t.QUOTE_YEAR
for c in ["AGEB", "EDUB", "PRIOR_CARRIER_GRP", "CAT_ZONE", "STATE_CD", "COV_PKG_TYPE", "DISCOUNT_IND", "HOME_POLICY_IND", "QUOTE_CHANNEL", "MULTI_QUOTE_IND", "CREDB", "PREMB", "VEH_ROWS", "NUM_DRIVERS"]:
    print(c)
    print(t.pivot_table(index=c, columns="YEARQ", values=Y, aggfunc="mean", observed=True).round(3).to_string(), "\n")
print("n by carrier/year"); print(pd.crosstab(t.PRIOR_CARRIER_GRP, t.QUOTE_YEAR).to_string())

print("\nConditional peak: finer age by year")
t["AGE5"] = (t.DRV_AGE_MEAN // 5 * 5).clip(25, 70)
print(t.pivot_table(index="AGE5", columns="YEARQ", values=Y, aggfunc="mean", observed=True).round(3).to_string())
print(t.pivot_table(index="AGE5", columns="YEARQ", values=Y, aggfunc="size", observed=True).to_string())
