"""Driver-table drill-down: is the age effect about the policyholder, the household, or a row position?"""
import numpy as np
import pandas as pd
import features as F

pd.set_option("display.width", 200, "display.max_columns", 60, "display.max_rows", 200)
folder, pf, df, vf = F.SPLITS["train"]
p = pd.read_csv(folder / pf, low_memory=False)
d = pd.read_csv(folder / df, low_memory=False)
v = pd.read_csv(folder / vf, low_memory=False)
d = d.merge(p[["POLICY_ID", F.TARGET, "NUM_DRIVERS", "CREDIT_SCORE", "QUOTED_AMT"]], on="POLICY_ID")
d.loc[d.DRIVER_AGE > 100, "DRIVER_AGE"] = np.nan
d["ROW"] = d.groupby("POLICY_ID").cumcount()
print("age by row position:\n", d.groupby(["NUM_DRIVERS", "ROW"]).DRIVER_AGE.median().unstack().round(1).to_string())
print("\nliving status by age band:\n", pd.crosstab(pd.cut(d.DRIVER_AGE, [15, 20, 25, 35, 50, 65, 100]), d.LIVING_STATUS, normalize="index").round(3).to_string())
print("\nmarital by age band:\n", pd.crosstab(pd.cut(d.DRIVER_AGE, [15, 20, 25, 35, 50, 65, 100]), d.MARITAL_STATUS, normalize="index").round(3).to_string())
print("\nage hist (5y):", d.groupby(pd.cut(d.DRIVER_AGE, range(15, 105, 5))).size().to_dict())

agebins = pd.cut(d.DRIVER_AGE, [15, 18, 22, 28, 34, 40, 46, 52, 58, 64, 70, 100])
print("\nconversion by row-0 driver age:")
f = d[d.ROW == 0]
print(f.groupby(pd.cut(f.DRIVER_AGE, [15, 18, 22, 28, 34, 40, 46, 52, 58, 64, 70, 100]), observed=True)[F.TARGET].agg(n="size", rate="mean").round(3).T.to_string())

for name, agg in [("oldest", "max"), ("youngest", "min"), ("mean", "mean")]:
    a = d.groupby("POLICY_ID").DRIVER_AGE.agg(agg).rename("A").to_frame().join(p.set_index("POLICY_ID")[[F.TARGET, "NUM_DRIVERS"]])
    a["B"] = pd.cut(a.A, [15, 22, 30, 36, 42, 48, 54, 60, 70, 100])
    a["N"] = a.NUM_DRIVERS.clip(upper=4)
    print(f"\nconversion by {name} driver age x NUM_DRIVERS")
    print(a.pivot_table(index="B", columns="N", values=F.TARGET, aggfunc="mean", observed=True).round(3).to_string())

adults = d[d.LIVING_STATUS != "dependent"]
print("\nadult count per policy vs rate:")
print(adults.groupby("POLICY_ID").size().rename("adults").to_frame().join(p.set_index("POLICY_ID")[F.TARGET]).groupby("adults")[F.TARGET].agg(["size", "mean"]).round(3).T.to_string())

print("\nedu among adult/any:")
e = d.groupby("POLICY_ID").agg(edu_sum=("HIGH_EDU_IND", "sum"), edu_max=("HIGH_EDU_IND", "max"), n=("ROW", "size"), y=(F.TARGET, "first"))
print(e.pivot_table(index="n", columns="edu_sum", values="y", aggfunc="mean").round(3).to_string())
print(e.pivot_table(index="n", columns="edu_sum", values="y", aggfunc="size").to_string())

print("\nsingle-driver policies: conversion by age x edu")
s = d[d.NUM_DRIVERS == 1]
print(s.pivot_table(index=pd.cut(s.DRIVER_AGE, [15, 25, 35, 45, 55, 65, 100]), columns="HIGH_EDU_IND", values=F.TARGET, aggfunc="mean", observed=True).round(3).to_string())
print(s.groupby("MARITAL_STATUS")[F.TARGET].agg(["size", "mean"]).round(3).T.to_string())
print(s.groupby("LIVING_STATUS")[F.TARGET].agg(["size", "mean"]).round(3).T.to_string())
print(s.groupby("GENDER")[F.TARGET].agg(["size", "mean"]).round(3).T.to_string())
print(s.groupby("TELEMATICS_OPT_IN")[F.TARGET].agg(["size", "mean"]).round(3).T.to_string())
for c in ["SAFETY_RATING", "COMMUTE_MILES_DAILY", "ACCIDENT_FREE_YRS"]:
    print(c, s.groupby(pd.qcut(s[c], 6, duplicates="drop"), observed=True)[F.TARGET].mean().round(3).to_dict())

print("\nvehicles: conversion by CAR_NO=1 age/mileage")
v = v.merge(p[["POLICY_ID", F.TARGET]], on="POLICY_ID")
v1 = v[v.CAR_NO == 1]
print("veh age", v1.groupby("VEHICLE_AGE")[F.TARGET].agg(["size", "mean"]).round(3).T.to_string())
print("miles", v1.groupby(pd.qcut(v1.ANNUAL_MILEAGE, 6, duplicates="drop"), observed=True)[F.TARGET].mean().round(3).to_dict())
print("own", v1.groupby("OWNERSHIP_TYPE")[F.TARGET].agg(["size", "mean"]).round(3).T.to_string())
print("antitheft", v.groupby("POLICY_ID").ANTI_THEFT_IND.max().to_frame().join(p.set_index("POLICY_ID")[F.TARGET]).groupby("ANTI_THEFT_IND")[F.TARGET].mean().round(3).to_dict())
print("garage", v.groupby("POLICY_ID").GARAGE_IND.max().to_frame().join(p.set_index("POLICY_ID")[F.TARGET]).groupby("GARAGE_IND")[F.TARGET].mean().round(3).to_dict())
