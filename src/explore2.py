"""Follow-ups from explore.py: POLICY_ID signal, vehicle-row mismatch, interaction probes, call-note themes."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

pd.set_option("display.width", 200, "display.max_columns", 100, "display.max_rows", 200)
ROOT = Path(__file__).resolve().parents[1] / "2026-travelers-umc"
TR, VA = (ROOT / f"2026-travelers-umc-{s}" / s for s in ("training", "validation"))
rd = lambda p: pd.read_csv(p, low_memory=False)
t = pd.concat([rd(TR / "policies_train.csv"),
               rd(VA / "policies_validate_features.csv").merge(rd(VA / "policies_validate_target.csv"), on="POLICY_ID")], ignore_index=True)
veh = pd.concat([rd(TR / "vehicles_train.csv"), rd(VA / "vehicles_validate.csv")])
drv = pd.concat([rd(TR / "drivers_train.csv"), rd(VA / "drivers_validate.csv")])
y = t.CONVERT_IND
t["id"] = t.POLICY_ID.str.extract(r"(\d+)")[0].astype(int)
t["dt"] = pd.to_datetime(t.QUOTE_DT)
t["lp"] = np.log(t.QUOTED_AMT)

print("### POLICY_ID: what does it encode?")
print(t.groupby(pd.qcut(t.id, 10)).agg(n=("id", "size"), rate=("CONVERT_IND", "mean"), yr=("dt", lambda s: s.dt.year.mean()),
                                       prem=("QUOTED_AMT", "median"), cat=("CAT_ZONE", "mean"), cred=("CREDIT_SCORE", "mean"), drv=("NUM_DRIVERS", "mean")).round(3).to_string())
print("id~year corr", round(np.corrcoef(t.id, t.dt.dt.year)[0, 1], 3))
print(t.groupby("STATE_CD").id.median().to_dict())
# permutation null for the AUC of the id
rng = np.random.default_rng(0)
null = [roc_auc_score(rng.permutation(y), t.id) for _ in range(200)]
print("id AUC", round(roc_auc_score(y, t.id), 4), "null sd", round(float(np.std(null)), 4))

print("\n### Vehicle rows vs TOTAL_NUM_VEH")
vc = t.POLICY_ID.map(veh.groupby("POLICY_ID").size())
print(pd.crosstab(t.TOTAL_NUM_VEH, vc).to_string())
print("rows - total:", (vc - t.TOTAL_NUM_VEH).describe().round(2).to_dict())
print(t.groupby(vc).CONVERT_IND.agg(["size", "mean"]).round(4).T.to_string())
print("ownership rows vs counts match:",
      (t.POLICY_ID.map(veh[veh.OWNERSHIP_TYPE == "owned"].groupby("POLICY_ID").size()).fillna(0) == t.NUM_OWNED_VEH).mean().round(3))

print("\n### Price by key rating vars")
print(t.groupby("NUM_DRIVERS").QUOTED_AMT.median().to_dict())
print(t.groupby("STATE_CD").QUOTED_AMT.median().to_dict())
print(t.groupby("COV_PKG_TYPE").QUOTED_AMT.median().to_dict())
print("corr log prem:", t[["lp", "CREDIT_SCORE", "CAT_ZONE", "NUM_DRIVERS", "TOTAL_NUM_VEH", "PRIOR_CLAIMS_CNT"]].corr().loc["lp"].round(3).to_dict())

print("\n### Interaction probes (conversion rate)")
t["pq"] = pd.qcut(t.QUOTED_AMT, 5, labels=False)
t["fu"] = pd.cut(t.DAYS_TO_FOLLOWUP, [0, 3, 7, 14, 30, 60], labels=["1-3", "4-7", "8-14", "15-30", "31+"])
for a, b in [("pq", "MULTI_QUOTE_IND"), ("pq", "QUOTE_CHANNEL"), ("MULTI_QUOTE_IND", "QUOTE_CHANNEL"), ("fu", "QUOTE_CHANNEL"),
             ("fu", "MULTI_QUOTE_IND"), ("pq", "DISCOUNT_IND"), ("pq", "CAT_ZONE"), ("pq", "COV_PKG_TYPE"), ("STATE_CD", "QUOTE_CHANNEL")]:
    print(t.pivot_table(index=a, columns=b, values="CONVERT_IND", aggfunc="mean", observed=True).round(3).to_string(), "\n")

print("### Call-note themes (train only)")
n = t[t.CALL_NOTE.notna()].copy()
why = n.CALL_NOTE.str.extract(r"Why quote: (.*?)\. Why not bound: (.*)$")
n["wq"], n["wn"] = why[0], why[1]
kw = {"price": r"\$|expensive|budget|cheaper|price|premium", "no_discount": r"discount", "bundle": r"bundl|home", "lien": r"lienholder",
      "other_drivers": r"other drivers", "deductible": r"deductible"}
for k, p in kw.items():
    m = n.wn.str.contains(p, case=False, regex=True, na=False)
    print(f"{k:14s} share {m.mean():.3f} conv with {n.CONVERT_IND[m].mean():.3f} without {n.CONVERT_IND[~m].mean():.3f}")
wq = n.wq.str.replace(r"Carrier_\d", "Carrier_X", regex=True)
print(wq.value_counts().head(25).to_string())
print(n.groupby(wq).CONVERT_IND.agg(["size", "mean"]).sort_values("mean").round(3).query("size>=100").to_string())
print("note missing vs feature:", t.groupby(t.CALL_NOTE.isna())[["QUOTED_AMT", "CREDIT_SCORE"]].median().to_dict())
m = n.wn.str.contains(r"\$", na=False)
amt = n.wn.str.extract(r"\$([\d,]+)")[0].str.replace(",", "").astype(float)
print("note $ equals QUOTED_AMT:", (amt[m] == n.QUOTED_AMT[m]).mean().round(3))
print(pd.crosstab(n.wn.str.contains("bundl|home", case=False), n.HOME_POLICY_IND, normalize="index").round(3).to_string())
print(pd.crosstab(n.wn.str.contains("discount", case=False), n.DISCOUNT_IND, normalize="index").round(3).to_string())
print(pd.crosstab(n.wn.str.contains("lienholder", case=False), n.NUM_LOANED_VEH > 0, normalize="index").round(3).to_string())
print(pd.crosstab(n.wn.str.contains("other drivers", case=False), n.NUM_DRIVERS > 1, normalize="index").round(3).to_string())
