"""Quick structural look at every raw file."""
import pandas as pd
from pathlib import Path

pd.set_option("display.width", 220, "display.max_columns", 200, "display.max_rows", 300, "display.max_colwidth", 60)
ROOT = Path(__file__).resolve().parents[1] / "2026-travelers-umc"

for p in sorted(ROOT.rglob("*.csv")):
    df = pd.read_csv(p, low_memory=False)
    print("=" * 110)
    print(p.name, df.shape)
    if "train" in p.name or p.name == "policies_validate_target.csv" or p.name == "sample_submission.csv":
        info = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "nunique": df.nunique(),
            "null%": (df.isna().mean() * 100).round(2),
            "example": df.iloc[0].astype(str).str[:50],
        })
        print(info)
    else:
        print(list(df.columns))
