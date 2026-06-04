"""Recreate data/balanced_data.csv from the raw Sparkov fraud dataset.

The committed `data/balanced_data.csv` is already the output of this script, so you
do NOT need to run this to reproduce the analysis. It is included to document exactly
how the balanced 10,000-row sample was produced from the full dataset.

Raw data (not committed — ~150 MB):
    Kaggle: "Credit Card Transactions Fraud Detection Dataset" (kartik2112)
    https://www.kaggle.com/datasets/kartik2112/fraud-detection
    Download `fraudTest.csv` (555,719 rows) and place it next to this script,
    or pass its path as the first argument.

Balancing strategy:
    - Keep ALL 2,145 fraud transactions.
    - Randomly sample 7,855 non-fraud transactions (random_state=42).
    - Concatenate, shuffle (random_state=42), and add a `full_name` column.
    Result: 10,000 rows, ~21.5% fraud (vs ~0.39% in the raw data).

Usage:
    python make_balanced.py [path/to/fraudTest.csv]
"""
import sys
from pathlib import Path

import pandas as pd

SEED = 42
HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "fraudTest.csv"
OUT = HERE.parent / "data" / "balanced_data.csv"


def main():
    if not RAW.exists():
        sys.exit(f"Raw file not found: {RAW}\n"
                 f"Download fraudTest.csv from Kaggle (see this file's docstring).")

    df = pd.read_csv(RAW)
    df = df.drop(columns=["Unnamed: 0", "trans_date_trans_time"], errors="ignore")
    df["full_name"] = df["first"] + " " + df["last"]

    fraud = df[df["is_fraud"] == 1]
    non_fraud = df[df["is_fraud"] == 0].sample(n=7855, random_state=SEED)

    balanced = (pd.concat([fraud, non_fraud])
                  .sample(frac=1, random_state=SEED)
                  .reset_index(drop=True))

    OUT.parent.mkdir(exist_ok=True)
    balanced.to_csv(OUT, index=False)
    print(f"Wrote {OUT}  ({len(balanced)} rows, "
          f"{balanced['is_fraud'].mean():.1%} fraud)")


if __name__ == "__main__":
    main()
