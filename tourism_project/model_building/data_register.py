"""
data_register.py  -  Data Registration step of the MLOps pipeline.

What it does
------------
1. Finds tourism.csv in the repository's data folder (tourism_project/data).
2. Validates the file: every column from the data dictionary must be present,
   the target must be binary, and CustomerID must be unique.
3. Prints a short summary (shape, dtypes, missing values, target balance, a
   SHA-256 fingerprint of the file) so every pipeline run leaves an audit trail.

The script exits with a non-zero status when a hard check fails. That stops the
GitHub Actions job, so a broken dataset can never reach training.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

# <repo>/tourism_project/model_building/data_register.py  ->  <repo>/tourism_project/data
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tourism.csv"

# The 20 columns documented in the project's data dictionary.
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def main() -> int:
    print("=" * 60)
    print("DATA REGISTRATION & VALIDATION")
    print("=" * 60)

    if not DATA_PATH.exists():
        print(f"[FAIL] Dataset not found at: {DATA_PATH}")
        return 1

    df = pd.read_csv(DATA_PATH)
    print(f"[OK]   Loaded {DATA_PATH.name}")
    errors = []

    # --- Check 1: expected columns -------------------------------------
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing_cols:
        errors.append(f"Missing expected columns: {missing_cols}")
    else:
        print(f"[OK]   All {len(EXPECTED_COLUMNS)} expected columns are present")
    if extra_cols:
        print(f"[INFO] Extra column(s) not in the data dictionary: {extra_cols} "
              "(handled during data preparation)")

    # --- Check 2: not empty, target is binary, IDs are unique -----------
    if df.empty:
        errors.append("The dataset has no rows")
    if "ProdTaken" in df.columns:
        values = set(df["ProdTaken"].dropna().unique())
        if not values.issubset({0, 1}):
            errors.append(f"ProdTaken must be 0/1 but contains {sorted(values)}")
        else:
            print("[OK]   Target ProdTaken is binary (0/1)")
    if "CustomerID" in df.columns:
        if df["CustomerID"].is_unique:
            print("[OK]   CustomerID is unique")
        else:
            errors.append("CustomerID contains duplicate values")

    # --- Summary ---------------------------------------------------------
    print("\n--- DATASET SUMMARY ---")
    print(f"Rows x Columns : {df.shape[0]} x {df.shape[1]}")
    print(f"Missing values : {int(df.isna().sum().sum())}")
    print(f"Duplicate rows : {int(df.duplicated().sum())}")
    if "ProdTaken" in df.columns:
        share = df["ProdTaken"].value_counts(normalize=True).mul(100).round(2)
        print(f"Target balance : {share.to_dict()}  (% of customers, 0 = no, 1 = yes)")
    print("\nColumn data types:")
    print(df.dtypes.astype(str).to_string())
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    print(f"\nSHA-256 fingerprint: {digest}")

    if errors:
        print("\n[FAIL] Validation failed:")
        for e in errors:
            print("   -", e)
        return 1
    print("\n[PASS] Dataset registered and validated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
