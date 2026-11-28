"""
prep.py  -  Data Preparation step of the MLOps pipeline.

Loads tourism.csv straight from the repository data folder, cleans it, splits it
into train / test sets and saves four CSV files in the current working
directory:  Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv

In GitHub Actions these four files are uploaded as a workflow artifact, so the
training job can download them without any external storage.

Cleaning decisions (each one is justified by the EDA section of the notebook):
  * drop 'Unnamed: 0' and 'CustomerID'  -> row identifiers, no predictive value
  * Gender        'Fe Male'     -> 'Female'   (typo)
  * Occupation    'Free Lancer' -> 'Freelancer' (spelling as in the data dictionary)
  * MaritalStatus 'Unmarried'   -> 'Single'   (data dictionary lists Single/Married/Divorced)
  * drop exact duplicate customer profiles (otherwise the same row could land in
    both train and test and inflate the test score)
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tourism.csv"
OUT_DIR = Path.cwd()          # artifacts are expected in the working directory
TARGET = "ProdTaken"
TEST_SIZE = 0.20
SEED = 42


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Remove identifier / index columns (ignore any that are absent).
    df = df.drop(columns=["Unnamed: 0", "CustomerID"], errors="ignore")

    # 2. Strip stray whitespace in text columns, then fix inconsistent labels.
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].str.strip()
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    df["Occupation"] = df["Occupation"].replace({"Free Lancer": "Freelancer"})
    df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

    # 3. Remove exact duplicate customer profiles.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplicate profiles removed : {before - len(df)}  ({before} -> {len(df)} rows)")
    return df


def main() -> None:
    print("=" * 60)
    print("DATA PREPARATION")
    print("=" * 60)
    raw = pd.read_csv(DATA_PATH)
    print(f"Loaded raw data from {DATA_PATH}  shape={raw.shape}")

    df = clean(raw)
    print(f"Missing values after cleaning : {int(df.isna().sum().sum())}")
    print(f"Columns kept ({df.shape[1]}): {list(df.columns)}")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Stratify so train and test keep the same buyer / non-buyer ratio (~19% buyers).
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    Xtrain.to_csv(OUT_DIR / "Xtrain.csv", index=False)
    Xtest.to_csv(OUT_DIR / "Xtest.csv", index=False)
    ytrain.to_csv(OUT_DIR / "ytrain.csv", index=False)
    ytest.to_csv(OUT_DIR / "ytest.csv", index=False)

    print("\nSaved: Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")
    print(f"  Xtrain {Xtrain.shape} | Xtest {Xtest.shape}")
    print(f"  Buyer rate  train: {ytrain.mean():.2%} | test: {ytest.mean():.2%}")
    print("\nData preparation completed successfully.")


if __name__ == "__main__":
    main()
