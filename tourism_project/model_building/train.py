"""
train.py  -  Model Building with Experiment Tracking.

Steps
-----
1. Load the train / test splits produced by prep.py (workflow artifact).
2. Build a preprocessing + model pipeline for several tree-based classifiers
   (Decision Tree, Bagging, Random Forest, AdaBoost, Gradient Boosting).
3. Tune every model with GridSearchCV (5-fold stratified CV, scored on F1).
4. Log every tuned parameter combination, its CV score, and the final
   train / test metrics of each model to MLflow.
5. Pick the best model using the CROSS-VALIDATION score only (the test set is
   never used for choosing, so it stays an honest estimate).
6. Save the best pipeline to tourism_project/deployment/ so the workflow can
   commit it to the repository and the Streamlit app can load it.

Why F1?  Only ~19% of customers buy the package, so plain accuracy would reward
a model that simply says "no" to everyone. F1 balances precision (don't waste
calls on non-buyers) and recall (don't miss real buyers).
"""
import os
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "tourism_project" / "deployment" / "best_tourism_model_v1.joblib"
EXPERIMENT_NAME = "Tourism-Wellness-Package-Prediction"

CATEGORICAL = ["TypeofContact", "Occupation", "Gender", "ProductPitched",
               "MaritalStatus", "Designation"]
NUMERIC = ["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
           "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
           "Passport", "PitchSatisfactionScore", "OwnCar",
           "NumberOfChildrenVisiting", "MonthlyIncome"]


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def find_split(name: str) -> Path:
    """Splits live in the working directory (downloaded workflow artifact)."""
    for folder in (Path.cwd(), REPO_ROOT):
        if (folder / name).exists():
            return folder / name
    sys.exit(f"ERROR: {name} not found. Run prep.py first (or download the "
             "'data-splits' artifact).")


def load_data():
    Xtrain = pd.read_csv(find_split("Xtrain.csv"))
    Xtest = pd.read_csv(find_split("Xtest.csv"))
    ytrain = pd.read_csv(find_split("ytrain.csv"))["ProdTaken"]
    ytest = pd.read_csv(find_split("ytest.csv"))["ProdTaken"]
    return Xtrain, Xtest, ytrain, ytest


# --------------------------------------------------------------------------
# 2. Models and hyper-parameter grids (kept small so the pipeline stays fast)
# --------------------------------------------------------------------------
def build_candidates():
    return {
        "DecisionTree": (
            DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
            {"max_depth": [4, 6, 8, None], "min_samples_leaf": [1, 5, 10]},
        ),
        "Bagging": (
            BaggingClassifier(random_state=SEED),
            {"n_estimators": [50, 100], "max_samples": [0.8, 1.0]},
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=SEED, class_weight="balanced"),
            {"n_estimators": [100, 200], "max_depth": [10, 20, None],
             "min_samples_leaf": [1, 2]},
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=SEED),
            {"n_estimators": [100, 200], "learning_rate": [0.5, 1.0]},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
             "max_depth": [3, 5]},
        ),
    }


def make_pipeline(estimator) -> Pipeline:
    """One-hot encode categories, impute gaps; trees need no scaling."""
    preprocess = ColumnTransformer([
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
        ("num", SimpleImputer(strategy="median"), NUMERIC),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


# --------------------------------------------------------------------------
# 3. MLflow helpers
# --------------------------------------------------------------------------
def setup_mlflow() -> str:
    """Use the MLflow server if one is running, else a local ./mlruns folder."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    if uri.startswith("http"):
        reachable = False
        for _ in range(6):                       # server may still be booting
            try:
                urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=3)
                reachable = True
                break
            except Exception:
                time.sleep(2)
        if not reachable:
            print(f"MLflow server at {uri} not reachable -> using local file store")
            uri = f"file:{(Path.cwd() / 'mlruns').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"MLflow tracking URI : {uri}")
    print(f"MLflow experiment   : {EXPERIMENT_NAME}")
    return uri


def evaluate(model, X, y, prefix: str) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        f"{prefix}_accuracy": accuracy_score(y, pred),
        f"{prefix}_precision": precision_score(y, pred, zero_division=0),
        f"{prefix}_recall": recall_score(y, pred),
        f"{prefix}_f1": f1_score(y, pred),
        f"{prefix}_roc_auc": roc_auc_score(y, proba),
    }


def clean_params(params: dict) -> dict:
    """MLflow stores params as text; drop the 'model__' pipeline prefix."""
    return {k.replace("model__", ""): str(v) for k, v in params.items()}


# --------------------------------------------------------------------------
# 4. Main
# --------------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("MODEL BUILDING WITH EXPERIMENT TRACKING")
    print("=" * 60)
    Xtrain, Xtest, ytrain, ytest = load_data()
    print(f"Train: {Xtrain.shape}  Test: {Xtest.shape}  "
          f"Buyer rate train/test: {ytrain.mean():.2%} / {ytest.mean():.2%}")

    setup_mlflow()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    summary, fitted = [], {}

    with mlflow.start_run(run_name="tourism_model_selection"):
        mlflow.set_tag("task", "binary classification - Wellness package purchase")
        mlflow.log_params({"cv_folds": 5, "cv_scoring": "f1", "random_state": SEED,
                           "n_train_rows": len(Xtrain), "n_test_rows": len(Xtest)})

        for name, (estimator, grid) in build_candidates().items():
            print(f"\n--- Tuning {name} ---")
            search = GridSearchCV(
                make_pipeline(estimator),
                {f"model__{k}": v for k, v in grid.items()},
                scoring="f1", cv=cv, n_jobs=-1, refit=True,
            )
            search.fit(Xtrain, ytrain)
            best = search.best_estimator_

            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tag("algorithm", name)

                # Log EVERY parameter combination that was tried, with its CV score.
                results = search.cv_results_
                for i, params in enumerate(results["params"]):
                    with mlflow.start_run(run_name=f"{name}_trial_{i + 1}", nested=True):
                        mlflow.log_params(clean_params(params))
                        mlflow.log_metric("cv_mean_f1", float(results["mean_test_score"][i]))
                        mlflow.log_metric("cv_std_f1", float(results["std_test_score"][i]))

                # Log the winning parameters and the final train / test metrics.
                mlflow.log_params({f"best_{k}": v for k, v in
                                   clean_params(search.best_params_).items()})
                metrics = {"cv_best_f1": float(search.best_score_)}
                metrics.update(evaluate(best, Xtrain, ytrain, "train"))
                metrics.update(evaluate(best, Xtest, ytest, "test"))
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

            fitted[name] = best
            summary.append({"model": name, "trials": len(results["params"]),
                            "best_params": clean_params(search.best_params_), **metrics})
            print("best params : " + str({k.replace("model__", ""): v for k, v in search.best_params_.items()}))
            print(f"CV F1 {metrics['cv_best_f1']:.3f} | test F1 {metrics['test_f1']:.3f} "
                  f"| test recall {metrics['test_recall']:.3f} "
                  f"| test precision {metrics['test_precision']:.3f}")

        # ---- pick the winner on CV score only (no test-set peeking) -------
        table = pd.DataFrame(summary).sort_values("cv_best_f1", ascending=False)
        best_name = table.iloc[0]["model"]
        best_model = fitted[best_name]

        print("\n" + "=" * 60)
        print("MODEL COMPARISON (sorted by cross-validated F1)")
        print("=" * 60)
        show = ["model", "cv_best_f1", "train_f1", "test_accuracy", "test_precision",
                "test_recall", "test_f1", "test_roc_auc"]
        print(table[show].round(3).to_string(index=False))
        table.drop(columns=["best_params"]).round(4).to_csv("model_comparison.csv", index=False)

        mlflow.set_tag("best_model", best_name)
        mlflow.log_param("best_model", best_name)
        mlflow.log_metrics({"best_model_test_f1": float(table.iloc[0]["test_f1"]),
                            "best_model_test_recall": float(table.iloc[0]["test_recall"]),
                            "best_model_test_roc_auc": float(table.iloc[0]["test_roc_auc"])})

        print(f"\nBEST MODEL : {best_name}")
        print("\nClassification report on the held-out TEST set:")
        print(classification_report(ytest, best_model.predict(Xtest),
                                    target_names=["No purchase", "Purchase"]))

        # Top drivers, when the model exposes feature importances.
        estimator = best_model.named_steps["model"]
        if hasattr(estimator, "feature_importances_"):
            names = best_model.named_steps["preprocess"].get_feature_names_out()
            top = (pd.Series(estimator.feature_importances_, index=names)
                   .sort_values(ascending=False).head(10))
            print("Top 10 features:")
            print(top.round(4).to_string())

        # ---- save for deployment -----------------------------------------
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, MODEL_PATH, compress=3)
        size_mb = MODEL_PATH.stat().st_size / 1e6
        print(f"\nSaved best model -> {MODEL_PATH.relative_to(REPO_ROOT)} ({size_mb:.1f} MB)")
        try:
            mlflow.log_artifact(str(MODEL_PATH), artifact_path="best_model")
        except Exception as exc:                 # tracking-server issue must not fail the build
            print(f"[warning] model file was saved but could not be logged to MLflow: {exc}")

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
