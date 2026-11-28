# Visit with Us - Wellness Tourism Package Predictor

An end-to-end MLOps project that predicts whether a customer will buy the new **Wellness Tourism Package**, so the sales team can contact the most promising customers first.

## What is inside

```
.
├── .github/workflows/pipeline.yml     # CI/CD: runs the whole ML workflow on every push to main
└── tourism_project/
    ├── data/tourism.csv               # raw dataset (registered + validated by the pipeline)
    ├── model_building/
    │   ├── data_register.py           # validates the dataset, prints a summary
    │   ├── prep.py                    # cleans data, splits train/test
    │   └── train.py                   # tunes 5 models, tracks with MLflow, saves the best one
    ├── deployment/
    │   ├── app.py                     # Streamlit front-end
    │   ├── requirements.txt           # dependencies for the Streamlit app
    │   └── best_tourism_model_v1.joblib   # trained model (committed by the workflow)
    └── requirements.txt               # dependencies for the pipeline
```

## How the pipeline works

1. **register-dataset** - checks the expected columns and prints a data summary.
2. **data-prep** - removes identifier columns and duplicate customer profiles, fixes inconsistent labels, makes a stratified 80/20 split and publishes the splits as a workflow artifact.
3. **model-training** - tunes Decision Tree, Bagging, Random Forest, AdaBoost and Gradient Boosting with cross-validated grid search, logs every trial to MLflow, selects the best model by cross-validated F1 and commits it to `tourism_project/deployment/`.

The app is deployed on **Streamlit Community Cloud** from `tourism_project/deployment/app.py`.

## Run it yourself

Open the Actions tab and choose **Run workflow**, or push any change to `main`.
