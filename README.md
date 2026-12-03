# 🛡️ FraudGuard AI

**Intelligent Financial Fraud Detection and Risk Scoring System**

An end-to-end machine learning project that detects fraudulent credit card transactions, converts model
probabilities into a 0-100 risk score (Low / Medium / High), explains predictions with SHAP, and serves
everything through an interactive Streamlit dashboard.

> **Status of results:** this repository contains no pre-filled performance numbers. Every metric is
> produced by running the pipeline on the real dataset (see *Reproduce the results*). After your run,
> copy the numbers from `reports/metrics_comparison.csv` into the Results section below.

## Features

- Compares **Logistic Regression, Random Forest and XGBoost**
- Handles extreme class imbalance with **SMOTE** (applied to training data only, inside the CV pipeline)
- **Hyperparameter tuning** with stratified cross-validation, scored on **PR-AUC**
- Model selection by cross-validated PR-AUC (never accuracy, never the test set)
- Evaluation: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices
- **SHAP** global and per-transaction explanations
- **Risk scoring**: probability → 0-100 score → Low (0-30) / Medium (31-70) / High (71-100), with configurable thresholds
- **Streamlit dashboard**: Overview, Transaction Analysis, Fraud Prediction (sample / manual / CSV batch), Risk Scoring, Model Performance, Explainable AI
- Unit tests for preprocessing and risk scoring

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group / Worldline):
European cardholder transactions over two days in September 2013, ~284,807 rows, 31 columns.

| Column | Meaning |
|---|---|
| `Time` | Seconds elapsed since the first transaction |
| `V1`-`V28` | Anonymised PCA components (confidentiality) |
| `Amount` | Transaction amount |
| `Class` | Target: 0 = legitimate, 1 = fraud |

**Challenges:** extreme imbalance (~0.17% fraud), anonymised features (limits interpretability),
only two days of data, duplicate rows, and accuracy being a misleading metric.

The CSV is not committed (size). Download it and place it at `data/raw/creditcard.csv`.

## Project structure

```
FraudGuard-AI/
├── data/raw, data/processed   # dataset (git-ignored)
├── notebooks/                 # optional exploration notebooks
├── src/
│   ├── config.py              # paths, constants, risk thresholds
│   ├── data_preprocessing.py  # load, clean, feature engineering, split, scaling
│   ├── eda.py                 # EDA summary + figures
│   ├── train.py               # tuning, training, comparison, model saving
│   ├── evaluate.py            # metrics and plots
│   ├── explain.py             # SHAP utilities
│   ├── risk_scoring.py        # probability → score → tier
│   └── predict.py             # inference helpers
├── app/app.py                 # Streamlit dashboard
├── models/                    # saved model + preprocessor (generated)
├── reports/                   # metrics, figures, metadata (generated)
├── docs/                      # architecture + resume description
├── tests/
└── requirements.txt
```

## Reproduce the results

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

# place creditcard.csv in data/raw/
python -m src.eda                   # EDA figures
python -m src.train                 # tune, train, compare, evaluate, SHAP, save artifacts
pytest                              # unit tests
streamlit run app/app.py            # dashboard
```

For a quicker run: `python -m src.train --tune-rows 40000 --n-iter 4`.

## Methodology

1. **Cleaning:** remove duplicates and nulls.
2. **Features:** `Hour` (from `Time`), `Amount_log` = log(1 + Amount); `Hour` and `Amount_log` standardised (scaler fitted on training data only).
3. **Split:** stratified 80/20 train/test.
4. **Imbalance:** SMOTE raises the fraud class to 10% of the legitimate class, inside an `imblearn` pipeline so it never touches validation folds or the test set.
5. **Tuning:** randomised search, 3-fold stratified CV, scoring = average precision (PR-AUC), on a stratified subsample of the training set for speed; best configuration refit on the full training set.
6. **Selection:** highest cross-validated PR-AUC. The test set is used once for the final report.
7. **Explainability:** SHAP (`TreeExplainer` / `LinearExplainer`).
8. **Risk scoring:** `score = round(100 × P(fraud))`, tiers by configurable thresholds in `src/config.py`.

## Results

_Fill in from `reports/metrics_comparison.csv` after running the pipeline._

| Model | CV PR-AUC | Test PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | | | | | | |
| Random Forest | | | | | | |
| XGBoost | | | | | | |

Add screenshots from `reports/figures/` (PR curves, SHAP summary) and the dashboard here.

## Limitations (please read)

- **Risk thresholds are configurable, not validated.** Models trained with SMOTE output probabilities that are not calibrated to real fraud rates. Check the *Risk Scoring* page to see how tiers behave, and validate/calibrate thresholds on representative data before any real-world use.
- **Anonymised features:** SHAP identifies components like `V14`, not real-world concepts.
- **Two days of 2013 European card data:** results will not generalise to other times, regions or fraud patterns without retraining.
- The dashboard's manual entry defaults `V1`-`V28` to 0 because they cannot be meaningfully typed by hand; use the sample or CSV options for realistic inputs.
- Tuned on a subsample of the training data; the final model is refit on all training data.

## Tech stack

Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · XGBoost · imbalanced-learn · SHAP · Streamlit · Joblib · Git
