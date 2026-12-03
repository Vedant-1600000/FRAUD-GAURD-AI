# FraudGuard AI: Architecture

## Data flow

```
creditcard.csv
   │ load_data → clean_data (drop duplicates / nulls)
   ▼
stratified train/test split (80/20)
   │
   ├─ train: engineer_features → fit StandardScaler (Hour, Amount_log) → SMOTE (inside CV pipeline)
   │         → RandomizedSearchCV (3-fold, PR-AUC) for each of 3 models → refit on full train
   │
   └─ test (never resampled): transform with train-fitted scaler → evaluate once
                │
                ▼
   select best model by CV PR-AUC → save model + preprocessor (joblib)
                │
      ┌─────────┼───────────┐
      ▼         ▼           ▼
   SHAP     risk scoring   reports (metrics CSV, figures, metadata JSON)
      └─────────┼───────────┘
                ▼
        Streamlit dashboard (app/app.py)
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Paths, schema, seeds, SMOTE ratio, decision and risk thresholds |
| `data_preprocessing.py` | Loading, cleaning, feature engineering, scaling, splitting |
| `train.py` | Tuning, training, comparison, artifact saving (CLI entry point) |
| `evaluate.py` | Metrics, PR/ROC curves, confusion matrices |
| `explain.py` | SHAP explainers, global plots, per-transaction contributions |
| `risk_scoring.py` | Probability → 0-100 score → Low/Medium/High |
| `predict.py` | Load artifacts and score raw transactions (used by the app) |
| `app/app.py` | Six-section dashboard |

## Key design decisions

- **Leakage prevention:** the scaler is fitted on training data only; SMOTE lives inside an `imblearn` pipeline, so it is applied only to training folds.
- **PR-AUC over accuracy:** with ~0.17% fraud, a model that always predicts "legitimate" is ~99.8% accurate.
- **Selection on CV, not test:** the held-out test set is only used for the final report.
- **Risk scores are uncalibrated:** resampling distorts probabilities; the dashboard exposes tier behaviour on the test set and lets thresholds be adjusted.
- **Anonymised features:** the dashboard offers sample / CSV inputs rather than pretending users can type PCA values.
