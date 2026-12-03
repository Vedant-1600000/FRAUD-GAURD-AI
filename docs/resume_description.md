# Resume description

> Replace the bracketed values with YOUR numbers from `reports/metrics_comparison.csv`. Do not use figures you have not produced.

**FraudGuard AI: Financial Fraud Detection and Risk Scoring System** | Python, scikit-learn, XGBoost, SHAP, Streamlit

- Built an end-to-end fraud detection pipeline on the ULB credit card dataset (~285K transactions, ~0.17% fraud), comparing Logistic Regression, Random Forest and XGBoost with SMOTE inside a cross-validated `imblearn` pipeline to prevent data leakage.
- Selected the final model by cross-validated PR-AUC rather than accuracy; achieved [PR-AUC X.XX, recall X.XX, precision X.XX] on a held-out test set.
- Integrated SHAP for global and per-transaction explanations, and designed a configurable 0-100 risk score with Low/Medium/High tiers, analysing tier behaviour and calibration limits.
- Delivered a six-section Streamlit dashboard with single-transaction prediction and CSV batch scoring, plus unit tests and documentation.

## Short version (one line)

Fraud detection system (XGBoost, SMOTE, SHAP, Streamlit) with explainable risk scoring; [PR-AUC X.XX] on held-out data.
