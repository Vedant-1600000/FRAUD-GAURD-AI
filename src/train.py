"""Train, tune, compare and save the fraud models.

Usage:
    python -m src.train                      # full run on data/raw/creditcard.csv
    python -m src.train --tune-rows 40000 --n-iter 4   # faster run

Design notes
- SMOTE is applied inside an imblearn Pipeline, so it only ever touches training folds
  (during cross-validation) or the training set (final fit). The test set is never resampled.
- Hyperparameters are tuned with 3-fold stratified CV on a stratified subsample of the
  training set (for speed), scored by PR-AUC (average precision).
- The best model is chosen by CROSS-VALIDATED PR-AUC, not by test-set results and never by accuracy.
- The test set is used once, for the final report.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import imblearn
import joblib
import pandas as pd
import sklearn
import xgboost
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src import config as cfg
from src.data_preprocessing import prepare_data
from src.evaluate import compute_metrics, plot_confusion_matrix, plot_pr_curves, plot_roc_curves
from src.explain import generate_global_explanations


def build_candidates() -> dict:
    """name -> (estimator, hyperparameter search space; keys use the 'clf__' pipeline prefix)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=cfg.RANDOM_STATE),
            {"clf__C": [0.01, 0.1, 1, 10, 100]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_jobs=-1, random_state=cfg.RANDOM_STATE),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [8, 12, 16],
                "clf__min_samples_leaf": [1, 2, 5],
            },
        ),
        "XGBoost": (
            XGBClassifier(tree_method="hist", eval_metric="aucpr", n_jobs=-1,
                          random_state=cfg.RANDOM_STATE),
            {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [3, 5, 7],
                "clf__learning_rate": [0.03, 0.1, 0.2],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
            },
        ),
    }


def make_pipeline(estimator) -> ImbPipeline:
    return ImbPipeline([
        ("smote", SMOTE(sampling_strategy=cfg.SMOTE_RATIO, random_state=cfg.RANDOM_STATE)),
        ("clf", estimator),
    ])


def save_sample_transactions(raw_test: pd.DataFrame, n_fraud: int = 50, n_legit: int = 250) -> None:
    """A small real sample of held-out test transactions for the dashboard demo."""
    fraud = raw_test[raw_test[cfg.TARGET_COLUMN] == 1]
    legit = raw_test[raw_test[cfg.TARGET_COLUMN] == 0]
    sample = pd.concat([
        fraud.sample(min(n_fraud, len(fraud)), random_state=cfg.RANDOM_STATE),
        legit.sample(min(n_legit, len(legit)), random_state=cfg.RANDOM_STATE),
    ]).sample(frac=1, random_state=cfg.RANDOM_STATE).reset_index(drop=True)
    sample.to_csv(cfg.SAMPLE_TRANSACTIONS_PATH, index=False)


def main(args) -> None:
    for d in (cfg.MODELS_DIR, cfg.REPORTS_DIR, cfg.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading and preparing data ...")
    data = prepare_data(Path(args.data_path))
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    print("   ", data["info"])

    # Stratified subsample of the training set used ONLY for hyperparameter search.
    if len(X_train) > args.tune_rows:
        X_tune, _, y_tune, _ = train_test_split(
            X_train, y_train, train_size=args.tune_rows, stratify=y_train,
            random_state=cfg.RANDOM_STATE)
    else:
        X_tune, y_tune = X_train, y_train
    print(f"    Tuning on {len(X_tune):,} rows ({int(y_tune.sum())} fraud cases)")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.RANDOM_STATE)
    rows, curves, fitted = [], {}, {}

    print("2/5 Tuning and training models ...")
    for name, (estimator, space) in build_candidates().items():
        t0 = time.time()
        n_iter = min(args.n_iter, len(ParameterGrid(space)))
        search = RandomizedSearchCV(
            make_pipeline(estimator), space, n_iter=n_iter, scoring="average_precision",
            cv=cv, random_state=cfg.RANDOM_STATE, n_jobs=1, refit=False)
        search.fit(X_tune, y_tune)

        # Refit the best configuration on the FULL training set (SMOTE on train only).
        final = clone(make_pipeline(estimator)).set_params(**search.best_params_)
        final.fit(X_train, y_train)
        y_prob = final.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_prob)
        rows.append({
            "model": name,
            "cv_pr_auc": float(search.best_score_),
            **metrics,
            "best_params": json.dumps({k.replace("clf__", ""): v for k, v in search.best_params_.items()},
                                      default=str),
            "seconds": round(time.time() - t0, 1),
        })
        curves[name] = {"y_true": y_test.to_numpy(), "y_prob": y_prob}
        fitted[name] = final.named_steps["clf"]
        print(f"    {name:<20} CV PR-AUC={search.best_score_:.4f}  "
              f"test PR-AUC={metrics['pr_auc']:.4f}  recall={metrics['recall']:.3f}  "
              f"precision={metrics['precision']:.3f}  ({time.time() - t0:.0f}s)")

    results = pd.DataFrame(rows)
    best_name = results.sort_values("cv_pr_auc", ascending=False).iloc[0]["model"]
    print(f"3/5 Best model by cross-validated PR-AUC: {best_name}")

    print("4/5 Saving metrics, plots and model ...")
    results.to_csv(cfg.METRICS_PATH, index=False)
    plot_pr_curves(curves, cfg.FIGURES_DIR / "pr_curves.png")
    plot_roc_curves(curves, cfg.FIGURES_DIR / "roc_curves.png")
    for name, c in curves.items():
        slug = name.lower().replace(" ", "_")
        plot_confusion_matrix(c["y_true"], c["y_prob"], name, cfg.FIGURES_DIR / f"confusion_{slug}.png")

    best_model = fitted[best_name]
    joblib.dump(best_model, cfg.MODEL_PATH)
    joblib.dump(data["preprocessor"], cfg.PREPROCESSOR_PATH)
    pd.DataFrame({"y_true": curves[best_name]["y_true"], "y_prob": curves[best_name]["y_prob"]}
                 ).to_csv(cfg.TEST_PREDICTIONS_PATH, index=False)
    save_sample_transactions(data["raw_test"])

    print("5/5 Computing SHAP explanations ...")
    generate_global_explanations(best_model, X_test, y_test)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model": best_name,
        "selection_criterion": "highest cross-validated PR-AUC (average precision)",
        "dataset": data["info"],
        "settings": {
            "smote_ratio": cfg.SMOTE_RATIO, "test_size": cfg.TEST_SIZE,
            "random_state": cfg.RANDOM_STATE, "decision_threshold": cfg.DECISION_THRESHOLD,
            "tune_rows": args.tune_rows, "n_iter": args.n_iter,
            "risk_low_max": cfg.LOW_RISK_MAX, "risk_medium_max": cfg.MEDIUM_RISK_MAX,
        },
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "imbalanced-learn": imblearn.__version__},
    }
    cfg.METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print("\nDone. Results are in reports/metrics_comparison.csv and reports/figures/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FraudGuard AI models")
    parser.add_argument("--data-path", default=str(cfg.RAW_DATA_PATH))
    parser.add_argument("--tune-rows", type=int, default=80_000,
                        help="Max training rows used for the hyperparameter search")
    parser.add_argument("--n-iter", type=int, default=8,
                        help="Random-search candidates per model")
    main(parser.parse_args())
