"""SHAP-based explainability.

Note: V1-V28 are anonymised PCA components, so explanations name components
(e.g. "V14"), not real-world concepts like merchant or location.
For tree models SHAP values are in log-odds units (positive = pushes towards fraud).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from src import config as cfg


def get_explainer(model, background: pd.DataFrame):
    """TreeExplainer for tree models, LinearExplainer for logistic regression."""
    if isinstance(model, LogisticRegression):
        return shap.LinearExplainer(model, background)
    return shap.TreeExplainer(model)


def shap_values_fraud_class(explainer, X: pd.DataFrame) -> np.ndarray:
    """Return an (n_samples, n_features) array of SHAP values for the fraud class,
    handling the different output shapes across shap versions / model types."""
    sv = explainer.shap_values(X)
    if isinstance(sv, list):          # older shap: [class0, class1]
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # newer shap: (n, features, classes)
        sv = sv[:, :, 1]
    return sv


def explain_instance(explainer, x_row: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contributions for a single (preprocessed) transaction, largest first."""
    sv = shap_values_fraud_class(explainer, x_row)[0]
    out = pd.DataFrame({
        "feature": x_row.columns,
        "feature_value": x_row.iloc[0].to_numpy(),
        "shap_value": sv,
    })
    return out.reindex(out["shap_value"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def plot_local_explanation(contrib: pd.DataFrame, top_n: int = 10):
    """Horizontal bar chart of the top contributions. Red = towards fraud, blue = towards legitimate."""
    top = contrib.head(top_n).iloc[::-1]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in top["shap_value"]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([f"{f} = {v:.2f}" for f, v in zip(top["feature"], top["feature_value"])],
            top["shap_value"], color=colors)
    ax.axvline(0, c="black", lw=0.8)
    ax.set(xlabel="SHAP value (impact on fraud prediction)", title="Top feature contributions")
    fig.tight_layout()
    return fig


def _explanation_sample(X: pd.DataFrame, y: pd.Series, n_total: int = 2000, max_fraud: int = 300) -> pd.DataFrame:
    """All (up to max_fraud) fraud rows plus random legitimate rows."""
    fraud_idx = y[y == 1].index
    fraud_idx = fraud_idx[:max_fraud]
    legit_idx = y[y == 0].sample(min(n_total - len(fraud_idx), int((y == 0).sum())),
                                 random_state=cfg.RANDOM_STATE).index
    return X.loc[list(fraud_idx) + list(legit_idx)]


def generate_global_explanations(model, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Save SHAP summary (beeswarm) and bar plots plus a mean |SHAP| importance table."""
    sample = _explanation_sample(X_test, y_test)
    background = X_test.sample(min(200, len(X_test)), random_state=cfg.RANDOM_STATE)
    explainer = get_explainer(model, background)
    sv = shap_values_fraud_class(explainer, sample)

    plt.figure()
    shap.summary_plot(sv, sample, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(sv, sample, plot_type="bar", show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(cfg.FIGURES_DIR / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)}
                 ).sort_values("mean_abs_shap", ascending=False
                               ).to_csv(cfg.SHAP_IMPORTANCE_PATH, index=False)
