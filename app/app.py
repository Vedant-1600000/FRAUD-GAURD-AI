"""FraudGuard AI - Streamlit dashboard.

Run from the project root:  streamlit run app/app.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src import config as cfg
from src.data_preprocessing import engineer_features
from src.explain import explain_instance, get_explainer, plot_local_explanation
from src.predict import artifacts_exist, load_artifacts, predict_dataframe, to_model_features
from src.risk_scoring import probability_to_score, score_to_tier

st.set_page_config(page_title="FraudGuard AI", page_icon="🛡️", layout="wide")

TIER_COLORS = {"Low": "🟢", "Medium": "🟠", "High": "🔴"}
DISCLAIMER = ("Risk tiers use configurable thresholds. Models trained with resampling output probabilities "
              "that are not calibrated to real-world fraud rates, so thresholds must be validated on "
              "representative data before any real-world use.")


# ---------- cached loaders ----------
@st.cache_resource
def get_artifacts():
    return load_artifacts()


@st.cache_data
def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def read_metadata() -> dict:
    return json.loads(cfg.METADATA_PATH.read_text()) if cfg.METADATA_PATH.exists() else {}


@st.cache_resource
def get_app_explainer():
    model, pre = get_artifacts()
    sample = read_csv(str(cfg.SAMPLE_TRANSACTIONS_PATH))
    background = to_model_features(sample.drop(columns=[cfg.TARGET_COLUMN], errors="ignore"), pre)
    return get_explainer(model, background)


def show_figure(name: str, caption: str = ""):
    path = cfg.FIGURES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.info(f"`{name}` not found. Run the training/EDA scripts to generate it.")


def risk_banner(prob: float, low_max: int = cfg.LOW_RISK_MAX, medium_max: int = cfg.MEDIUM_RISK_MAX):
    score = int(probability_to_score(prob))
    tier = str(score_to_tier(score, low_max, medium_max))
    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud probability", f"{prob:.2%}")
    c2.metric("Risk score (0-100)", score)
    c3.metric("Risk tier", f"{TIER_COLORS[tier]} {tier}")
    st.progress(score / 100)


# ---------- pages ----------
def page_overview():
    st.title("🛡️ FraudGuard AI")
    st.caption("Intelligent Financial Fraud Detection and Risk Scoring System")
    meta = read_metadata()
    if not meta:
        st.warning("No training metadata found. Run `python -m src.train` to generate it.")
        return
    d = meta["dataset"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions (after cleaning)", f"{d['rows_clean']:,}")
    c2.metric("Fraud cases", f"{d['fraud_count']:,}")
    c3.metric("Fraud rate", f"{d['fraud_rate']:.3%}")
    c4.metric("Duplicates removed", f"{d['duplicates_removed']:,}")
    st.subheader("Selected model")
    st.write(f"**{meta['best_model']}**, chosen by {meta['selection_criterion']}.")
    if cfg.METRICS_PATH.exists():
        m = read_csv(str(cfg.METRICS_PATH))
        row = m[m["model"] == meta["best_model"]].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("PR-AUC (test)", f"{row['pr_auc']:.3f}")
        c2.metric("ROC-AUC (test)", f"{row['roc_auc']:.3f}")
        c3.metric("Recall (test)", f"{row['recall']:.3f}")
        c4.metric("Precision (test)", f"{row['precision']:.3f}")
    show_figure("class_distribution.png", "Extreme class imbalance is the central challenge.")
    st.caption("Dataset: ULB / Worldline Credit Card Fraud Detection (European cardholders, Sept 2013). "
               "Features V1-V28 are anonymised PCA components.")


def page_analysis():
    st.header("Transaction Analysis")
    st.write("Explore a labelled sample of held-out test transactions, or upload your own CSV "
             "(must contain `Time`, `V1`-`V28`, `Amount`; an optional `Class` column enables the class comparison).")
    up = st.file_uploader("Upload CSV (optional)", type="csv", key="analysis_upload")
    if up is not None:
        df = pd.read_csv(up)
        source = "uploaded file"
    elif cfg.SAMPLE_TRANSACTIONS_PATH.exists():
        df = read_csv(str(cfg.SAMPLE_TRANSACTIONS_PATH))
        source = "held-out test sample (all fraud cases over-represented for demo purposes)"
    else:
        st.warning("No sample available. Run `python -m src.train` first.")
        return
    st.caption(f"Showing: {source}, {len(df):,} rows")
    missing = [c for c in cfg.RAW_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        return

    feats = engineer_features(df)
    plot_df = pd.DataFrame({"Hour": feats["Hour"], "Amount": df["Amount"]})
    has_label = cfg.TARGET_COLUMN in df.columns
    if has_label:
        plot_df["Class"] = df[cfg.TARGET_COLUMN].map({0: "Legitimate", 1: "Fraud"})
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Amount distribution")
        st.bar_chart(np.histogram(np.log1p(df["Amount"]), bins=30)[0])
        st.caption("Histogram of log(1 + Amount)")
    with c2:
        st.subheader("Transactions by hour")
        st.bar_chart(plot_df["Hour"].value_counts().sort_index())
    if has_label:
        st.subheader("Summary by class")
        st.dataframe(plot_df.groupby("Class")["Amount"].describe())
    st.subheader("Data preview")
    st.dataframe(df.head(50))


def page_prediction():
    st.header("Fraud Prediction")
    if not artifacts_exist():
        st.error("Model not found. Run `python -m src.train` first.")
        return
    model, pre = get_artifacts()
    tab1, tab2, tab3 = st.tabs(["Sample transaction", "Manual entry", "Batch CSV"])

    with tab1:
        st.write("Pick a real transaction from the held-out test sample.")
        sample = read_csv(str(cfg.SAMPLE_TRANSACTIONS_PATH))
        idx = st.selectbox("Transaction", sample.index,
                           format_func=lambda i: f"#{i} | amount {sample.loc[i, 'Amount']:.2f}")
        row = sample.loc[[idx]]
        res = predict_dataframe(row.drop(columns=[cfg.TARGET_COLUMN]), model, pre)
        risk_banner(float(res.loc[0, "fraud_probability"]))
        actual = int(row[cfg.TARGET_COLUMN].iloc[0])
        st.write(f"Actual label in the dataset: **{'Fraud' if actual else 'Legitimate'}**")

    with tab2:
        st.write("`V1`-`V28` are anonymised PCA components, so they cannot be meaningfully typed in by hand. "
                 "Enter `Time` and `Amount`; the other features default to 0 (the PCA mean). "
                 "Expand the section below to set them yourself.")
        c1, c2 = st.columns(2)
        time_val = c1.number_input("Time (seconds since first transaction)", min_value=0.0, value=40000.0)
        amount = c2.number_input("Amount", min_value=0.0, value=50.0)
        vals = {}
        with st.expander("Advanced: V1-V28"):
            cols = st.columns(4)
            for i, v in enumerate(cfg.V_COLUMNS):
                vals[v] = cols[i % 4].number_input(v, value=0.0, format="%.4f", key=f"man_{v}")
        if st.button("Predict", type="primary"):
            manual = pd.DataFrame([{"Time": time_val, **{v: vals.get(v, 0.0) for v in cfg.V_COLUMNS},
                                    "Amount": amount}])
            res = predict_dataframe(manual, model, pre)
            risk_banner(float(res.loc[0, "fraud_probability"]))

    with tab3:
        st.write("Upload a CSV with columns `Time`, `V1`-`V28`, `Amount`.")
        if cfg.SAMPLE_TRANSACTIONS_PATH.exists():
            template = read_csv(str(cfg.SAMPLE_TRANSACTIONS_PATH)).drop(columns=[cfg.TARGET_COLUMN]).head(20)
            st.download_button("Download example CSV", template.to_csv(index=False), "example_transactions.csv")
        up = st.file_uploader("Upload transactions", type="csv", key="batch_upload")
        if up is not None:
            df = pd.read_csv(up)
            try:
                out = predict_dataframe(df, model, pre)
            except ValueError as e:
                st.error(str(e))
            else:
                st.success(f"Scored {len(out):,} transactions.")
                st.bar_chart(out["risk_tier"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0))
                st.dataframe(out.sort_values("risk_score", ascending=False))
                st.download_button("Download results", out.to_csv(index=False), "fraudguard_results.csv")


def page_risk():
    st.header("Risk Scoring")
    st.write("The model's fraud probability is converted into a 0-100 score and a tier.")
    c1, c2 = st.columns(2)
    low_max = c1.slider("Low risk up to score", 0, 98, cfg.LOW_RISK_MAX)
    medium_max = c2.slider("Medium risk up to score", low_max + 1, 99, max(cfg.MEDIUM_RISK_MAX, low_max + 1))
    st.info(DISCLAIMER)
    if not cfg.TEST_PREDICTIONS_PATH.exists():
        st.warning("Run `python -m src.train` first.")
        return
    preds = read_csv(str(cfg.TEST_PREDICTIONS_PATH))
    preds["risk_score"] = probability_to_score(preds["y_prob"])
    preds["risk_tier"] = score_to_tier(preds["risk_score"], low_max, medium_max)
    summary = (preds.groupby("risk_tier")
               .agg(transactions=("y_true", "size"), fraud_cases=("y_true", "sum"))
               .reindex(["Low", "Medium", "High"]).fillna(0).astype(int))
    summary["observed_fraud_rate"] = (summary["fraud_cases"] / summary["transactions"].replace(0, np.nan))
    st.subheader("How the tiers behave on the held-out test set")
    st.dataframe(summary.style.format({"observed_fraud_rate": "{:.2%}"}))
    st.subheader("Risk score distribution (test set)")
    st.bar_chart(np.histogram(preds["risk_score"], bins=20, range=(0, 100))[0])


def page_performance():
    st.header("Model Performance")
    if not cfg.METRICS_PATH.exists():
        st.warning("Run `python -m src.train` first.")
        return
    m = read_csv(str(cfg.METRICS_PATH))
    meta = read_metadata()
    st.write(f"Selected model: **{meta.get('best_model', 'n/a')}** (by {meta.get('selection_criterion', '')}). "
             "Accuracy is shown for completeness but is misleading on imbalanced data.")
    cols = ["model", "cv_pr_auc", "pr_auc", "roc_auc", "precision", "recall", "f1", "accuracy"]
    st.dataframe(m[cols].round(4))
    c1, c2 = st.columns(2)
    with c1:
        show_figure("pr_curves.png")
    with c2:
        show_figure("roc_curves.png")
    st.subheader("Confusion matrices")
    c1, c2, c3 = st.columns(3)
    for col, name in zip((c1, c2, c3), ("logistic_regression", "random_forest", "xgboost")):
        with col:
            show_figure(f"confusion_{name}.png")


def page_explain():
    st.header("Explainable AI (SHAP)")
    st.write("SHAP shows how much each feature pushed a prediction towards fraud (positive) or legitimate (negative). "
             "Note: V1-V28 are anonymised, so explanations identify components, not real-world concepts.")
    c1, c2 = st.columns(2)
    with c1:
        show_figure("shap_summary.png", "Global: feature impact across transactions")
    with c2:
        show_figure("shap_importance.png", "Global: mean |SHAP| importance")
    st.subheader("Explain a single transaction")
    if not artifacts_exist() or not cfg.SAMPLE_TRANSACTIONS_PATH.exists():
        st.warning("Run `python -m src.train` first.")
        return
    model, pre = get_artifacts()
    sample = read_csv(str(cfg.SAMPLE_TRANSACTIONS_PATH))
    idx = st.selectbox("Transaction", sample.index, key="explain_idx",
                       format_func=lambda i: f"#{i} | amount {sample.loc[i, 'Amount']:.2f} | "
                                             f"actual: {'Fraud' if sample.loc[i, cfg.TARGET_COLUMN] else 'Legit'}")
    feats = to_model_features(sample.loc[[idx]].drop(columns=[cfg.TARGET_COLUMN]), pre)
    prob = float(model.predict_proba(feats)[0, 1])
    risk_banner(prob)
    contrib = explain_instance(get_app_explainer(), feats)
    st.pyplot(plot_local_explanation(contrib))
    st.dataframe(contrib.head(10).round(4))


PAGES = {
    "Dashboard Overview": page_overview,
    "Transaction Analysis": page_analysis,
    "Fraud Prediction": page_prediction,
    "Risk Scoring": page_risk,
    "Model Performance": page_performance,
    "Explainable AI": page_explain,
}

st.sidebar.title("FraudGuard AI")
choice = st.sidebar.radio("Navigate", list(PAGES))
st.sidebar.caption(DISCLAIMER)
PAGES[choice]()
