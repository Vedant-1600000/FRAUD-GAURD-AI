"""Exploratory data analysis: prints a summary and saves figures to reports/figures/.

Usage: python -m src.eda
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config as cfg
from src.data_preprocessing import clean_data, load_data


def main(path: Path) -> None:
    cfg.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_data(path)
    df = clean_data(raw)
    y = cfg.TARGET_COLUMN

    print(f"Raw shape: {raw.shape} | duplicates removed: {len(raw) - len(df)} | clean shape: {df.shape}")
    print(f"Missing values: {int(raw.isnull().sum().sum())}")
    print("Class counts:\n", df[y].value_counts().to_string())
    print(f"Fraud rate: {df[y].mean():.4%}")

    # 1. Class distribution (log scale makes the minority class visible)
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[y].value_counts().sort_index()
    ax.bar(["Legitimate", "Fraud"], counts.values, color=["#1f77b4", "#d62728"])
    ax.set_yscale("log")
    ax.set(ylabel="Transactions (log scale)", title="Class distribution")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(cfg.FIGURES_DIR / "class_distribution.png", dpi=150); plt.close(fig)

    # 2. Amount by class
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df.assign(log_amount=np.log1p(df["Amount"])), x=y, y="log_amount", ax=ax)
    ax.set(xlabel="Class (0 = legit, 1 = fraud)", ylabel="log(1 + Amount)", title="Transaction amount by class")
    fig.tight_layout(); fig.savefig(cfg.FIGURES_DIR / "amount_by_class.png", dpi=150); plt.close(fig)

    # 3. Fraud rate by hour of day
    hour = ((df["Time"] // 3600) % 24).astype(int)
    rate = df.groupby(hour)[y].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rate.index, rate.values, color="#ff7f0e")
    ax.set(xlabel="Hour of day (derived from Time)", ylabel="Fraud rate (%)", title="Fraud rate by hour")
    fig.tight_layout(); fig.savefig(cfg.FIGURES_DIR / "fraud_rate_by_hour.png", dpi=150); plt.close(fig)

    # 4. Feature correlation with the target
    corr = df.drop(columns=[y]).corrwith(df[y]).sort_values()
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.barh(corr.index, corr.values, color=["#d62728" if v > 0 else "#1f77b4" for v in corr.values])
    ax.set(xlabel="Pearson correlation with Class", title="Feature correlation with fraud")
    fig.tight_layout(); fig.savefig(cfg.FIGURES_DIR / "feature_correlation.png", dpi=150); plt.close(fig)

    print(f"Figures saved to {cfg.FIGURES_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=str(cfg.RAW_DATA_PATH))
    main(Path(parser.parse_args().data_path))
