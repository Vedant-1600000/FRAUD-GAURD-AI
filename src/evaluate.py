"""Metrics and evaluation plots."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)

from src.config import DECISION_THRESHOLD


def compute_metrics(y_true, y_prob, threshold: float = DECISION_THRESHOLD) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def plot_pr_curves(results: dict, path):
    """results: {model_name: {"y_true": ..., "y_prob": ...}}"""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, r in results.items():
        p, rc, _ = precision_recall_curve(r["y_true"], r["y_prob"])
        ap = average_precision_score(r["y_true"], r["y_prob"])
        ax.plot(rc, p, label=f"{name} (PR-AUC={ap:.3f})")
    baseline = float(np.mean(next(iter(results.values()))["y_true"]))
    ax.axhline(baseline, ls="--", c="grey", label=f"No-skill ({baseline:.4f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curves (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_curves(results: dict, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
        auc = roc_auc_score(r["y_true"], r["y_prob"])
        ax.plot(fpr, tpr, label=f"{name} (ROC-AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", c="grey")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC Curves (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_prob, name, path, threshold: float = DECISION_THRESHOLD):
    cm = confusion_matrix(y_true, (np.asarray(y_prob) >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
    ax.set(xlabel="Predicted", ylabel="Actual",
           title=f"{name}\nConfusion matrix (threshold={threshold})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
