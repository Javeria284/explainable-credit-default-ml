"""Metric and plot helpers used by training and the notebooks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 -- chosen on VALIDATION data only."""
    grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
    scores = [f1_score(y_true, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def report_text(y_true, proba, threshold) -> str:
    return classification_report(y_true, (proba >= threshold).astype(int),
                                 target_names=["No default (0)", "Default (1)"], digits=4)


def save_test_plots(y_true, probas: dict, final_name: str, threshold: float, outdir) -> None:
    """ROC + PR curves for all models, confusion matrix for the final model: """
    outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        RocCurveDisplay.from_predictions(y_true, p, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_title("ROC curves (test set)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(outdir / "test_roc_curves.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        PrecisionRecallDisplay.from_predictions(y_true, p, name=name, ax=ax)
    ax.axhline(np.mean(y_true), color="k", ls="--", lw=1, label="Base rate")
    ax.set_title("Precision-recall curves (test set)"); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(outdir / "test_pr_curves.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, (probas[final_name] >= threshold).astype(int),
        display_labels=["No default", "Default"], cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix: {final_name} (threshold {threshold:.2f})")
    fig.tight_layout(); fig.savefig(outdir / "test_confusion_matrix.png", dpi=120); plt.close(fig)
