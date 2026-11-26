"""Performance visualisations (Matplotlib + Seaborn)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless - no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402


def plot_confusion_matrix(cm: np.ndarray, class_names, title, out_path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_model_comparison(results: dict, out_path) -> None:
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    names = list(results)
    x = np.arange(len(metrics))
    width = 0.8 / len(names)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(names):
        vals = [results[name][m] for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x, labels)
    lo = min(results[n][m] for n in names for m in metrics)
    ax.set_ylim(max(0, lo - 0.1), 1.02)
    ax.set_ylabel("Score (test set, macro avg)")
    ax.set_title("Model Performance Comparison")
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_feature_importance(importances: dict, out_path) -> None:
    items = sorted(importances.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#3b6fb6")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance (best model)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
