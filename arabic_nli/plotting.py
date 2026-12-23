# ------------------------------------------------------------------------------
# 6. PLOTTING
# ------------------------------------------------------------------------------
import os
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .logger import log


def plot_results(df: pd.DataFrame, output_root: str) -> None:
    df_plot = df.dropna(subset=["Validation Accuracy"]).copy()
    if df_plot.empty:
        return

    n = len(df_plot)
    fig, ax = plt.subplots(figsize=(12, max(6, n * 0.38)))
    cmap = plt.cm.get_cmap("RdYlGn", n)
    colors = [cmap(i) for i in range(n - 1, -1, -1)]

    bars = ax.barh(
        y=df_plot["Model"][::-1],
        width=df_plot["Validation Accuracy"][::-1],
        color=colors,
        edgecolor="white",
        linewidth=0.7,
        height=0.72,
    )

    for bar, val in zip(bars, df_plot["Validation Accuracy"][::-1]):
        ax.text(
            bar.get_width() + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center", ha="left", fontsize=8.5,
        )

    mean_acc = df_plot["Validation Accuracy"].mean()
    ax.axvline(mean_acc, color="steelblue", linestyle="--", linewidth=1.3, label=f"Mean {mean_acc:.3f}")
    ax.set_xlabel("Validation Accuracy", fontsize=11)
    ax.set_title("Arabic NLI — Classifier Benchmark (Validation Accuracy)", fontsize=13, fontweight="bold")
    ax.set_xlim(0, min(1.08, df_plot["Validation Accuracy"].max() + 0.12))
    ax.legend(loc="lower right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    path = os.path.join(output_root, "results.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Bar chart saved -> %s", path)


def plot_feature_variance(X_train: np.ndarray, branch_widths: Tuple[int, int, int], output_root: str) -> None:
    branch_names = [
        f"Word TF-IDF LSA ({branch_widths[0]}d)",
        f"Char TF-IDF LSA ({branch_widths[1]}d)",
        f"Arabic Text Stats ({branch_widths[2]}d)",
    ]
    variances = []
    start = 0
    for w in branch_widths:
        variances.append(float(X_train[:, start:start + w].var(axis=0).mean()))
        start += w

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(branch_names, variances, color=["#4C72B0", "#DD8452", "#55A868"], edgecolor="white")
    for bar, v in zip(bars, variances):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005, f"{v:.4f}", ha="center", fontsize=9)
    ax.set_ylabel("Mean Feature Variance")
    ax.set_title("Average Feature Variance by Branch", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    path = os.path.join(output_root, "feature_variance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
