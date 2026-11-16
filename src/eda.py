"""Reusable exploratory analysis and plotting helpers for the sleep dataset."""

# Import standard libraries
from __future__ import annotations
import math
from collections.abc import Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas.plotting import scatter_matrix

def plot_numeric_distributions(train_data: pd.DataFrame, test_data: pd.DataFrame,
    *, columns: Sequence[str] | None = None, n_columns: int = 3,
    figsize_per_row: tuple[float, float] = (15, 4)) -> tuple[Figure, np.ndarray]:

    """Plot train/test density histograms using shared bins per feature."""
    if columns is None:
        columns = train_data.select_dtypes(include="number").columns.tolist()
    columns = list(columns)
    if not columns:
        raise ValueError("No numeric columns are available to plot.")

    n_rows = math.ceil(len(columns) / n_columns)
    fig, axes = plt.subplots(n_rows, n_columns,
        figsize=(figsize_per_row[0], figsize_per_row[1] * n_rows), squeeze=False)

    for ax, column in zip(axes.flat, columns):
        pooled = pd.concat(
            [train_data[column], test_data[column]], ignore_index=True
        ).dropna()
        if pooled.empty:
            ax.set_visible(False)
            continue
        bins = np.histogram_bin_edges(pooled, bins="auto")
        ax.hist(
            train_data[column].dropna(), bins=bins, density=True,
            alpha=0.55, label="Train", color="steelblue",
        )
        ax.hist(
            test_data[column].dropna(), bins=bins, density=True,
            alpha=0.5, label="Test", color="darkorange",
        )
        ax.set(title=column, ylabel="Density")
        ax.legend()
    for ax in axes.flat[len(columns):]:
        ax.set_visible(False)
    fig.suptitle("Numeric feature distributions: train vs test", y=1.01)
    fig.tight_layout()
    plt.show()
    return fig, axes


def plot_numeric_scatter_matrix(data: pd.DataFrame, columns: Sequence[str],
    *, figsize: tuple[float, float] = (14, 12)) -> np.ndarray:

    """Plot pairwise relationships for selected numeric columns."""
    axes = scatter_matrix(
        data[list(columns)], figsize=figsize, alpha=0.5,
        color="skyblue", edgecolors="black")
    for row in axes:
        for ax in row:
            ax.tick_params(axis="x", labelrotation=45)
    plt.tight_layout(pad=2.0)
    plt.show()
    return axes


def plot_numeric_relationship(data: pd.DataFrame, x_column: str, target_column: str,
    *, color_column: str | None = None, figsize: tuple[float, float] = (10, 6),
    ) -> tuple[Figure, Axes, float]:

    """Plot a numeric feature against the target with Pearson correlation."""
    selected = [x_column, target_column]
    if color_column is not None:
        selected.append(color_column)
    plot_data = data[selected].dropna()
    x = plot_data[x_column]
    target = plot_data[target_column]
    pearson_r = x.corr(target)

    fig, ax = plt.subplots(figsize=figsize)
    scatter_options = {"alpha": 0.75, "edgecolors": "black", "linewidths": 0.4}
    if color_column is None:
        points = ax.scatter(x, target, **scatter_options)
    else:
        points = ax.scatter(
            x, target, c=plot_data[color_column], cmap="viridis", **scatter_options)
    if len(plot_data) >= 2 and x.nunique() > 1:
        slope, intercept = np.polyfit(x, target, 1)
        line_x = np.linspace(x.min(), x.max(), 100)
        ax.plot(line_x, slope * line_x + intercept, color="crimson", linewidth=2,
                label="Linear trend")
        ax.legend()
    ax.set(
        title=f"{x_column} vs {target_column} (Pearson r = {pearson_r:.2f})",
        xlabel=x_column,
        ylabel=target_column,
    )
    ax.grid(True, linestyle="--", alpha=0.3)
    if color_column is not None:
        fig.colorbar(points, ax=ax, label=color_column)
    fig.tight_layout()
    plt.show()
    return fig, ax, pearson_r


def plot_correlation_matrix(data: pd.DataFrame, *, method: str = "pearson",
    figsize: tuple[float, float] = (11, 9)) -> tuple[Figure, Axes, pd.DataFrame]:

    """Plot and return the correlation matrix for numeric columns."""
    numeric = data.select_dtypes(include="number")
    matrix = numeric.corr(method=method)
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(matrix.columns)
    for row in range(len(matrix.columns)):
        for column in range(len(matrix.columns)):
            value = matrix.iloc[row, column]
            label = f"{value:.2f}" if pd.notna(value) else "NA"
            ax.text(column, row, label, ha="center", va="center", fontsize=8)
    ax.set_title(f"{method.title()} correlation matrix (numeric features)")
    fig.colorbar(image, ax=ax, label=f"{method.title()} correlation")
    fig.tight_layout()
    plt.show()
    return fig, ax, matrix


def plot_target_by_categories(data: pd.DataFrame, features: Sequence[str], target: str,
    *, n_columns: int = 2) -> tuple[Figure | None, np.ndarray | None]:

    """Plot target distributions by category and annotate group counts."""
    features = list(features)
    if not features:
        return None, None
    n_rows = math.ceil(len(features) / n_columns)
    fig, axes = plt.subplots(
        n_rows, n_columns, figsize=(8 * n_columns, 5 * n_rows), squeeze=False
    )
    for ax, feature in zip(axes.flat, features):
        plot_data = data[[feature, target]].copy()
        plot_data[feature] = plot_data[feature].astype("string").fillna("(missing)")
        counts = plot_data[feature].value_counts()
        order = counts.index.tolist()
        sns.boxplot(
            data=plot_data, x=feature, y=target, order=order,
            showfliers=True, ax=ax,
        )
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(
            [f"{category}\n(n={counts[category]})" for category in order],
            rotation=30, ha="right",
        )
        ax.set(title=f"{target} by {feature}", xlabel=feature, ylabel=target)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    for ax in axes.flat[len(features):]:
        ax.set_visible(False)
    fig.tight_layout()
    plt.show()
    return fig, axes


def summarize_target_by_category(data: pd.DataFrame, features: Sequence[str],
    target: str) -> dict[str, pd.DataFrame]:

    """Summarize target distribution and group size for each category."""
    summaries = {}
    for feature in features:
        grouped = data.groupby(feature, dropna=False)[target]
        summary = grouped.agg(
            n="size",
            mean="mean",
            median="median",
            q1=lambda values: values.quantile(0.25),
            q3=lambda values: values.quantile(0.75),
        )
        summary["iqr"] = summary["q3"] - summary["q1"]
        summary["category_percent"] = 100 * summary["n"] / len(data)
        summaries[feature] = summary.sort_values("n", ascending=False)
    return summaries