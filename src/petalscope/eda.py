"""Exploratory data analysis: inspection, data-quality checks, outliers, plots.

Each function is small, documented, and side-effect-light (plotting functions
return their :class:`~matplotlib.figure.Figure` and save a PNG). The
:func:`run_eda` orchestrator ties them together for scripts and notebooks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import FEATURES, PALETTE, SPECIES_ORDER, save_figure, set_style
from .data import load_iris

__all__ = [
    "inspect",
    "data_quality",
    "iqr_outlier_counts",
    "report_outliers",
    "plot_pairplot",
    "plot_histograms",
    "plot_boxplots",
    "plot_correlation_heatmap",
    "plot_violins",
    "run_eda",
    "main",
]


# --- 1. Inspection ----------------------------------------------------------


def inspect(df: pd.DataFrame) -> None:
    """Print a structural overview: shape, columns, head, info, and describe.

    Includes ``describe()`` broken out **by species**, which a single overall
    summary obscures — the three species occupy quite different regions of the
    measurement space.
    """
    print("=" * 70)
    print("1. LOAD & INSPECT")
    print("=" * 70)
    print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")

    print("\n--- .head() ---")
    print(df.head())

    print("\n--- .info() ---")
    df.info()

    print("\n--- .describe() (overall) ---")
    print(df.describe().round(2))

    print("\n--- .describe() by species ---")
    by_species = df.groupby("species", observed=True)[FEATURES].describe().round(2)
    for feature in FEATURES:
        print(f"\n[{feature}]")
        print(by_species[feature])


# --- 2. Data quality --------------------------------------------------------


def data_quality(df: pd.DataFrame) -> dict:
    """Run and print data-quality checks; return the computed values.

    Checks missing values per column, duplicate rows (the *actual* offending
    rows are printed, not just a count), and class balance.

    Returns
    -------
    dict
        ``{"missing", "n_duplicates", "duplicate_rows", "class_balance"}``.
    """
    print("\n" + "=" * 70)
    print("2. DATA-QUALITY CHECKS")
    print("=" * 70)

    missing = df.isna().sum()
    print("\n--- Missing values per column ---")
    print(missing)

    n_duplicates = int(df.duplicated().sum())
    print(f"\n--- Duplicate rows: {n_duplicates} ---")
    duplicate_rows = df[df.duplicated(keep=False)].sort_values(FEATURES)
    if n_duplicates:
        print("Rows that are duplicated (all occurrences shown):")
        print(duplicate_rows)
    else:
        print("No duplicate rows.")

    class_balance = df["species"].value_counts().reindex(SPECIES_ORDER)
    print("\n--- Class balance (rows per species) ---")
    print(class_balance)

    return {
        "missing": missing,
        "n_duplicates": n_duplicates,
        "duplicate_rows": duplicate_rows,
        "class_balance": class_balance,
    }


# --- 3. Outliers ------------------------------------------------------------


def iqr_outlier_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count 1.5x IQR outliers per feature, computed separately per species.

    For each (species, feature) group the Tukey fences are ``Q1 - 1.5*IQR`` and
    ``Q3 + 1.5*IQR``; values outside them are counted. Computing per species
    surfaces class-local outliers that a global IQR would hide.

    Returns
    -------
    pandas.DataFrame
        Counts with species as rows, features as columns, plus a ``Total`` column.
    """
    counts = pd.DataFrame(0, index=SPECIES_ORDER, columns=FEATURES, dtype=int)
    for species, group in df.groupby("species", observed=True):
        for feature in FEATURES:
            q1, q3 = group[feature].quantile([0.25, 0.75])
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            mask = (group[feature] < low) | (group[feature] > high)
            counts.loc[species, feature] = int(mask.sum())
    counts["Total"] = counts.sum(axis=1)
    return counts


def report_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Print the per-species IQR outlier table and return it."""
    print("\n" + "=" * 70)
    print("3. OUTLIER DETECTION (per-feature, per-species 1.5x IQR)")
    print("=" * 70)
    counts = iqr_outlier_counts(df)
    print("\nOutlier counts (rows = species, columns = features):")
    print(counts)
    print(f"\nTotal outliers across all species/features: {int(counts['Total'].sum())}")
    return counts


# --- 4. Visualizations ------------------------------------------------------


def plot_pairplot(df: pd.DataFrame, figdir: Path | None = None) -> plt.Figure:
    """Pairplot of all feature pairs, colored by species, KDE on the diagonal."""
    grid = sns.pairplot(
        df,
        hue="species",
        hue_order=SPECIES_ORDER,
        palette=PALETTE,
        diag_kind="kde",
        plot_kws=dict(s=28, edgecolor="white", linewidth=0.4, alpha=0.85),
        diag_kws=dict(fill=True, alpha=0.5),
    )
    grid.figure.suptitle("Iris — Pairwise Feature Relationships by Species", y=1.02, fontsize=14)
    save_figure(grid.figure, "01_pairplot", figdir)
    return grid.figure


def plot_histograms(df: pd.DataFrame, figdir: Path | None = None) -> plt.Figure:
    """One histogram per feature, split by species with a KDE overlay."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, feature in zip(axes.flat, FEATURES, strict=True):
        sns.histplot(
            data=df,
            x=feature,
            hue="species",
            hue_order=SPECIES_ORDER,
            palette=PALETTE,
            kde=True,
            element="step",
            alpha=0.45,
            ax=ax,
        )
        ax.set_title(feature.replace("_", " ").title())
    fig.suptitle("Iris — Feature Distributions by Species (histogram + KDE)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_figure(fig, "02_histograms", figdir)
    return fig


def plot_boxplots(df: pd.DataFrame, figdir: Path | None = None) -> plt.Figure:
    """One boxplot per feature by species, with jittered raw points overlaid."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, feature in zip(axes.flat, FEATURES, strict=True):
        sns.boxplot(
            data=df,
            x="species",
            y=feature,
            order=SPECIES_ORDER,
            hue="species",
            hue_order=SPECIES_ORDER,
            palette=PALETTE,
            legend=False,
            showfliers=False,  # raw points show the spread instead
            width=0.6,
            ax=ax,
        )
        sns.stripplot(
            data=df,
            x="species",
            y=feature,
            order=SPECIES_ORDER,
            color="0.25",
            size=3,
            jitter=0.2,
            alpha=0.6,
            ax=ax,
        )
        ax.set_title(feature.replace("_", " ").title())
        ax.set_xlabel("")
    fig.suptitle("Iris — Boxplots by Species with Jittered Raw Data", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_figure(fig, "03_boxplots", figdir)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, figdir: Path | None = None) -> plt.Figure:
    """Annotated correlation heatmap of the four numeric features.

    Also prints the correlation matrix so written claims can quote exact values.
    """
    corr = df[FEATURES].corr()
    print("\n--- Correlation matrix (numeric features) ---")
    print(corr.round(3))
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Iris — Correlation Between Numeric Features", fontsize=14)
    fig.tight_layout()
    save_figure(fig, "04_correlation_heatmap", figdir)
    return fig


def plot_violins(df: pd.DataFrame, figdir: Path | None = None) -> plt.Figure:
    """One violin plot per feature by species (distribution shape, not just quartiles)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, feature in zip(axes.flat, FEATURES, strict=True):
        sns.violinplot(
            data=df,
            x="species",
            y=feature,
            order=SPECIES_ORDER,
            hue="species",
            hue_order=SPECIES_ORDER,
            palette=PALETTE,
            legend=False,
            inner="quartile",
            cut=0,
            ax=ax,
        )
        ax.set_title(feature.replace("_", " ").title())
        ax.set_xlabel("")
    fig.suptitle("Iris — Distribution Shapes by Species (violin plots)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_figure(fig, "05_violins", figdir)
    return fig


# --- Orchestration ----------------------------------------------------------


def run_eda(df: pd.DataFrame | None = None, figdir: Path | None = None) -> dict:
    """Run the full EDA pipeline: prints summaries and writes the five figures.

    Returns a dict of the key computed artifacts (quality checks, outlier table,
    correlation matrix) for reuse or assertions.
    """
    set_style()
    df = load_iris() if df is None else df

    inspect(df)
    quality = data_quality(df)
    outliers = report_outliers(df)

    figures = [
        plot_pairplot(df, figdir),
        plot_histograms(df, figdir),
        plot_boxplots(df, figdir),
        plot_correlation_heatmap(df, figdir),
        plot_violins(df, figdir),
    ]
    corr = df[FEATURES].corr()
    for fig in figures:
        plt.close(fig)

    return {"quality": quality, "outliers": outliers, "corr": corr}


def main() -> None:
    """Console-script entry point: run the EDA and report where figures landed."""
    run_eda()
    from .config import figures_dir

    print("\nEDA complete. Figures written to:", figures_dir())


if __name__ == "__main__":
    main()
