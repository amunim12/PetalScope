"""Tests for the PetalScope analysis functions.

These pin the analytical facts that the findings narrative depends on (so the
write-up can never silently drift from the code) and smoke-test the plotting
pipeline end to end.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: no display needed for figure tests

from petalscope import FEATURES, SPECIES_ORDER, eda, load_iris  # noqa: E402
from petalscope.classifier import evaluate_models  # noqa: E402

# --- Data -------------------------------------------------------------------


def test_load_iris_shape_and_order():
    df = load_iris()
    assert df.shape == (150, 5)
    assert list(df.columns[:4]) == FEATURES
    assert df["species"].cat.ordered
    assert list(df["species"].cat.categories) == SPECIES_ORDER


def test_no_missing_values():
    assert load_iris().isna().sum().sum() == 0


def test_class_balance_is_50_each():
    counts = load_iris()["species"].value_counts()
    assert all(counts[s] == 50 for s in SPECIES_ORDER)


def test_exactly_one_duplicate_row():
    df = load_iris()
    assert int(df.duplicated().sum()) == 1
    dup = df[df.duplicated(keep=False)]
    # The duplicated row is a virginica 5.8 / 2.7 / 5.1 / 1.9 measurement.
    assert set(dup["species"]) == {"virginica"}
    assert dup.iloc[0][FEATURES].tolist() == [5.8, 2.7, 5.1, 1.9]


# --- Outliers ---------------------------------------------------------------


def test_iqr_outlier_table_shape_and_totals():
    counts = eda.iqr_outlier_counts(load_iris())
    assert list(counts.index) == SPECIES_ORDER
    assert list(counts.columns) == [*FEATURES, "Total"]
    # Known per-species totals for the 1.5x IQR rule on Iris.
    assert counts.loc["setosa", "Total"] == 8
    assert counts.loc["versicolor", "Total"] == 1
    assert counts.loc["virginica", "Total"] == 4
    assert int(counts["Total"].sum()) == 13


# --- Correlation ------------------------------------------------------------


def test_petal_features_strongly_correlated():
    corr = load_iris()[FEATURES].corr()
    assert corr.loc["petal_length", "petal_width"] > 0.95
    # sepal_width is negatively correlated with the other features overall.
    assert corr.loc["sepal_width", "petal_length"] < 0


# --- Modeling ---------------------------------------------------------------


def test_evaluate_models_returns_six_strong_rows():
    results = evaluate_models(load_iris())
    assert len(results) == 6  # 3 models x 2 feature sets
    assert (results["cv_accuracy_mean"] > 0.90).all()


def test_petals_only_nearly_matches_all_features():
    results = evaluate_models(load_iris())
    pivot = results.pivot(index="model", columns="feature_set", values="cv_accuracy_mean")
    gap = (pivot["All 4 features"] - pivot["Petals only"]).max()
    assert gap < 0.03  # dropping sepals costs at most ~1-2 points


# --- Plotting smoke test ----------------------------------------------------


def test_run_eda_writes_five_figures(tmp_path):
    eda.run_eda(figdir=tmp_path)
    pngs = sorted(p.name for p in tmp_path.glob("*.png"))
    assert pngs == [
        "01_pairplot.png",
        "02_histograms.png",
        "03_boxplots.png",
        "04_correlation_heatmap.png",
        "05_violins.png",
    ]
