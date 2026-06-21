"""Species classification: cross-validated models, confusion matrix, boundary.

Turns the EDA's qualitative conclusion ("petals carry the class signal") into a
measured result via stratified cross-validation, an out-of-fold confusion
matrix, and a 2D decision boundary on the petal features.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import (
    FEATURES,
    PALETTE,
    PETAL_FEATURES,
    RANDOM_STATE,
    SPECIES_ORDER,
    save_figure,
    set_style,
)
from .data import load_iris

__all__ = [
    "build_models",
    "evaluate_models",
    "plot_cv_comparison",
    "confusion_and_report",
    "plot_decision_boundary",
    "run_classification",
    "main",
]


def build_models() -> dict:
    """Return the candidate classifiers.

    Logistic regression and k-NN are wrapped in a ``StandardScaler`` pipeline
    (both are scale-sensitive); the decision tree is scale-invariant and used
    bare. All are seeded for reproducibility.
    """
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    }


def evaluate_models(df: pd.DataFrame, models: dict | None = None) -> pd.DataFrame:
    """Cross-validate each model on all features and on petals only.

    Returns
    -------
    pandas.DataFrame
        One row per (model, feature set) with mean and std CV accuracy.
    """
    models = models or build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    feature_sets = {"All 4 features": FEATURES, "Petals only": PETAL_FEATURES}
    y = df["species"]

    rows = []
    for fs_name, cols in feature_sets.items():
        X = df[cols]
        for model_name, model in models.items():
            scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
            rows.append(
                {
                    "model": model_name,
                    "feature_set": fs_name,
                    "cv_accuracy_mean": scores.mean(),
                    "cv_accuracy_std": scores.std(),
                }
            )
    results = pd.DataFrame(rows)
    print("=" * 70)
    print("CROSS-VALIDATED ACCURACY (stratified 5-fold)")
    print("=" * 70)
    pivot = results.pivot(index="model", columns="feature_set", values="cv_accuracy_mean")
    print("\nMean accuracy:")
    print(pivot.round(4))
    print("\nFull detail (mean +/- std):")
    for _, r in results.iterrows():
        print(
            f"  {r['model']:<22} | {r['feature_set']:<15} "
            f"| {r['cv_accuracy_mean']:.4f} +/- {r['cv_accuracy_std']:.4f}"
        )
    return results


def plot_cv_comparison(results: pd.DataFrame, figdir: Path | None = None) -> plt.Figure:
    """Grouped bar chart of mean CV accuracy by model and feature set."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=results, x="model", y="cv_accuracy_mean", hue="feature_set", palette="Set2", ax=ax
    )
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("Mean CV accuracy (5-fold)")
    ax.set_xlabel("")
    ax.set_title("Iris — Classifier Accuracy: All Features vs. Petals Only", fontsize=14)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=9)
    ax.legend(title="Feature set", loc="lower right")
    fig.tight_layout()
    save_figure(fig, "06_model_cv_comparison", figdir)
    return fig


def confusion_and_report(
    df: pd.DataFrame, model, features: list, label: str, figdir: Path | None = None
) -> np.ndarray:
    """Print a per-class report and plot the out-of-fold confusion matrix.

    Uses ``cross_val_predict`` so every prediction is made on a held-out fold —
    the matrix reflects honest generalization, not training fit.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    X, y = df[features], df["species"]
    y_pred = cross_val_predict(model, X, y, cv=cv)

    print("\n" + "=" * 70)
    print(f"OUT-OF-FOLD PERFORMANCE — {label}")
    print("=" * 70)
    print(classification_report(y, y_pred, target_names=SPECIES_ORDER, digits=3))

    cm = confusion_matrix(y, y_pred, labels=SPECIES_ORDER)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SPECIES_ORDER,
        yticklabels=SPECIES_ORDER,
        cbar_kws={"label": "count"},
        square=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("True species")
    ax.set_title(f"Iris — Out-of-Fold Confusion Matrix\n({label})", fontsize=13)
    fig.tight_layout()
    save_figure(fig, "07_confusion_matrix", figdir)
    return cm


def plot_decision_boundary(
    df: pd.DataFrame, model, features: list = PETAL_FEATURES, figdir: Path | None = None
) -> plt.Figure:
    """Fit *model* on two features and plot its decision regions with the data."""
    X_df = df[features]
    X = X_df.to_numpy()
    y = df["species"]
    y_codes = y.cat.codes.to_numpy()  # 0,1,2 in SPECIES_ORDER
    # Fit on the named DataFrame so prediction on the named grid below does not
    # trip sklearn's feature-name-mismatch warning.
    model.fit(X_df, y)

    pad = 0.4
    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))
    grid = pd.DataFrame(np.c_[xx.ravel(), yy.ravel()], columns=features)

    pred = model.predict(grid)
    pred_codes = pd.Categorical(pred, categories=SPECIES_ORDER, ordered=True).codes
    zz = pred_codes.reshape(xx.shape)

    region_cmap = ListedColormap([PALETTE[s] for s in SPECIES_ORDER])
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.contourf(xx, yy, zz, alpha=0.25, cmap=region_cmap, levels=[-0.5, 0.5, 1.5, 2.5])
    for code, species in enumerate(SPECIES_ORDER):
        mask = y_codes == code
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            c=[PALETTE[species]],
            label=species,
            edgecolor="white",
            linewidth=0.5,
            s=45,
        )
    ax.set_xlabel(features[0].replace("_", " ").title() + " (cm)")
    ax.set_ylabel(features[1].replace("_", " ").title() + " (cm)")
    ax.set_title("Iris — Decision Boundary on Petal Features", fontsize=14)
    ax.legend(title="Species", loc="upper left")
    fig.tight_layout()
    save_figure(fig, "08_decision_boundary", figdir)
    return fig


def run_classification(df: pd.DataFrame | None = None, figdir: Path | None = None) -> dict:
    """Run the full classification pipeline; return key artifacts."""
    set_style()
    df = load_iris() if df is None else df

    results = evaluate_models(df)
    plot_cv_comparison(results, figdir)

    best = results.loc[results["cv_accuracy_mean"].idxmax()]
    best_features = FEATURES if best["feature_set"] == "All 4 features" else PETAL_FEATURES
    print(
        f"\nBest by mean CV accuracy: {best['model']} on '{best['feature_set']}' "
        f"({best['cv_accuracy_mean']:.4f})"
    )
    cm = confusion_and_report(
        df,
        build_models()[best["model"]],
        best_features,
        f"{best['model']} — {best['feature_set']}",
        figdir,
    )

    # Logistic Regression on the two petal features: a linear boundary directly
    # illustrates the EDA's "setosa is linearly separable" claim.
    plot_decision_boundary(
        df,
        make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        figdir=figdir,
    )

    plt.close("all")  # free figures created above (no-op for already-shown notebooks)
    return {"results": results, "confusion_matrix": cm, "best": best}


def main() -> None:
    """Console-script entry point: run classification and report figure location."""
    run_classification()
    from .config import figures_dir

    print("\nClassifier analysis complete. Figures written to:", figures_dir())


if __name__ == "__main__":
    main()
