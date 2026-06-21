"""Project-wide configuration: constants, plot styling, and filesystem paths.

Centralising these keeps every figure, table, and model in the project visually
and semantically consistent (same species order, same palette, same output
location) regardless of whether code is run as a script, a notebook, or a test.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

# --- Domain constants -------------------------------------------------------

#: Canonical species order, used for every grouping, table, and plot.
SPECIES_ORDER: list[str] = ["setosa", "versicolor", "virginica"]

#: The four numeric measurements (cm).
FEATURES: list[str] = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

#: The two features the EDA identifies as carrying the class signal.
PETAL_FEATURES: list[str] = ["petal_length", "petal_width"]

#: Single seed so cross-validation splits and models are reproducible.
RANDOM_STATE: int = 42

#: One palette, mapped to species, shared across every figure.
PALETTE: dict[str, tuple] = dict(
    zip(SPECIES_ORDER, sns.color_palette("Set2", n_colors=3), strict=True)
)


# --- Styling ----------------------------------------------------------------


def set_style() -> None:
    """Apply the consistent seaborn theme used across all figures."""
    sns.set_theme(style="whitegrid", context="notebook")


# --- Paths ------------------------------------------------------------------


def project_root() -> Path:
    """Return the repository root (the directory containing ``pyproject.toml``).

    Resolved from this module's location first (deterministic regardless of the
    current working directory), falling back to a search upward from the cwd —
    so it works identically for scripts, notebooks, and tests.
    """
    for base in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in (base, *base.parents):
            if (parent / "pyproject.toml").exists():
                return parent
    return Path.cwd().resolve()


def figures_dir() -> Path:
    """Return (creating if needed) ``reports/figures`` under the project root."""
    path = project_root() / "reports" / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_figure(fig: plt.Figure, name: str, figdir: Path | None = None) -> Path:
    """Save *fig* as ``<figdir>/<name>.png`` at 150 dpi and return the path.

    Defaults to the project's ``reports/figures`` directory; tests pass a
    temporary directory to keep them isolated.
    """
    figdir = figdir or figures_dir()
    figdir.mkdir(parents=True, exist_ok=True)
    path = figdir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved: {path}")
    return path
