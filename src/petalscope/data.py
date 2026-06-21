"""Dataset loading."""

from __future__ import annotations

import pandas as pd
import seaborn as sns

from .config import SPECIES_ORDER


def load_iris() -> pd.DataFrame:
    """Load the Iris dataset with ``species`` as an ordered categorical.

    Loads via :func:`seaborn.load_dataset` (bundled, no network required) and
    pins ``species`` to ``setosa < versicolor < virginica`` so every downstream
    grouping and plot appears in a consistent, sensible order.

    Returns
    -------
    pandas.DataFrame
        The 150-row, 5-column Iris frame.
    """
    df = sns.load_dataset("iris")
    df["species"] = pd.Categorical(df["species"], categories=SPECIES_ORDER, ordered=True)
    return df
