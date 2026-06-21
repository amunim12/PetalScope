"""PetalScope — EDA and species classification on the classic Iris dataset."""

from __future__ import annotations

from .config import FEATURES, PALETTE, PETAL_FEATURES, RANDOM_STATE, SPECIES_ORDER
from .data import load_iris

__version__ = "1.0.0"

__all__ = [
    "load_iris",
    "SPECIES_ORDER",
    "FEATURES",
    "PETAL_FEATURES",
    "RANDOM_STATE",
    "PALETTE",
    "__version__",
]
