"""Feature discretization implemented from scratch.

Two classic binning strategies plus a one-hot encoder for the resulting
bin indices. Mirrors what sklearn's KBinsDiscretizer does with
strategy="uniform" (equal width) and strategy="quantile" (equal frequency),
but kept transparent so every step is inspectable.
"""

from __future__ import annotations

import numpy as np


def equal_width_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin edges that split the value RANGE into n_bins equal slices."""
    return np.linspace(x.min(), x.max(), n_bins + 1)


def equal_frequency_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin edges (quantiles) so each bin holds ~the same NUMBER of samples."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(x, qs)
    # Skewed data can produce duplicate quantiles; keep edges strictly increasing.
    return np.unique(edges)


def assign_bins(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Map each value to a bin index in [0, len(edges) - 2]."""
    idx = np.searchsorted(edges, x, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


def one_hot(indices: np.ndarray, n_bins: int) -> np.ndarray:
    """Indicator matrix: one column per bin, a single 1 per row."""
    out = np.zeros((indices.shape[0], n_bins))
    out[np.arange(indices.shape[0]), indices] = 1.0
    return out


class Discretizer:
    """fit/transform wrapper so the experiment code reads like sklearn."""

    def __init__(self, n_bins: int = 10, strategy: str = "width"):
        if strategy not in ("width", "frequency"):
            raise ValueError("strategy must be 'width' or 'frequency'")
        self.n_bins = n_bins
        self.strategy = strategy
        self.edges_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Discretizer":
        x = X.ravel()
        if self.strategy == "width":
            self.edges_ = equal_width_edges(x, self.n_bins)
        else:
            self.edges_ = equal_frequency_edges(x, self.n_bins)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.edges_ is None:
            raise RuntimeError("call fit() first")
        idx = assign_bins(X.ravel(), self.edges_)
        return one_hot(idx, len(self.edges_) - 1)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    @property
    def effective_bins(self) -> int:
        return 0 if self.edges_ is None else len(self.edges_) - 1
