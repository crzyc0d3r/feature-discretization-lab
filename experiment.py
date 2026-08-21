"""Compare a linear model on raw vs. discretized features.

Runs both synthetic datasets through three feature pipelines:

  raw              -> LinearRegression on the untouched continuous feature
  equal-width      -> bin by equal value ranges, one-hot, LinearRegression
  equal-frequency  -> bin by quantiles, one-hot, LinearRegression

and reports test-set R^2 / MSE, showing that a plain linear model captures
non-linear (step-shaped) patterns once the feature is discretized, and that
the choice of binning strategy matters on skewed data.

Usage:
    python experiment.py [--bins 10] [--plot]
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from binning import Discretizer
from data import piecewise_age_spend, skewed_income_default


def run_pipeline(X_tr, X_te, y_tr, y_te, transform=None):
    if transform is not None:
        X_tr = transform.fit_transform(X_tr)
        X_te = transform.transform(X_te)
    model = LinearRegression().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    return r2_score(y_te, pred), mean_squared_error(y_te, pred), model


def evaluate_dataset(name, X, y, n_bins, results):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    rows = []
    for label, tf in [
        ("raw", None),
        ("equal-width", Discretizer(n_bins, "width")),
        ("equal-frequency", Discretizer(n_bins, "frequency")),
    ]:
        r2, mse, _ = run_pipeline(X_tr, X_te, y_tr, y_te, tf)
        used = tf.effective_bins if tf else 1
        rows.append((label, r2, mse, used))
    results[name] = rows

    print(f"\n=== {name} (n_bins={n_bins}) ===")
    print(f"{'pipeline':<18}{'R^2':>8}{'MSE':>12}{'features':>10}")
    for label, r2, mse, used in rows:
        print(f"{label:<18}{r2:>8.3f}{mse:>12.1f}{used:>10d}")


def maybe_plot(n_bins):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, y = piecewise_age_spend()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    grid = np.linspace(X.min(), X.max(), 500).reshape(-1, 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(X_te, y_te, s=6, alpha=0.3, color="gray", label="test data")

    _, _, raw_model = run_pipeline(X_tr, X_te.copy(), y_tr, y_te)
    ax.plot(grid, raw_model.predict(grid), lw=2, label="linear on raw feature")

    disc = Discretizer(n_bins, "frequency")
    _, _, binned_model = run_pipeline(X_tr, X_te.copy(), y_tr, y_te, disc)
    ax.plot(grid, binned_model.predict(disc.transform(grid)), lw=2,
            label=f"linear on {n_bins} equal-frequency bins")

    ax.set_xlabel("age")
    ax.set_ylabel("spend")
    ax.set_title("A linear model learns a step function via discretization")
    ax.legend()
    fig.tight_layout()
    fig.savefig("discretization_fit.png", dpi=120)
    print("\nSaved plot to discretization_fit.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--plot", action="store_true",
                        help="save discretization_fit.png (needs matplotlib)")
    args = parser.parse_args()

    results = {}
    X, y = piecewise_age_spend()
    evaluate_dataset("piecewise age->spend", X, y, args.bins, results)
    X, y = skewed_income_default()
    evaluate_dataset("skewed income->risk", X, y, args.bins, results)

    # Sanity assertions: binning must beat raw on the piecewise data,
    # and equal-frequency must beat equal-width on the skewed data.
    piecewise = {r[0]: r[1] for r in results["piecewise age->spend"]}
    skewed = {r[0]: r[1] for r in results["skewed income->risk"]}
    assert piecewise["equal-frequency"] > piecewise["raw"] + 0.05, "binning should help"
    assert skewed["equal-frequency"] > skewed["equal-width"], \
        "quantile bins should win on skewed data"
    print("\nSanity checks passed.")

    if args.plot:
        maybe_plot(args.bins)


if __name__ == "__main__":
    main()
