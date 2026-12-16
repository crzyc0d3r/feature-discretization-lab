# Feature discretization for linear models

A linear model can learn non-linear patterns — if you discretize the feature first.

This lab demonstrates **feature discretization (binning)**: converting a continuous
feature into a set of one-hot bin indicators so that a plain `LinearRegression`
can fit step changes, plateaus, and other non-linear structure it could never
represent with a single slope. It compares the two classic strategies:

- **Equal-width binning** — split the value *range* into `k` equal slices.
  Simple, but on skewed data most bins end up nearly empty while one bin
  swallows almost all samples.
- **Equal-frequency (quantile) binning** — choose edges so each bin holds
  roughly the same *number* of samples. Robust to skew.

Two synthetic datasets isolate each effect: a piecewise "age → spend" relation
(where any binning beats the raw feature) and a log-normally skewed
"income → risk" relation (where quantile bins clearly beat equal-width bins).
The experiment also prints the dimensionality cost — discretization trades one
column for `k` columns, which is the overfitting risk to keep in mind.

## Code map

| File | Responsibility |
|---|---|
| [`data.py`](data.py) | Synthetic dataset generators: `piecewise_age_spend` (step-shaped signal) and `skewed_income_default` (log-normal feature). |
| [`binning.py`](binning.py) | From-scratch discretization: bin-edge computation for both strategies, bin assignment, one-hot encoding, and a sklearn-style `Discretizer` (fit/transform) wrapper. |
| [`experiment.py`](experiment.py) | Runs raw vs. equal-width vs. equal-frequency pipelines on both datasets, prints an R²/MSE table, asserts the expected ordering, and can plot the fitted step function. |

Flow: `data.py` produces `(X, y)` → `binning.Discretizer` turns `X` into one-hot
bin indicators → `experiment.py` trains `LinearRegression` on each variant and
compares test metrics.

![Feature discretization for linear models workflow from data.py to experiment.py](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python experiment.py               # metrics table + sanity checks
python experiment.py --bins 20     # more bins = finer steps, more columns
python experiment.py --plot        # also saves discretization_fit.png
```

Expected output: on the piecewise dataset the raw linear model scores a
mediocre R² while both binned pipelines land far higher; on the skewed dataset
equal-frequency beats equal-width because equal-width wastes most of its bins
on empty stretches of the long tail.

## When to reach for discretization

Good candidates: features where behavior changes by *regime* rather than
smoothly (age brackets, income bands, lat/long grid cells, bounded scores).
Costs to watch: dimensionality grows by the bin count, in-bin variation is
discarded, and too many bins on too little data overfits.
