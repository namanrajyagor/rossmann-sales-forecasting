"""Shared settings for every forecasting script: the walk-forward windows and the error metrics.
Kept in one place so the baselines and the model are scored on exactly the same days, the same way."""
import numpy as np
import pandas as pd

HORIZON = 42  # forecast 6 weeks ahead

# 4 back-to-back 42-day windows ending on the last day of data. The forecast for each window is made the day
# before it starts, using only data up to that day. W4 is the final holdout: it is not used to choose anything.
WINDOWS = pd.DataFrame({
    "window": ["W1", "W2", "W3", "W4"],
    "start": pd.to_datetime(["2015-02-14", "2015-03-28", "2015-05-09", "2015-06-20"]),
    "end": pd.to_datetime(["2015-03-27", "2015-05-08", "2015-06-19", "2015-07-31"]),
})
WINDOWS["cutoff"] = WINDOWS["start"] - pd.Timedelta(days=1)  # last day of data the forecast may use
BACKTEST = ["W1", "W2", "W3"]  # used to compare and choose; W4 = holdout


def scored(df):
    """Rows that count: recorded, open, sales > 0 (closed days are not forecast, see docs/data_checks.md)."""
    return (df["in_data"] == 1) & (df["Open"] == 1) & (df["Sales"] > 0)


def wape(y, f):
    """Weighted absolute percentage error: total absolute error / total sales. Main metric."""
    return np.abs(y - f).sum() / y.sum() * 100


def rmspe(y, f):
    """Root mean squared percentage error: the Kaggle competition metric."""
    return np.sqrt(np.mean(((y - f) / y) ** 2)) * 100


def bias(y, f):
    """Total over- (+) or under- (-) forecast as a % of sales."""
    return (f - y).sum() / y.sum() * 100