"""Leakage-aware feature engineering for daily closing prices."""

import pandas as pd

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_5",
    "mean_5",
    "mean_10",
    "volatility_5",
]


def make_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Create features known before the target session.

    The target is the current session's Close. Every feature is shifted so that
    the current session's close is never used to predict itself.
    """
    close = prices["Close"].astype(float)
    frame = pd.DataFrame(index=prices.index)

    frame["lag_1"] = close.shift(1)
    frame["lag_2"] = close.shift(2)
    frame["lag_3"] = close.shift(3)
    frame["lag_5"] = close.shift(5)
    frame["mean_5"] = close.shift(1).rolling(5).mean()
    frame["mean_10"] = close.shift(1).rolling(10).mean()
    frame["volatility_5"] = close.shift(1).rolling(5).std()
    frame["target"] = close

    return frame.dropna()
