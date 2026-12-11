"""Training, chronological evaluation, and recursive forecasting."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import FEATURE_COLUMNS


def _new_model(model_name: str):
    if model_name == "Linear Regression":
        return LinearRegression()
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def _metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def compare_models(features: pd.DataFrame, test_fraction: float = 0.2):
    """Compare a persistence baseline and two ML models using a time split."""
    if not 0.1 <= test_fraction <= 0.4:
        raise ValueError("test_fraction must be between 0.1 and 0.4.")

    split = int(len(features) * (1 - test_fraction))
    train = features.iloc[:split]
    test = features.iloc[split:]

    if len(train) < 30 or len(test) < 5:
        raise ValueError("Not enough rows for a reliable chronological train/test split.")

    X_train, y_train = train[FEATURE_COLUMNS], train["target"]
    X_test, y_test = test[FEATURE_COLUMNS], test["target"]

    results = []
    # Persistence baseline: next close is estimated as the previous close.
    baseline_prediction = X_test["lag_1"].to_numpy()
    results.append({"Model": "Persistence Baseline", **_metrics(y_test, baseline_prediction)})

    for name in ["Linear Regression", "Random Forest"]:
        model = _new_model(name)
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        results.append({"Model": name, **_metrics(y_test, prediction)})

    evaluation = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)

    best_ml_name = evaluation[evaluation["Model"] != "Persistence Baseline"].iloc[0]["Model"]
    best_ml_model = _new_model(best_ml_name)
    best_ml_model.fit(X_train, y_train)

    comparison = pd.DataFrame(
        {
            "Actual": y_test.to_numpy(),
            "Predicted": best_ml_model.predict(X_test),
            "Baseline": baseline_prediction,
        },
        index=test.index,
    )
    comparison.index.name = "Date"
    return comparison, evaluation


def fit_best_model(model_name: str, features: pd.DataFrame):
    """Fit the selected ML model using all available labeled rows."""
    model = _new_model(model_name)
    model.fit(features[FEATURE_COLUMNS], features["target"])
    return model


def forecast_future(model, prices: pd.DataFrame, days: int = 5) -> pd.DataFrame:
    """Recursively estimate future business-day closes.

    This is a simple recursive forecast: each predicted value becomes input
    history for the next forecast step. Exchange holidays are not excluded.
    """
    if days < 1:
        raise ValueError("days must be at least 1.")

    history = prices["Close"].astype(float).tolist()
    if len(history) < 10:
        raise ValueError("At least 10 closing prices are needed for forecasting.")

    last_date = pd.Timestamp(prices.index[-1])
    rows = []

    for step in range(days):
        recent = np.asarray(history, dtype=float)
        x = pd.DataFrame(
            [{
                "lag_1": recent[-1],
                "lag_2": recent[-2],
                "lag_3": recent[-3],
                "lag_5": recent[-5],
                "mean_5": recent[-5:].mean(),
                "mean_10": recent[-10:].mean(),
                "volatility_5": recent[-5:].std(ddof=1),
            }],
            columns=FEATURE_COLUMNS,
        )
        estimate = float(model.predict(x)[0])
        history.append(estimate)
        forecast_date = last_date + pd.offsets.BDay(step + 1)
        rows.append({"Date": forecast_date, "Predicted_Close": estimate})

    result = pd.DataFrame(rows).set_index("Date")
    result.index.name = "Date"
    return result
