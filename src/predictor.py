
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. CREATE MACHINE LEARNING FEATURES
# ==========================================

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_5",
    "lag_10",
    "mean_5",
    "mean_10"
]


def create_features(prices):

    df = pd.DataFrame({"close": prices})

    for lag in [1, 2, 3, 5, 10]:
        df[f"lag_{lag}"] = df["close"].shift(lag)

    df["mean_5"] = df["close"].shift(1).rolling(5).mean()
    df["mean_10"] = df["close"].shift(1).rolling(10).mean()

    return df.dropna()


# ==========================================
# 2. STOCK PRICE PREDICTION
# ==========================================

def predict_stock_prices(data, forecast_days=7):

    if not 1 <= forecast_days <= 90:
        raise ValueError("Forecast days must be between 1 and 90.")

    prices = data["Close"].dropna().astype(float)

    if len(prices) < 60:
        raise ValueError("At least 60 historical trading days are required.")

    dataset = create_features(prices)

    X = dataset[FEATURE_COLUMNS]
    y = dataset["close"]

    split = int(len(dataset) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Not enough data for model evaluation.")

    evaluation_model = LinearRegression()
    evaluation_model.fit(X_train, y_train)

    test_predictions = evaluation_model.predict(X_test)

    mae = mean_absolute_error(y_test, test_predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, test_predictions)
    )

    nonzero = y_test != 0

    mape = (
        np.mean(
            np.abs(
                (y_test[nonzero] - test_predictions[nonzero])
                / y_test[nonzero]
            )
        ) * 100
        if nonzero.any()
        else 0.0
    )

    # Train final model using all available observations.
    final_model = LinearRegression()
    final_model.fit(X, y)

    history = list(prices)
    future_predictions = []

    for _ in range(forecast_days):

        values = {
            "lag_1": history[-1],
            "lag_2": history[-2],
            "lag_3": history[-3],
            "lag_5": history[-5],
            "lag_10": history[-10],
            "mean_5": np.mean(history[-5:]),
            "mean_10": np.mean(history[-10:])
        }

        input_data = pd.DataFrame(
            [values],
            columns=FEATURE_COLUMNS
        )

        prediction = float(
            final_model.predict(input_data)[0]
        )

        # Prevent invalid negative stock prices.
        prediction = max(0.0, prediction)

        future_predictions.append(prediction)
        history.append(prediction)

    # These are approximate business days, not an exchange holiday calendar.
    future_dates = pd.bdate_range(
        start=prices.index[-1] + pd.offsets.BDay(1),
        periods=forecast_days
    )

    forecast = [
        {
            "date": date.strftime("%Y-%m-%d"),
            "predicted_close": round(float(price), 2),
            "day": index + 1
        }
        for index, (date, price) in enumerate(
            zip(future_dates, future_predictions)
        )
    ]

    return {
        "last_close": round(float(prices.iloc[-1]), 2),
        "forecast": forecast,
        "forecast_days": forecast_days,
        "metrics": {
            "mae": round(float(mae), 2),
            "rmse": round(float(rmse), 2),
            "mape": round(float(mape), 2)
        },
        "model": "Linear Regression",
        "explanation": (
            "The model uses previous closing prices and rolling "
            "averages to estimate future closing prices. "
            "Longer recursive forecasts may accumulate errors. "
            "These estimates are not guaranteed market outcomes."
        )
    }


# ==========================================
# 3. TECHNICAL STOCK INDICATORS
# ==========================================

def calculate_stock_insights(data):

    close = data["Close"].dropna().astype(float)

    if len(close) < 50:
        raise ValueError(
            "At least 50 trading days are required for stock analytics."
        )

    current_price = float(close.iloc[-1])

    sma_20 = close.rolling(20).mean().iloc[-1]
    sma_50 = close.rolling(50).mean().iloc[-1]

    delta = close.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    average_gain = gains.rolling(14).mean().iloc[-1]
    average_loss = losses.rolling(14).mean().iloc[-1]

    if average_loss == 0:
        rsi = 100 if average_gain > 0 else 50
    else:
        rs = average_gain / average_loss
        rsi = 100 - (100 / (1 + rs))

    daily_returns = close.pct_change().dropna()

    volatility = (
        daily_returns.tail(252).std()
        * np.sqrt(252)
        * 100
    )

    if current_price > sma_20 > sma_50:
        trend = "Bullish"
        trend_description = (
            "Price is above both moving averages, and "
            "the 20-day average is above the 50-day average."
        )

    elif current_price < sma_20 < sma_50:
        trend = "Bearish"
        trend_description = (
            "Price is below both moving averages, and "
            "the 20-day average is below the 50-day average."
        )

    else:
        trend = "Mixed"
        trend_description = (
            "The moving averages do not show a clear trend."
        )

    if rsi >= 70:
        rsi_status = "Potentially overbought"
    elif rsi <= 30:
        rsi_status = "Potentially oversold"
    else:
        rsi_status = "Neutral range"

    return {
        "current_price": round(float(current_price), 2),
        "sma_20": round(float(sma_20), 2),
        "sma_50": round(float(sma_50), 2),
        "rsi": round(float(rsi), 2),
        "rsi_status": rsi_status,
        "annualized_volatility": round(float(volatility), 2),
        "trend": trend,
        "trend_description": trend_description
    }


# ==========================================
# 4. CANDLESTICK PATTERN DETECTION
# ==========================================

def detect_candlestick_patterns(data):

    required = ["Open", "High", "Low", "Close"]

    if data is None or data.empty:
        return []

    if not all(column in data.columns for column in required):
        return []

    df = data.dropna(subset=required).copy()

    if len(df) < 3:
        return []

    patterns = []

    def add_pattern(name, signal, description, date):
        patterns.append({
            "pattern": name,
            "signal": signal,
            "description": description,
            "date": str(date)[:10]
        })

    candles = []

    for date, row in df.iterrows():

        open_price = float(row["Open"])
        high = float(row["High"])
        low = float(row["Low"])
        close = float(row["Close"])

        body = abs(close - open_price)
        candle_range = max(high - low, 0.000001)

        upper_shadow = high - max(open_price, close)
        lower_shadow = min(open_price, close) - low

        candles.append({
            "date": date,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "body": body,
            "range": candle_range,
            "upper": upper_shadow,
            "lower": lower_shadow
        })

    # Examine recent candles only.
    recent = candles[-30:]

    for i, candle in enumerate(recent):

        body = candle["body"]
        candle_range = candle["range"]

        # Doji
        if body <= candle_range * 0.10:
            add_pattern(
                "Doji",
                "Neutral",
                "Opening and closing prices are very close, "
                "indicating possible market indecision.",
                candle["date"]
            )

        # Hammer
        if (
            candle["lower"] >= body * 2
            and candle["upper"] <= max(body * 0.5, 0.000001)
            and candle["close"] > candle["low"] + candle_range * 0.55
        ):
            add_pattern(
                "Hammer",
                "Potentially Bullish",
                "Long lower shadow with a small body. "
                "Confirmation from subsequent price action is needed.",
                candle["date"]
            )

        # Shooting Star
        if (
            candle["upper"] >= body * 2
            and candle["lower"] <= max(body * 0.5, 0.000001)
            and candle["close"] < candle["low"] + candle_range * 0.55
        ):
            add_pattern(
                "Shooting Star",
                "Potentially Bearish",
                "Long upper shadow with a small body. "
                "Confirmation from subsequent price action is needed.",
                candle["date"]
            )

        if i == 0:
            continue

        previous = recent[i - 1]

        # Bullish Engulfing
        bullish_engulfing = (
            previous["close"] < previous["open"]
            and candle["close"] > candle["open"]
            and candle["open"] <= previous["close"]
            and candle["close"] >= previous["open"]
        )

        if bullish_engulfing:
            add_pattern(
                "Bullish Engulfing",
                "Potentially Bullish",
                "The bullish candle body engulfs the previous "
                "bearish candle body.",
                candle["date"]
            )

        # Bearish Engulfing
        bearish_engulfing = (
            previous["close"] > previous["open"]
            and candle["close"] < candle["open"]
            and candle["open"] >= previous["close"]
            and candle["close"] <= previous["open"]
        )

        if bearish_engulfing:
            add_pattern(
                "Bearish Engulfing",
                "Potentially Bearish",
                "The bearish candle body engulfs the previous "
                "bullish candle body.",
                candle["date"]
            )

        # Morning Star (three-candle heuristic)
        if i >= 2:

            first = recent[i - 2]
            middle = previous
            third = candle

            first_bearish = first["close"] < first["open"]
            middle_small = middle["body"] < first["body"] * 0.5
            third_bullish = third["close"] > third["open"]

            midpoint = (first["open"] + first["close"]) / 2

            if (
                first_bearish
                and middle_small
                and third_bullish
                and third["close"] > midpoint
            ):
                add_pattern(
                    "Morning Star",
                    "Potentially Bullish",
                    "A three-candle pattern that may indicate "
                    "a bearish-to-bullish reversal.",
                    candle["date"]
                )

            # Evening Star
            first_bullish = first["close"] > first["open"]
            third_bearish = third["close"] < third["open"]

            if (
                first_bullish
                and middle_small
                and third_bearish
                and third["close"] < midpoint
            ):
                add_pattern(
                    "Evening Star",
                    "Potentially Bearish",
                    "A three-candle pattern that may indicate "
                    "a bullish-to-bearish reversal.",
                    candle["date"]
                )

    return patterns[::-1]
