"""Download and clean historical stock data."""

import pandas as pd
import yfinance as yf


def download_stock_data(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Return a DataFrame with a datetime index and a numeric Close column.

    yfinance auto_adjust=True makes OHLC prices adjusted for splits/dividends.
    """
    data = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if data is None or data.empty:
        raise ValueError(
            f"No data found for '{ticker}'. Verify the Yahoo Finance ticker and try again."
        )

    # yfinance may return MultiIndex columns even for one ticker.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if "Close" not in data.columns:
        raise ValueError("Yahoo Finance response did not contain a Close column.")

    result = data[["Close"]].copy()
    result["Close"] = pd.to_numeric(result["Close"], errors="coerce")
    result = result.dropna()
    result.index = pd.to_datetime(result.index)
    result = result[~result.index.duplicated(keep="last")].sort_index()

    if len(result) < 30:
        raise ValueError("The downloaded history is too short. Try a longer period.")

    return result
