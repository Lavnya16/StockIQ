
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

import yfinance as yf
import pandas as pd
import numpy as np
import re

from datetime import datetime, timezone

from src.predictor import (
    predict_stock_prices,
    calculate_stock_insights,
    detect_candlestick_patterns
)


app = FastAPI(
    title="StockIQ API",
    description="Global Stock Intelligence and AI Prediction",
    version="5.0"
)


# ==================================================
# CORS
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "null",
        "https://stockiq-website.onrender.com"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# SYMBOL VALIDATION
# ==================================================

def validate_symbol(symbol: str):

    symbol = symbol.strip().upper()

    if not symbol:
        raise HTTPException(
            status_code=400,
            detail="Stock symbol is required."
        )

    if not re.fullmatch(r"[A-Z0-9.^=_-]{1,30}", symbol):
        raise HTTPException(
            status_code=400,
            detail="Invalid stock symbol format."
        )

    return symbol


def get_symbol_candidates(symbol: str):

    symbol = validate_symbol(symbol)

    candidates = [symbol]

    if "." not in symbol:
        candidates.extend([
            f"{symbol}.NS",
            f"{symbol}.BO"
        ])

    elif symbol.endswith(".NS"):
        candidates.append(symbol[:-3] + ".BO")

    elif symbol.endswith(".BO"):
        candidates.append(symbol[:-3] + ".NS")

    return list(dict.fromkeys(candidates))


# ==================================================
# DATA NORMALIZATION
# ==================================================

def normalize_dataframe(data):

    if data is None or data.empty:
        return pd.DataFrame()

    data = data.copy()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.columns = [
        str(column).strip().title()
        for column in data.columns
    ]

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(column in data.columns for column in required):
        return pd.DataFrame()

    data = data.dropna(subset=["Open", "High", "Low", "Close"])
    data = data.sort_index()

    return data


# ==================================================
# HISTORICAL DATA
# ==================================================

def fetch_stock_history(symbol: str, period="5y"):

    candidates = get_symbol_candidates(symbol)

    periods_to_try = [period]

    if period != "1y":
        periods_to_try.append("1y")

    for candidate in candidates:

        for current_period in periods_to_try:

            try:
                ticker = yf.Ticker(candidate)

                data = ticker.history(
                    period=current_period,
                    interval="1d",
                    auto_adjust=False,
                    timeout=20
                )

                data = normalize_dataframe(data)

                if not data.empty:
                    print(
                        f"Loaded {candidate}: {len(data)} records"
                    )
                    return candidate, data

            except Exception as error:
                print(f"History error for {candidate}: {error}")

            try:
                data = yf.download(
                    candidate,
                    period=current_period,
                    interval="1d",
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                    timeout=20
                )

                data = normalize_dataframe(data)

                if not data.empty:
                    return candidate, data

            except Exception as error:
                print(f"Download error for {candidate}: {error}")

    raise HTTPException(
        status_code=404,
        detail=(
            f"No historical data found for {symbol}. "
            "Check the ticker symbol or try again later."
        )
    )


# ==================================================
# COMPANY INFORMATION
# ==================================================

def get_company_info(symbol):

    try:
        ticker = yf.Ticker(symbol)
        return ticker.info or {}

    except Exception as error:
        print(f"Company info unavailable: {error}")
        return {}


def get_currency(symbol):

    try:
        ticker = yf.Ticker(symbol)
        currency = ticker.fast_info.get("currency")

        if currency:
            return currency

    except Exception:
        pass

    return get_company_info(symbol).get("currency", "")


# ==================================================
# JSON SERIALIZATION
# ==================================================

def make_json_safe(value):

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


# ==================================================
# HOME
# ==================================================

@app.get("/")
def home():

    return {
        "message": "Welcome to StockIQ",
        "status": "Backend is running",
        "version": "5.0"
    }


# ==================================================
# HEALTH
# ==================================================

@app.get("/api/health")
def health_check():

    return {
        "status": "ok",
        "service": "StockIQ API",
        "version": "5.0"
    }


# ==================================================
# HISTORICAL STOCK API
# ==================================================

@app.get("/api/stock/{symbol}")
def get_stock_data(symbol: str):

    symbol = validate_symbol(symbol)

    resolved_symbol, data = fetch_stock_history(
        symbol,
        period="5y"
    )

    records = []

    for date, row in data.iterrows():

        records.append({
            "date": date.strftime("%Y-%m-%d"),
            "open": round(float(row["Open"]), 4),
            "high": round(float(row["High"]), 4),
            "low": round(float(row["Low"]), 4),
            "close": round(float(row["Close"]), 4),
            "volume": int(row["Volume"])
        })

    return {
        "symbol": resolved_symbol,
        "total_records": len(records),
        "period": "5y",
        "currency": get_currency(resolved_symbol),
        "data": records
    }


# ==================================================
# PREDICTION API
# ==================================================

@app.get("/api/predict/{symbol}")
def predict_stock(
    symbol: str,
    forecast_days: int = Query(default=7, ge=1, le=90),
    horizon: str = Query(default="")
):

    symbol = validate_symbol(symbol)

    horizon_days = {
        "short": 7,
        "medium": 30,
        "long": 90
    }

    if horizon:

        horizon = horizon.lower().strip()

        if horizon not in horizon_days:
            raise HTTPException(
                status_code=400,
                detail="Horizon must be short, medium or long."
            )

        forecast_days = horizon_days[horizon]

    try:

        resolved_symbol, data = fetch_stock_history(
            symbol,
            period="5y"
        )

        if len(data) < 60:
            raise HTTPException(
                status_code=422,
                detail="At least 60 trading days are required."
            )

        prediction = predict_stock_prices(
            data,
            forecast_days=forecast_days
        )

        insights = calculate_stock_insights(data)

        historical = [
            {
                "date": date.strftime("%Y-%m-%d"),
                "close": round(float(row["Close"]), 4)
            }
            for date, row in data.tail(120).iterrows()
        ]

        return make_json_safe({
            "symbol": resolved_symbol,
            "currency": get_currency(resolved_symbol),
            "model": prediction["model"],
            "last_close": prediction["last_close"],
            "forecast_days": forecast_days,
            "horizon": horizon or (
                "short" if forecast_days <= 7
                else "medium" if forecast_days <= 30
                else "long"
            ),
            "historical": historical,
            "forecast": prediction["forecast"],
            "metrics": prediction["metrics"],
            "insights": insights,
            "explanation": prediction["explanation"],
            "disclaimer": (
                "Forecasts are experimental model estimates, "
                "not guaranteed future prices or investment advice."
            )
        })

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        print(f"Prediction error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Stock prediction failed."
        )


# ==================================================
# LATEST QUOTE API
# ==================================================

@app.get("/api/quote/{symbol}")
def get_latest_quote(symbol: str):

    symbol = validate_symbol(symbol)

    resolved_symbol = None

    for candidate in get_symbol_candidates(symbol):

        try:
            ticker = yf.Ticker(candidate)
            fast = ticker.fast_info
            info = {}

            try:
                info = ticker.info or {}
            except Exception:
                pass

            last_price = fast.get("last_price")
            previous_close = fast.get("previous_close")

            if last_price is None:
                last_price = info.get("regularMarketPrice")

            if previous_close is None:
                previous_close = info.get("regularMarketPreviousClose")

            if last_price is None:
                continue

            last_price = float(last_price)

            if previous_close is not None:
                previous_close = float(previous_close)

            change = (
                last_price - previous_close
                if previous_close is not None
                else None
            )

            change_percent = (
                (change / previous_close) * 100
                if change is not None and previous_close != 0
                else None
            )

            resolved_symbol = candidate

            return make_json_safe({
                "symbol": resolved_symbol,
                "price": last_price,
                "previous_close": previous_close,
                "change": change,
                "change_percent": change_percent,
                "currency": (
                    fast.get("currency")
                    or info.get("currency")
                    or ""
                ),
                "market_state": info.get(
                    "marketState",
                    "Unknown"
                ),
                "quote_type": "Yahoo Finance latest available quote",
                "retrieved_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "notice": (
                    "This is the latest quote available from the data "
                    "provider. It may be delayed and is not guaranteed "
                    "to be a real-time exchange feed."
                )
            })

        except Exception as error:
            print(f"Quote error for {candidate}: {error}")

    raise HTTPException(
        status_code=404,
        detail=f"Latest quote unavailable for {symbol}."
    )


# ==================================================
# INTRADAY DATA API
# ==================================================

@app.get("/api/intraday/{symbol}")
def get_intraday_data(
    symbol: str,
    interval: str = Query(
        default="5m",
        pattern="^(1m|2m|5m|15m|30m|60m)$"
    )
):

    symbol = validate_symbol(symbol)

    # Yahoo Finance has provider-imposed intraday history limits.
    period_by_interval = {
        "1m": "7d",
        "2m": "60d",
        "5m": "60d",
        "15m": "60d",
        "30m": "60d",
        "60m": "730d"
    }

    for candidate in get_symbol_candidates(symbol):

        try:
            ticker = yf.Ticker(candidate)

            data = ticker.history(
                period=period_by_interval[interval],
                interval=interval,
                auto_adjust=False,
                prepost=False,
                timeout=20
            )

            data = normalize_dataframe(data)

            if data.empty:
                continue

            data = data.copy()

            close = data["Close"].astype(float)
            high = data["High"].astype(float)
            low = data["Low"].astype(float)
            volume = data["Volume"].fillna(0).astype(float)

            # Moving averages
            data["SMA_20"] = close.rolling(20).mean()
            data["EMA_20"] = close.ewm(
                span=20,
                adjust=False
            ).mean()

            # RSI
            delta = close.diff()

            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)

            avg_gain = gain.ewm(
                alpha=1 / 14,
                min_periods=14,
                adjust=False
            ).mean()

            avg_loss = loss.ewm(
                alpha=1 / 14,
                min_periods=14,
                adjust=False
            ).mean()

            rs = avg_gain / avg_loss.replace(0, np.nan)

            data["RSI"] = 100 - (100 / (1 + rs))
            data.loc[avg_loss == 0, "RSI"] = 100

            # MACD
            ema_12 = close.ewm(
                span=12,
                adjust=False
            ).mean()

            ema_26 = close.ewm(
                span=26,
                adjust=False
            ).mean()

            data["MACD"] = ema_12 - ema_26

            data["MACD_SIGNAL"] = data["MACD"].ewm(
                span=9,
                adjust=False
            ).mean()

            # VWAP
            typical_price = (high + low + close) / 3

            cumulative_volume = volume.cumsum()

            cumulative_value = (
                typical_price * volume
            ).cumsum()

            data["VWAP"] = (
                cumulative_value
                / cumulative_volume.replace(0, np.nan)
            )

            records = []

            for timestamp, row in data.iterrows():

                records.append({
                    "time": timestamp.isoformat(),
                    "open": row["Open"],
                    "high": row["High"],
                    "low": row["Low"],
                    "close": row["Close"],
                    "volume": row["Volume"],
                    "sma_20": row["SMA_20"],
                    "ema_20": row["EMA_20"],
                    "rsi": row["RSI"],
                    "macd": row["MACD"],
                    "macd_signal": row["MACD_SIGNAL"],
                    "vwap": row["VWAP"]
                })

            return make_json_safe({
                "symbol": candidate,
                "interval": interval,
                "period": period_by_interval[interval],
                "currency": get_currency(candidate),
                "total_records": len(records),
                "data": records,
                "notice": (
                    "Intraday data availability and timestamps depend "
                    "on Yahoo Finance. Some intervals have limited "
                    "historical coverage. VWAP is calculated over "
                    "the returned data window."
                )
            })

        except Exception as error:
            print(f"Intraday error for {candidate}: {error}")

    raise HTTPException(
        status_code=404,
        detail=(
            f"Intraday data unavailable for {symbol} "
            f"at interval {interval}."
        )
    )


# ==================================================
# CANDLESTICK PATTERNS API
# ==================================================

@app.get("/api/patterns/{symbol}")
def get_candlestick_patterns(symbol: str):

    symbol = validate_symbol(symbol)

    resolved_symbol, data = fetch_stock_history(
        symbol,
        period="1y"
    )

    patterns = detect_candlestick_patterns(data)

    return make_json_safe({
        "symbol": resolved_symbol,
        "total_patterns": len(patterns),
        "patterns": patterns,
        "notice": (
            "Patterns are heuristic interpretations of historical "
            "candles. They are not guaranteed trading signals."
        )
    })


# ==================================================
# GLOBAL COMPANY SEARCH
# ==================================================

@app.get("/api/search")
def search_stocks(
    q: str = Query(..., min_length=1, max_length=80),
    country: str = Query(default="", max_length=80),
    state: str = Query(default="", max_length=80),
    city: str = Query(default="", max_length=80)
):

    query = q.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Enter a company name or stock symbol."
        )

    try:

        search = yf.Search(
            query,
            max_results=25,
            news_count=0
        )

        results = []

        for item in search.quotes or []:

            quote_type = item.get("quoteType", "")

            if quote_type not in ["EQUITY", "ETF"]:
                continue

            stock_symbol = item.get("symbol")

            if not stock_symbol:
                continue

            info = get_company_info(stock_symbol)

            company = {
                "symbol": stock_symbol,
                "name": (
                    item.get("longname")
                    or item.get("shortname")
                    or info.get("longName")
                    or stock_symbol
                ),
                "exchange": (
                    item.get("exchDisp")
                    or item.get("exchange")
                    or "Unknown"
                ),
                "type": quote_type,
                "city": info.get("city", ""),
                "state": info.get("state", ""),
                "country": info.get("country", ""),
                "sector": info.get("sector", ""),
                "industry": info.get("industry", "")
            }

            if country and country.lower() not in company["country"].lower():
                continue

            if state and state.lower() not in company["state"].lower():
                continue

            if city and city.lower() not in company["city"].lower():
                continue

            results.append(company)

        return {
            "query": query,
            "total_results": len(results),
            "filters": {
                "country": country,
                "state": state,
                "city": city
            },
            "results": results,
            "notice": (
                "Location filters use company headquarters information "
                "available from Yahoo Finance. Results are not a "
                "complete directory of all listed companies."
            )
        }

    except Exception as error:

        print(f"Search error: {error}")

        raise HTTPException(
            status_code=502,
            detail="Stock search provider is temporarily unavailable."
        )


# ==================================================
# COMPANY PROFILE API
# ==================================================

@app.get("/api/company/{symbol}")
def get_company_profile(symbol: str):

    symbol = validate_symbol(symbol)

    try:

        resolved_symbol, _ = fetch_stock_history(
            symbol,
            period="5d"
        )

        info = get_company_info(resolved_symbol)

        response = {
            "symbol": resolved_symbol,
            "name": (
                info.get("longName")
                or info.get("shortName")
                or resolved_symbol
            ),
            "sector": info.get("sector", "Not available"),
            "industry": info.get("industry", "Not available"),
            "country": info.get("country", ""),
            "state": info.get("state", ""),
            "city": info.get("city", ""),
            "website": info.get("website", ""),
            "description": (
                info.get("longBusinessSummary")
                or "Company description is not available."
            ),
            "employees": info.get("fullTimeEmployees"),
            "market_cap": info.get("marketCap"),
            "currency": (
                info.get("currency")
                or get_currency(resolved_symbol)
            ),
            "exchange": (
                info.get("fullExchangeName")
                or info.get("exchange")
                or "Not available"
            ),
            "pe_ratio": info.get("trailingPE"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow")
        }

        return make_json_safe(response)

    except HTTPException:
        raise

    except Exception as error:

        print(f"Company profile error: {error}")

        raise HTTPException(
            status_code=502,
            detail=f"Company information unavailable for {symbol}."
        )
