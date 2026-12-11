# Stock Price Prediction AI

🚀 **Live Website:** https://stockiq-website.onrender.com/

Explore AI-powered stock analysis, historical charts,
technical indicators and stock price predictions.

An intermediate, end-to-end Python + Machine Learning portfolio project with a responsive dark financial analytics website built in Streamlit. It downloads historical stock data, engineers time-aware features, compares machine-learning models, evaluates them on later unseen dates, and displays results in an interactive Streamlit dashboard.

> **Important:** This is an educational demonstration, not financial advice or a trading system. Model estimates are uncertain and are not guaranteed future prices.

## Features

- Download daily adjusted closing prices from Yahoo Finance using `yfinance`
- User-selectable ticker and historical period
- Leakage-aware lag and rolling-statistic features
- Chronological train/test split (no random shuffling)
- Compare a persistence baseline, Linear Regression, and Random Forest
- Evaluate with MAE, RMSE, and R²
- Recursively estimate future business-day closing prices
- Dark, responsive financial analytics dashboard inspired by the supplied reference design
- Interactive Plotly charts
- Download forecast and test-prediction CSV files

## Project structure

```text
stock_price_prediction_ai/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   └── visuals.py
├── tests/
│   └── test_features.py
└── outputs/                 # optional; generated exports can be saved here
```

## Requirements

- Python 3.10 or newer recommended
- Internet connection to retrieve market data
- VS Code or another Python IDE

## Setup and run

### Windows PowerShell

```powershell
# 1. Open this project folder in VS Code, then open Terminal
py -m venv .venv

# 2. Activate the environment
.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, use:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
# .venv\Scripts\Activate.ps1

# 3. Install packages
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Start the dashboard
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open it in your browser.

## Try these tickers

| Company | Yahoo Finance ticker |
|---|---|
| Tata Consultancy Services | `TCS.NS` |
| Infosys | `INFY.NS` |
| Reliance Industries | `RELIANCE.NS` |
| HDFC Bank | `HDFCBANK.NS` |
| Apple | `AAPL` |

Yahoo Finance symbols can change. If a symbol returns no data, verify the ticker on Yahoo Finance.

## How the project works

### 1. Data collection

`src/data.py` calls `yf.download()` for daily historical data. `auto_adjust=True` requests adjusted OHLC values, and the project uses the adjusted `Close` series. The data is cleaned, sorted, and checked for missing values.

### 2. Feature engineering

`src/features.py` creates features from information available before the target trading session:

- `lag_1`: previous session's close
- `lag_2`: close two sessions earlier
- `lag_3`: close three sessions earlier
- `lag_5`: close five sessions earlier
- `mean_5`: average close over the previous five sessions
- `mean_10`: average close over the previous ten sessions
- `volatility_5`: standard deviation over the previous five sessions

The features are shifted before calculating rolling statistics. This avoids using the target day's closing price as an input to predict itself.

### 3. Train/test split

The dataset is split in date order. Earlier rows train the models; later rows evaluate them. Random shuffling is intentionally avoided because it can leak future information into training.

### 4. Model comparison

The application evaluates:

- **Persistence baseline:** predicts the next close will equal the previous close. This is a useful simple benchmark.
- **Linear Regression:** fits a linear relationship between engineered features and the closing price.
- **Random Forest Regressor:** combines decision trees to model nonlinear relationships.

Metrics:

- **MAE:** average absolute prediction error; lower is better.
- **RMSE:** square root of mean squared error; lower is better and larger errors are penalized more.
- **R²:** proportion of target variance explained relative to a mean predictor; closer to 1 is generally better, and it can be negative.

The model with the lowest test RMSE among the two ML models is selected for the test prediction chart and future estimate. The baseline is shown for context.

### 5. Future forecast

The selected ML model is refitted on all labeled historical feature rows. Forecasting is recursive: a predicted close is appended to the price history and used to construct features for the next forecast step.

Dates use pandas business days as an approximation. Exchange holidays are not accounted for.

### 6. Dashboard

`app.py` connects the modules and renders:
- Latest adjusted close
- First future estimate
- Historical price chart
- Model comparison metrics
- Actual versus predicted test chart
- Future estimates table and CSV downloads

## Run the test

```bash
pytest -q
```

## Suggested GitHub upload

1. Create a new public GitHub repository named `stock-price-prediction-ai`.
2. Open this folder in VS Code.
3. Initialize Git and commit the files:

```bash
git init
git add .
git commit -m "Build Stock Price Prediction AI dashboard"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/stock-price-prediction-ai.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## Resume description

**Stock Price Prediction AI | Python, Pandas, Scikit-learn, yfinance, Streamlit, Plotly**

- Built an interactive stock-price analysis application using Python and Streamlit, retrieving historical market data through Yahoo Finance.
- Engineered lag-based and rolling-statistic features and compared Linear Regression and Random Forest models using a chronological test split.
- Evaluated predictions using MAE, RMSE, and R², benchmarked against a persistence baseline, and implemented recursive multi-day estimates.
- Developed interactive Plotly visualizations and CSV exports for model predictions and future estimates.

Only include performance numbers on your resume after running the project and recording your actual results.

## Limitations and responsible use

- Financial markets are noisy and influenced by news, earnings, rates, macroeconomic conditions, liquidity, and many other variables not included here.
- Historical patterns do not guarantee future performance.
- Recursive errors can compound across forecast steps.
- This project does not model transaction costs, slippage, dividends as cash flows, or portfolio risk.
- The business-day forecast dates do not exclude exchange holidays.
- Do not use the output as the sole basis for trading or investment decisions.

## Ideas for a stronger version

- Add walk-forward validation and hyperparameter tuning.
- Add volume, volatility, and technical indicators with careful leakage controls.
- Add a database to store downloaded data and prediction runs.
- Add model explainability and experiment tracking.
- Deploy the Streamlit app using a cloud hosting service.
