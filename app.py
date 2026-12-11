import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data import download_stock_data
from src.features import make_features
from src.model import compare_models, fit_best_model, forecast_future

# ------------------------------------------------------------
# StockIQ | Responsive financial analytics website
# ------------------------------------------------------------
st.set_page_config(
    page_title="StockIQ | Financial Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
      --bg: #07111f;
      --panel: #0d1a2b;
      --panel2: #102138;
      --border: rgba(125, 160, 195, .16);
      --muted: #8fa6bf;
      --text: #e8f1fb;
      --cyan: #48e0d0;
      --green: #31d6a0;
      --red: #ff6b83;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
      background:
        radial-gradient(ellipse at 20% 0%, rgba(19, 77, 112, .20), transparent 38%),
        radial-gradient(ellipse at 90% 90%, rgba(0, 160, 145, .10), transparent 35%),
        var(--bg);
      color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(7,17,31,.88); }
    [data-testid="stSidebar"] {
      background: #091626;
      border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] * { color: #dce9f7; }
    .block-container { padding-top: 1.15rem; padding-bottom: 2rem; max-width: 1600px; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; color: var(--text); }
    h1 { font-size: 1.65rem !important; letter-spacing: -.04em; }
    h2 { font-size: 1.15rem !important; }
    h3 { font-size: 1rem !important; }
    p, label, span { color: inherit; }
    .topbar {
      display:flex; align-items:center; justify-content:space-between; gap:1rem;
      background: linear-gradient(105deg, rgba(18,36,57,.98), rgba(9,22,39,.95));
      border:1px solid var(--border); border-radius:17px; padding:14px 19px;
      margin-bottom:18px; box-shadow: 0 12px 35px rgba(0,0,0,.18);
    }
    .brand { font-family:'Space Grotesk',sans-serif; font-size:1.28rem; font-weight:700; color:#f4f8ff; }
    .brand small { display:block; font-family:'DM Sans',sans-serif; color:var(--muted); font-size:.72rem; font-weight:400; margin-top:2px; }
    .status {
      border:1px solid rgba(72,224,208,.22); color:#8ef4e5; background:rgba(30,180,160,.09);
      border-radius:999px; padding:6px 11px; font-size:.72rem; white-space:nowrap;
    }
    .panel {
      background:linear-gradient(145deg, rgba(17,35,57,.96), rgba(10,25,43,.96));
      border:1px solid var(--border); border-radius:14px; padding:15px 16px;
      box-shadow:0 10px 28px rgba(0,0,0,.13); min-height:100%;
    }
    .panel-label { color:#9bb0c8; font-size:.76rem; margin-bottom:7px; }
    .panel-value { color:#f3f8ff; font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.48rem; letter-spacing:-.04em; }
    .positive { color:var(--green); font-size:.78rem; font-weight:600; margin-top:4px; }
    .negative { color:var(--red); font-size:.78rem; font-weight:600; margin-top:4px; }
    .muted { color:var(--muted); font-size:.76rem; }
    .section-head { display:flex; justify-content:space-between; align-items:center; margin: 5px 0 10px; }
    .section-head h3 { margin:0; }
    .pill { border:1px solid var(--border); border-radius:999px; padding:4px 9px; color:#9fb5cc; font-size:.68rem; }
    div[data-testid="stMetric"] {
      background:linear-gradient(145deg, #12253b, #0c1b2d);
      border:1px solid var(--border); border-radius:12px; padding:12px 14px;
    }
    [data-testid="stMetricLabel"] { color:#9bb0c8 !important; font-size:.76rem !important; }
    [data-testid="stMetricValue"] { color:#f2f7ff !important; font-family:'Space Grotesk',sans-serif; }
    [data-testid="stMetricDelta"] { font-size:.75rem !important; }
    div.stButton > button, div.stDownloadButton > button {
      border-radius:9px; border:1px solid rgba(72,224,208,.28);
      background:linear-gradient(100deg, #0e8f91, #176e91); color:white; font-weight:600;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover { border-color:#48e0d0; color:white; }
    [data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:10px; }
    .footnote { color:#8198b2; font-size:.7rem; line-height:1.5; }
    @media (max-width: 760px) {
      .topbar { align-items:flex-start; flex-direction:column; }
      .brand { font-size:1.1rem; }
      .panel-value { font-size:1.2rem; }
      .block-container { padding-left: .8rem; padding-right: .8rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(7,17,31,0.2)",
    font=dict(color="#a9bdd2", family="DM Sans"),
    margin=dict(l=8, r=8, t=36, b=8),
    xaxis=dict(showgrid=False, zeroline=False, color="#829ab4"),
    yaxis=dict(showgrid=True, gridcolor="rgba(128,160,190,.12)", zeroline=False, color="#829ab4"),
    hovermode="x unified",
    legend=dict(orientation="h", y=1.12, x=0),
)

# Header bar
st.markdown(
    """
    <div class="topbar">
      <div class="brand">StockIQ <small>Financial Analytics Dashboard · AI Stock Research Workspace</small></div>
      <div style="display:flex;gap:9px;align-items:center;flex-wrap:wrap">
        <span class="status">● Market data</span>
        <span class="pill">Yahoo Finance source</span>
        <span class="pill">Machine learning enabled</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar controls
with st.sidebar:
    st.markdown("## StockIQ")
    st.caption("ANALYSIS CONTROLS")
    ticker = st.text_input("Stock symbol", value="TCS.NS", help="Examples: TCS.NS, INFY.NS, RELIANCE.NS, AAPL").strip().upper()
    period = st.selectbox("Historical range", ["1y", "2y", "5y", "10y"], index=2)
    forecast_days = st.slider("Forecast horizon", 1, 15, 5, help="Number of approximate future business days")
    test_fraction = st.slider("Test data fraction", 0.10, 0.30, 0.20, 0.05)
    run = st.button("↻  Refresh analysis", type="primary", use_container_width=True)
    st.divider()
    st.markdown("**Quick symbols**")
    for symbol, company in [
        ("TCS.NS", "Tata Consultancy Services"),
        ("INFY.NS", "Infosys"),
        ("RELIANCE.NS", "Reliance Industries"),
        ("HDFCBANK.NS", "HDFC Bank"),
        ("AAPL", "Apple"),
    ]:
        st.caption(f"`{symbol}` · {company}")
    st.divider()
    st.markdown('<div class="footnote">Market data is provided by Yahoo Finance when requested. This application does not use a WebSocket or guarantee real-time streaming.</div>', unsafe_allow_html=True)

if run:
    if not ticker:
        st.error("Enter a valid stock symbol.")
        st.stop()
    try:
        with st.spinner(f"Loading historical data for {ticker}..."):
            prices = download_stock_data(ticker, period)
        if len(prices) < 80:
            st.error("Not enough observations. Please choose a longer historical range.")
            st.stop()
        features = make_features(prices)
        with st.spinner("Training and evaluating machine-learning models..."):
            comparison, evaluation = compare_models(features, test_fraction)
            ml_rows = evaluation[evaluation["Model"] != "Persistence Baseline"]
            best_name = ml_rows.iloc[0]["Model"]
            model = fit_best_model(best_name, features)
            forecast = forecast_future(model, prices, forecast_days)

        st.session_state["stockiq_result"] = {
            "ticker": ticker, "period": period, "prices": prices,
            "comparison": comparison, "evaluation": evaluation,
            "best_name": best_name, "forecast": forecast,
        }
    except Exception as exc:
        st.error(f"Could not load this analysis: {exc}")
        st.caption("Check your internet connection and verify the ticker symbol on Yahoo Finance.")

data = st.session_state.get("stockiq_result")
if data and data["ticker"] != ticker:
    st.info("Settings changed. Select **Refresh analysis** to load the new stock.")
    data = None

if data:
    prices = data["prices"]
    comparison = data["comparison"]
    evaluation = data["evaluation"]
    forecast = data["forecast"]
    close = prices["Close"].astype(float)
    latest = float(close.iloc[-1])
    previous = float(close.iloc[-2])
    change_pct = ((latest - previous) / previous * 100) if previous else 0
    first_estimate = float(forecast["Predicted_Close"].iloc[0])
    estimate_pct = ((first_estimate - latest) / latest * 100) if latest else 0
    high = float(close.tail(252).max())
    low = float(close.tail(252).min())
    volume_text = "Not available in this project dataset"

    st.markdown('<div class="section-head"><h3>Key performance indicators</h3><span class="pill">Last downloaded session</span></div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Latest adjusted close", f"{latest:,.2f}", f"{change_pct:+.2f}%")
    b.metric("AI next-session estimate", f"{first_estimate:,.2f}", f"{estimate_pct:+.2f}% vs latest")
    c.metric("252-session high", f"{high:,.2f}")
    d.metric("252-session low", f"{low:,.2f}")

    left, right = st.columns([1.65, 1], gap="medium")
    with left:
        st.markdown('<div class="section-head"><h3>Live portfolio chart</h3><span class="pill">Historical price trend</span></div>', unsafe_allow_html=True)
        chart = go.Figure()
        chart.add_trace(go.Scatter(
            x=prices.index, y=prices["Close"], name="Adjusted close",
            mode="lines", line=dict(color="#47e1d1", width=2.2),
            fill="tozeroy", fillcolor="rgba(35,205,190,.13)"
        ))
        chart.update_layout(**PLOT_LAYOUT, height=340, title=f"{data['ticker']} · Adjusted closing price")
        chart.update_yaxes(title="Price")
        st.plotly_chart(chart, use_container_width=True)

    with right:
        st.markdown('<div class="section-head"><h3>Model KPIs</h3><span class="pill">Holdout test</span></div>', unsafe_allow_html=True)
        best_row = evaluation[evaluation["Model"] == data["best_name"]].iloc[0]
        st.metric("Selected ML model", data["best_name"])
        k1, k2 = st.columns(2)
        k1.metric("RMSE", f"{best_row['RMSE']:.3f}")
        k2.metric("MAE", f"{best_row['MAE']:.3f}")
        k3, k4 = st.columns(2)
        k3.metric("R² score", f"{best_row['R2']:.3f}")
        k4.metric("Data points", f"{len(prices):,}")
        st.markdown('<div class="footnote">Model scores are measured on later unseen dates. A lower MAE/RMSE is better; R² may be negative.</div>', unsafe_allow_html=True)

    st.markdown("---")
    lower_left, lower_mid, lower_right = st.columns([1.5, 1, 1.1], gap="medium")
    with lower_left:
        st.markdown('<div class="section-head"><h3>Actual vs AI prediction</h3><span class="pill">Test period</span></div>', unsafe_allow_html=True)
        pred = go.Figure()
        pred.add_trace(go.Scatter(x=comparison.index, y=comparison["Actual"], name="Actual", mode="lines", line=dict(color="#4ce3d2", width=2)))
        pred.add_trace(go.Scatter(x=comparison.index, y=comparison["Predicted"], name="AI prediction", mode="lines", line=dict(color="#e8b45b", width=1.8, dash="dot")))
        pred.update_layout(**PLOT_LAYOUT, height=285)
        st.plotly_chart(pred, use_container_width=True)

    with lower_mid:
        st.markdown('<div class="section-head"><h3>Model comparison</h3><span class="pill">RMSE</span></div>', unsafe_allow_html=True)
        st.dataframe(
            evaluation[["Model", "RMSE", "MAE"]].style.format({"RMSE": "{:.2f}", "MAE": "{:.2f}"}),
            use_container_width=True, hide_index=True
        )
        st.markdown('<div class="footnote">Includes a simple persistence baseline and two machine-learning models.</div>', unsafe_allow_html=True)

    with lower_right:
        st.markdown('<div class="section-head"><h3>Forecast preview</h3><span class="pill">AI estimate</span></div>', unsafe_allow_html=True)
        st.dataframe(forecast.head(6).style.format({"Predicted_Close": "{:,.2f}"}), use_container_width=True)
        st.download_button(
            "↓ Download forecast",
            data=forecast.to_csv().encode("utf-8"),
            file_name=f"{data['ticker'].lower().replace('.', '_')}_forecast.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("---")
    with st.expander("View historical data and test predictions"):
        t1, t2 = st.tabs(["Historical prices", "Test predictions"])
        with t1:
            st.dataframe(prices, use_container_width=True)
            st.download_button("Download historical CSV", prices.to_csv().encode("utf-8"), "historical_prices.csv", "text/csv")
        with t2:
            st.dataframe(comparison, use_container_width=True)
            st.download_button("Download test predictions CSV", comparison.to_csv().encode("utf-8"), "test_predictions.csv", "text/csv")

    st.caption(
        f"Last available observation: {prices.index[-1].date()} · Data source: Yahoo Finance · "
        "Forecast dates use business-day approximations and do not account for exchange holidays."
    )
else:
    st.markdown(
        """
        <div class="panel">
          <h2>Welcome to your StockIQ workspace</h2>
          <p style="color:#9bb0c8">Choose a stock symbol from the left panel and click <b>Refresh analysis</b> to populate your financial analytics dashboard.</p>
          <p style="color:#9bb0c8">The dashboard will display market KPIs, historical price movement, model performance, actual-versus-predicted charts and future estimates.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footnote" style="text-align:center;padding:24px 0 5px">StockIQ · Educational AI/ML project · Historical patterns do not guarantee future returns. Not investment advice.</div>',
    unsafe_allow_html=True,
)
