import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import datetime
# Dashboard 
st.set_page_config(
    page_title="Gold Price Predictor",
    page_icon="💰",
    layout="wide"
)

hide_st_style = """
<style>
#MainMenu {visibility: hidden !important;}
footer {visibility: hidden !important;}
header {visibility: hidden !important;}
[data-testid="stHeader"] {display: none !important;}
.stAppDeployButton {display: none !important;}
.viewerBadge_container__1QSob {display: none !important;}
a.header-anchor {display: none !important;}
</style>
"""
st.markdown(hide_st_style, unsafe_allow_html=True)
# to hide standard Streamlit elements (like the footer and deploy button), creating a cleaner, 

st.title("📈 Gold Price Prediction Dashboard")


@st.cache_data(ttl=3600)
def get_latest_data():
    start = "2015-01-01"
    tickers = {
        "Gold": "GC=F", "USD": "DX-Y.NYB", "SP500": "^GSPC",
        "Oil": "CL=F", "VIX": "^VIX", "TNX": "^TNX"
    }

    data_frames = {}
    for name, ticker in tickers.items():
        raw = yf.download(ticker, start=start)
        #Connects to the Yahoo Finance API to pull historical data starting from 2015 for six key tickers (yf.download)
        close_col = [col for col in raw.columns if 'Close' in col]
        data_frames[name] = raw[close_col[0]]

    df = pd.concat(data_frames.values(), axis=1)
    df.columns = data_frames.keys()
    df = df.sort_index().ffill().dropna() #.ffill() to handle missing data caused by different market holidays

    for i in range(1, 8):
        df[f"Gold_lag{i}"] = df["Gold"].shift(i)

    df["Gold_MA7"] = df["Gold"].rolling(7).mean() # Calculates the 7day and 30day moving averages
    df["Gold_MA30"] = df["Gold"].rolling(30).mean()
    df["Gold_std7"] = df["Gold"].rolling(7).std()

    for col in ["Gold", "USD", "SP500", "Oil", "VIX", "TNX"]:
        df[f"{col}_ret"] = df[col].pct_change()

    df["Target"] = df["Gold"].pct_change().shift(-1)

    return df.dropna()


def train_model(df):
    X = df.drop(columns=["Target"])
    y = df["Target"]

    split = "2022-01-01"

    X_train = X[X.index < split]
    X_test = X[X.index >= split]

    y_train = y[y.index < split]
    y_test = y[y.index >= split]

    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('model', XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        ))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_pred = pd.Series(y_pred, index=y_test.index)

    return pipeline, X, y_test, y_pred


try:
    df_full = get_latest_data()
    model, X_all, y_test, y_pred = train_model(df_full)

   
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

  
    gold_prices = df_full["Gold"]
    prev_price = gold_prices.shift(1)

    pred_price_series = prev_price.loc[y_pred.index] * (1 + y_pred)
    actual_price_series = gold_prices.loc[y_pred.index]

    df_compare = pd.DataFrame({
        "Actual": actual_price_series,
        "Predicted": pred_price_series
    }).dropna()


    latest_row = X_all.iloc[-1:]
    last_price = float(df_full["Gold"].iloc[-1])
    last_data_date = df_full.index[-1]

    pred_return = model.predict(latest_row)[0]
    pred_return = np.clip(pred_return, -0.05, 0.05)

    # Date logic
    today = datetime.date.today()
    next_trading_day = today + datetime.timedelta(days=1)
    if next_trading_day.weekday() == 5:
        next_trading_day += datetime.timedelta(days=2)
    elif next_trading_day.weekday() == 6:
        next_trading_day += datetime.timedelta(days=1)

    # Sidebar
    st.sidebar.header("🗓️ Prediction Settings")
    user_date = st.sidebar.date_input(
        "Select a future date:",
        value=next_trading_day,
        min_value=next_trading_day
    )

    # Projection
    days_diff = (user_date - today).days
    if days_diff <= 0:
        days_diff = 1

    projected_price = last_price * ((1 + pred_return) ** days_diff)
    total_change = ((projected_price / last_price) - 1) * 100

  
    col1, col2, col3 = st.columns(3)

    col1.metric("Market Closed At", f"${last_price:,.2f}", f"Data from: {last_data_date.date()}")
    col2.metric("Projected Price", f"${projected_price:,.2f}")
    col3.metric("Target Date", f"{user_date}", f"{days_diff} day(s) from today")

    st.success(
        f"**Prediction:** For {user_date}, Gold is projected to trade at "
        f"**${projected_price:,.2f}** ({total_change:+.2f}% change)."
    )

  
    st.subheader("📊 Model Performance (Test Set)")

    m1, m2 = st.columns(2)
    m1.metric("MAE (Return)", f"{mae:.6f}")
    m2.metric("RMSE (Return)", f"{rmse:.6f}")

    st.subheader("📊 Actual vs Predicted Gold Price")

    st.line_chart(df_compare.tail(100))

except Exception as e:
    st.error(f"Error loading dashboard: {e}")
