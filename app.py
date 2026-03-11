import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.title("📈 AI Trading Dashboard")

# -----------------------------
# Stock Selection
# -----------------------------
ticker = st.selectbox("Select Stock", ["AAPL","MSFT","TSLA","GOOGL","AMZN"])

data = yf.download(ticker, period="1y")

# Fix MultiIndex
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# -----------------------------
# Live Price
# -----------------------------
latest_price = data["Close"].iloc[-1]

st.metric("💰 Live Price", f"${latest_price:.2f}")

# -----------------------------
# Moving Average
# -----------------------------
data["MA20"] = data["Close"].rolling(20).mean()
data["MA50"] = data["Close"].rolling(50).mean()

# -----------------------------
# Buy / Sell Signals
# -----------------------------
data["Signal"] = 0
data.loc[data["MA20"] > data["MA50"], "Signal"] = 1
data.loc[data["MA20"] < data["MA50"], "Signal"] = -1

data["Buy"] = np.where((data["Signal"] == 1) & (data["Signal"].shift(1) != 1), data["Close"], np.nan)
data["Sell"] = np.where((data["Signal"] == -1) & (data["Signal"].shift(1) != -1), data["Close"], np.nan)

# -----------------------------
# Chart with Buy/Sell
# -----------------------------
st.subheader("📊 Price Chart with Signals")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=data.index,
    y=data["Close"],
    mode="lines",
    name="Close Price"
))

fig.add_trace(go.Scatter(
    x=data.index,
    y=data["MA20"],
    mode="lines",
    name="MA20"
))

fig.add_trace(go.Scatter(
    x=data.index,
    y=data["MA50"],
    mode="lines",
    name="MA50"
))

fig.add_trace(go.Scatter(
    x=data.index,
    y=data["Buy"],
    mode="markers",
    marker=dict(color="green", size=10),
    name="Buy Signal"
))

fig.add_trace(go.Scatter(
    x=data.index,
    y=data["Sell"],
    mode="markers",
    marker=dict(color="red", size=10),
    name="Sell Signal"
))

st.plotly_chart(fig)

# -----------------------------
# RSI
# -----------------------------
delta = data["Close"].diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()

rs = avg_gain / avg_loss
data["RSI"] = 100 - (100/(1+rs))

st.subheader("📊 RSI Indicator")
st.line_chart(data["RSI"])

# -----------------------------
# MACD
# -----------------------------
exp1 = data["Close"].ewm(span=12).mean()
exp2 = data["Close"].ewm(span=26).mean()

data["MACD"] = exp1-exp2
data["Signal_Line"] = data["MACD"].ewm(span=9).mean()

st.subheader("📊 MACD Indicator")
st.line_chart(data[["MACD","Signal_Line"]])

# -----------------------------
# AI Prediction
# -----------------------------
# -----------------------------
# AI Price Prediction
# -----------------------------

st.subheader("🤖 AI Price Prediction")

df = data.dropna()

# Check if enough data
if len(df) < 10:

    st.warning("Not enough data for prediction")

else:

    df["Days"] = np.arange(len(df))

    X = df[["Days"]]
    y = df["Close"]

    model = LinearRegression()

    model.fit(X, y)

    future = np.array([[len(df) + 1]])

    prediction = model.predict(future)

    st.success(f"Predicted Next Day Price: ${prediction[0]:.2f}")
# -----------------------------
# Data Table
# -----------------------------
st.subheader("📋 Latest Stock Data")

st.dataframe(data.tail())