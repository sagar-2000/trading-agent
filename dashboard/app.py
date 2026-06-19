import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import glob
import json

st.set_page_config(page_title="Trading Agent Dashboard", layout="wide")
st.title("Trading Agent — Live Dashboard")

# ── Sidebar Controls ──────────────────────────────────────────────────────────
st.sidebar.header("Controls")
auto_mode = st.sidebar.toggle("Auto Trading", value=False)
kill_switch = st.sidebar.button("KILL SWITCH — Stop All", type="primary")
max_risk = st.sidebar.slider("Max Risk Per Trade (%)", 0.5, 5.0, 2.0, 0.5)
max_daily_loss = st.sidebar.slider("Max Daily Loss (%)", 1.0, 10.0, 5.0, 0.5)

if kill_switch:
    st.sidebar.error("Kill switch activated. Bot stopped.")

# ── Metrics Row ───────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Portfolio Value", "$10,240", "+$240")
col2.metric("Today's P&L", "+$120", "+1.2%")
col3.metric("Open Positions", "2", "")
col4.metric("Win Rate", "58%", "+3%")

# ── Portfolio Chart ───────────────────────────────────────────────────────────
st.subheader("Portfolio Performance")

# Placeholder chart — replace with real data from logs/
dates = pd.date_range("2024-01-01", periods=100)
values = [10000]
for _ in range(99):
    values.append(values[-1] * (1 + (0.002 * (0.5 - __import__("random").random()))))

fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=values, name="Portfolio", line=dict(color="#00cc88")))
fig.update_layout(height=300, margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig, use_container_width=True)

# ── Trade Log ─────────────────────────────────────────────────────────────────
st.subheader("Recent Trades")
sample_trades = pd.DataFrame([
    {"Time": "09:35", "Ticker": "NVDA", "Action": "BUY", "Price": "$875.20", "Shares": 0.023, "P&L": "—"},
    {"Time": "11:02", "Ticker": "NVDA", "Action": "SELL", "Price": "$882.50", "Shares": 0.023, "P&L": "+$0.17"},
    {"Time": "13:15", "Ticker": "AAPL", "Action": "BUY", "Price": "$192.30", "Shares": 0.104, "P&L": "—"},
])
st.dataframe(sample_trades, use_container_width=True)

# ── Risk Status ───────────────────────────────────────────────────────────────
st.subheader("Risk Monitor")
r1, r2, r3 = st.columns(3)
r1.metric("Daily Loss Used", "1.2%", delta_color="inverse")
r2.metric("Positions Open", "2 / 3 max")
r3.metric("Kill Switch", "OFF")
