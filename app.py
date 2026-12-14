import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & HEADER
# ---------------------------------------------------------
st.set_page_config(
    page_title="Options & Earnings Volatility Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Options Chain & Earnings Volatility Analytics Dashboard")
st.caption("Built by Shrushti Soni | Equity Research, Derivatives & Market Analytics")

# ---------------------------------------------------------
# 2. BLACK-SCHOLES & GREEKS ENGINE
# ---------------------------------------------------------
def black_scholes_greeks(S, K, T, r, sigma, option_type="Call"):
    T = max(T, 1e-5)
    sigma = max(sigma, 1e-5)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "Call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1
        theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                 + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365

    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = (S * norm.pdf(d1) * np.sqrt(T)) / 100  # per 1% change in IV

    return {
        "Price": round(price, 2),
        "Delta": round(delta, 4),
        "Gamma": round(gamma, 5),
        "Theta (Daily)": round(theta, 2),
        "Vega (1% IV)": round(vega, 2)
    }

# ---------------------------------------------------------
# 3. SAMPLE DATA GENERATOR (NIFTY / INFOSYS PRESETS)
# ---------------------------------------------------------
def get_sample_chain(ticker):
    if ticker == "NIFTY 50 (Sample)":
        spot = 24250.0
        strikes = np.arange(23500, 25050, 100)
        step = 100
    else:  # Infosys Ltd (INFY)
        spot = 1860.0
        strikes = np.arange(1720, 2020, 20)
        step = 20

    np.random.seed(42 if "NIFTY" in ticker else 99)
    call_oi, put_oi, call_chg, put_chg, call_ltp, put_ltp, call_iv, put_iv = ([] for _ in range(8))

    for k in strikes:
        dist = (k - spot) / step
        # Realistic OI clustering near ATM and round resistance/support levels
        c_oi = int(max(1500, (18000 - abs(dist - 2.5) * 1800) + np.random.randint(-1200, 2500)))
        p_oi = int(max(1500, (19000 - abs(dist + 2.5) * 1800) + np.random.randint(-1200, 2500)))
        c_chg = int(np.random.randint(-1500, 3500))
        p_chg = int(np.random.randint(-1500, 3800))

        iv_base = 0.145 if "NIFTY" in ticker else 0.24
        smile = 0.004 * (dist ** 2)
        c_iv = round((iv_base + smile) * 100, 2)
        p_iv = round((iv_base + smile + 0.005) * 100, 2)

        c_price = black_scholes_greeks(spot, k, 7/365, 0.065, c_iv/100, "Call")["Price"]
        p_price = black_scholes_greeks(spot, k, 7/365, 0.065, p_iv/100, "Put")["Price"]

        call_oi.append(c_oi)
        put_oi.append(p_oi)
        call_chg.append(c_chg)
        put_chg.append(p_chg)
        call_ltp.append(c_price)
        put_ltp.append(p_price)
        call_iv.append(c_iv)
        put_iv.append(p_iv)

    df = pd.DataFrame({
        "Strike": strikes,
        "Call_OI": call_oi,
        "Call_Chg_OI": call_chg,
        "Call_IV": call_iv,
        "Call_LTP": call_ltp,
        "Put_LTP": put_ltp,
        "Put_IV": put_iv,
        "Put_Chg_OI": put_chg,
        "Put_OI": put_oi
    })
    return spot, df

def calculate_max_pain(df):
    strikes = df["Strike"].values
    pains = []
    for expiry_price in strikes:
        call_loss = np.sum(np.maximum(0, expiry_price - strikes) * df["Call_OI"].values)
        put_loss = np.sum(np.maximum(0, strikes - expiry_price) * df["Put_OI"].values)
        pains.append(call_loss + put_loss)
    return strikes[np.argmin(pains)]

# ---------------------------------------------------------
# 4. SIDEBAR CONTROLS
# ---------------------------------------------------------
st.sidebar.header("⚙️ Dashboard Controls")
data_mode = st.sidebar.radio(
    "Select Data Source",
    ["NIFTY 50 (Sample)", "Infosys Ltd - INFY (Sample)", "Upload Custom Option Chain CSV"]
)

if data_mode == "Upload Custom Option Chain CSV":
    st.sidebar.info("Upload a CSV with columns: Strike, Call_OI, Call_Chg_OI, Call_IV, Call_LTP, Put_LTP, Put_IV, Put_Chg_OI, Put_OI")
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    spot_price = st.sidebar.number_input("Current Spot Price", value=24250.0, step=10.0)
    if uploaded_file is not None:
        chain_df = pd.read_csv(uploaded_file)
    else:
        spot_price, chain_df = get_sample_chain("NIFTY 50 (Sample)")
else:
    spot_price, chain_df = get_sample_chain(data_mode)

# ---------------------------------------------------------
# 5. TOP KPI METRICS (OI, PCR, MAX PAIN, IMPLIED MOVE)
# ---------------------------------------------------------
total_call_oi = chain_df["Call_OI"].sum()
total_put_oi = chain_df["Put_OI"].sum()
pcr = round(total_put_oi / max(total_call_oi, 1), 2)
max_pain = calculate_max_pain(chain_df)

# ATM Straddle & Implied Move
atm_idx = (chain_df["Strike"] - spot_price).abs().idxmin()
atm_strike = chain_df.loc[atm_idx, "Strike"]
atm_straddle = chain_df.loc[atm_idx, "Call_LTP"] + chain_df.loc[atm_idx, "Put_LTP"]
implied_move_pct = round((atm_straddle / spot_price) * 100, 2)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Spot Price", f"₹{spot_price:,.1f}")
col2.metric("Put-Call Ratio (PCR)", f"{pcr}", delta="Bullish Bias" if pcr > 1.0 else "Bearish/Cautious")
col3.metric("Max Pain Strike", f"₹{max_pain:,.0f}")
col4.metric("ATM Straddle Price", f"₹{atm_straddle:,.1f}")
col5.metric("Implied Move (±)", f"±{implied_move_pct}%", f"±₹{atm_straddle:,.0f}")

st.divider()

# ---------------------------------------------------------
# 6. TABS FOR RESEARCH & TRADING WORKFLOWS
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Option Chain & OI Walls",
    "🧮 Black-Scholes & Greeks Calculator",
    "🎯 Strategy Payoff Simulator"
])

# --- TAB 1: OI & IV CHARTS ---
with tab1:
    st.subheader("Strike-Wise Open Interest (Support & Resistance)")
    fig_oi = go.Figure()
    fig_oi.add_trace(go.Bar(
        x=chain_df["Strike"], y=chain_df["Call_OI"],
        name="Call OI (Resistance)", marker_color="#EF553B"
    ))
    fig_oi.add_trace(go.Bar(
        x=chain_df["Strike"], y=chain_df["Put_OI"],
        name="Put OI (Support)", marker_color="#00CC96"
    ))
    fig_oi.add_vline(x=spot_price, line_dash="dash", line_color="yellow", annotation_text="Spot")
    fig_oi.update_layout(barmode="group", xaxis_title="Strike Price", yaxis_title="Open Interest (Contracts)", height=420)
    st.plotly_chart(fig_oi, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Change in Open Interest (Fresh Buildup)")
        fig_chg = go.Figure()
        fig_chg.add_trace(go.Bar(x=chain_df["Strike"], y=chain_df["Call_Chg_OI"], name="Call Chg OI", marker_color="#FFA15A"))
        fig_chg.add_trace(go.Bar(x=chain_df["Strike"], y=chain_df["Put_Chg_OI"], name="Put Chg OI", marker_color="#19D3F3"))
        fig_chg.update_layout(barmode="group", height=320)
        st.plotly_chart(fig_chg, use_container_width=True)

    with c_right:
        st.subheader("Implied Volatility (IV) Smile")
        fig_iv = go.Figure()
        fig_iv.add_trace(go.Scatter(x=chain_df["Strike"], y=chain_df["Call_IV"], mode="lines+markers", name="Call IV (%)"))
        fig_iv.add_trace(go.Scatter(x=chain_df["Strike"], y=chain_df["Put_IV"], mode="lines+markers", name="Put IV (%)"))
        fig_iv.update_layout(yaxis_title="Implied Volatility (%)", height=320)
        st.plotly_chart(fig_iv, use_container_width=True)

    with st.expander("View Full Option Chain Table"):
        st.dataframe(chain_df, use_container_width=True)

# --- TAB 2: BLACK-SCHOLES & GREEKS ---
with tab2:
    st.subheader("Black-Scholes Option Pricing & Sensitivity Engine")
    g1, g2, g3 = st.columns(3)
    with g1:
        bs_spot = st.number_input("Spot Price (S)", value=float(spot_price), step=10.0)
        bs_strike = st.number_input("Strike Price (K)", value=float(atm_strike), step=10.0)
    with g2:
        bs_dte = st.slider("Days to Expiry (DTE)", min_value=1, max_value=90, value=14)
        bs_iv = st.slider("Implied Volatility (%)", min_value=5.0, max_value=80.0, value=18.0, step=0.5)
    with g3:
        bs_rf = st.number_input("Risk-Free Rate (%)", value=6.5, step=0.1)
        bs_type = st.selectbox("Option Type", ["Call", "Put"])

    greeks = black_scholes_greeks(bs_spot, bs_strike, bs_dte / 365.0, bs_rf / 100.0, bs_iv / 100.0, bs_type)
    st.markdown("#### Theoretical Value & Greeks")
    gk_cols = st.columns(5)
    for idx, (k, v) in enumerate(greeks.items()):
        gk_cols[idx].metric(k, v)

# --- TAB 3: STRATEGY PAYOFF SIMULATOR ---
with tab3:
    st.subheader("Multi-Leg Strategy Payoff at Expiry")
    strategy = st.selectbox(
        "Select Strategy Setup",
        ["Long Straddle (Earnings Volatility Play)", "Bull Call Spread (Moderately Bullish)", "Bear Put Spread (Moderately Bearish)"]
    )

    step_size = float(chain_df["Strike"].iloc[1] - chain_df["Strike"].iloc[0])
    s_range = np.linspace(spot_price * 0.90, spot_price * 1.10, 150)

    if strategy == "Long Straddle (Earnings Volatility Play)":
        k1 = atm_strike
        prem = atm_straddle
        payoff = np.maximum(0, s_range - k1) + np.maximum(0, k1 - s_range) - prem
        desc = f"Buy {k1} Call + Buy {k1} Put | Net Debit: ₹{prem:,.1f} | Breakevens: ₹{k1 - prem:,.0f} & ₹{k1 + prem:,.0f}"
Use code with caution.
elif strategy == "Bull Call Spread (Moderately Bullish)":
k_long = atm_strike
k_short = atm_strike + 2 * step_size
c_long = chain_df.loc[chain_df["Strike"] == k_long, "Call_LTP"].values[0]
c_short = chain_df.loc[chain_df["Strike"] == k_short, "Call_LTP"].values[0]
net_debit = max(c_long - c_short, 1.0)
payoff = np.maximum(0, s_range - k_long) - np.maximum(0, s_range - k_short) - net_debit
desc = f"Buy {k_long} Call + Sell {k_short} Call | Net Debit: ₹{net_debit:,.1f} | Max Profit: ₹{(k_short - k_long - net_debit):,.1f}"
else:
k_long = atm_strike
k_short = atm_strike - 2 * step_size
p_long = chain_df.loc[chain_df["Strike"] == k_long, "Put_LTP"].values[0]
p_short = chain_df.loc[chain_df["Strike"] == k_short, "Put_LTP"].values[0]
net_debit = max(p_long - p_short, 1.0)
payoff = np.maximum(0, k_long - s_range) - np.maximum(0, k_short - s_range) - net_debit
desc = f"Buy {k_long} Put + Sell {k_short} Put | Net Debit: ₹{net_debit:,.1f} | Max Profit: ₹{(k_long - k_short - net_debit):,.1f}"
st.info(desc)
fig_payoff = go.Figure()
fig_payoff.add_trace(go.Scatter(x=s_range, y=payoff, mode="lines", name="Expiry P&L", line=dict(color="#00CC96", width=3)))
fig_payoff.add_hline(y=0, line_dash="dash", line_color="white")
fig_payoff.add_vline(x=spot_price, line_dash="dot", line_color="yellow", annotation_text="Current Spot")
fig_payoff.update_layout(xaxis_title="Underlying Spot Price at Expiry (₹)", yaxis_title="Profit / Loss per Share (₹)", height=400)
st.plotly_chart(fig_payoff, use_container_width=True)
