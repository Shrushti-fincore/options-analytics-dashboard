import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
import plotly.graph_objects as go
import yfinance as yf
from datetime import datetime

# ---------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM FINTECH STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Options & Earnings Volatility Dashboard",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background-color: rgba(28, 31, 38, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 14px 16px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 18px;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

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
    vega = (S * norm.pdf(d1) * np.sqrt(T)) / 100

    return {
        "Price": round(price, 2),
        "Delta": round(delta, 4),
        "Gamma": round(gamma, 5),
        "Theta (Daily)": round(theta, 2),
        "Vega (1% IV)": round(vega, 2)
    }

# ---------------------------------------------------------
# 3. DATA FETCHERS (SAMPLE, LIVE YFINANCE, & CSV)
# ---------------------------------------------------------
def get_sample_chain(ticker):
    if ticker == "NIFTY 50 (Sample)":
        spot = 24250.0
        strikes = np.arange(23500, 25050, 100)
        step = 100
    else:
        spot = 1860.0
        strikes = np.arange(1720, 2020, 20)
        step = 20

    np.random.seed(42 if "NIFTY" in ticker else 99)
    call_oi, put_oi, call_chg, put_chg, call_ltp, put_ltp, call_iv, put_iv = ([] for _ in range(8))

    for k in strikes:
        dist = (k - spot) / step
        c_oi = int(max(1500, (18000 - abs(dist - 2.5) * 1800) + np.random.randint(-1200, 2500)))
        p_oi = int(max(1500, (19000 - abs(dist + 2.5) * 1800) + np.random.randint(-1200, 2500)))
        c_chg = int(np.random.randint(-1500, 3500))
        p_chg = int(np.random.randint(-1500, 3800))

        iv_base = 0.145 if "NIFTY" in ticker else 0.24
        smile = 0.004 * (dist ** 2)
        c_iv = round((iv_base + smile) * 100, 2)
        p_iv = round((iv_base + smile + 0.005) * 100, 2)

        c_price = black_scholes_greeks(spot, k, 7 / 365, 0.065, c_iv / 100, "Call")["Price"]
        p_price = black_scholes_greeks(spot, k, 7 / 365, 0.065, p_iv / 100, "Put")["Price"]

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

@st.cache_data(ttl=300)
def get_live_expiries(symbol):
    tk = yf.Ticker(symbol)
    hist = tk.history(period="5d")
    spot = float(hist["Close"].iloc[-1]) if not hist.empty else None
    expiries = list(tk.options) if tk.options else []
    return spot, expiries

@st.cache_data(ttl=300)
def get_live_chain(symbol, expiry, spot):
    tk = yf.Ticker(symbol)
    opt = tk.option_chain(expiry)
    calls = opt.calls[["strike", "openInterest", "volume", "impliedVolatility", "lastPrice"]].copy()
    puts = opt.puts[["strike", "openInterest", "volume", "impliedVolatility", "lastPrice"]].copy()

    calls.columns = ["Strike", "Call_OI", "Call_Chg_OI", "Call_IV", "Call_LTP"]
    puts.columns = ["Strike", "Put_OI", "Put_Chg_OI", "Put_IV", "Put_LTP"]

    merged = pd.merge(calls, puts, on="Strike", how="inner").fillna(0)
    merged["Call_IV"] = (merged["Call_IV"] * 100).round(2)
    merged["Put_IV"] = (merged["Put_IV"] * 100).round(2)

    merged = merged[(merged["Strike"] >= spot * 0.85) & (merged["Strike"] <= spot * 1.15)].reset_index(drop=True)
    return merged

def calculate_max_pain(df):
    strikes = df["Strike"].values
    pains = []
    for expiry_price in strikes:
        call_loss = np.sum(np.maximum(0, expiry_price - strikes) * df["Call_OI"].values)
        put_loss = np.sum(np.maximum(0, strikes - expiry_price) * df["Put_OI"].values)
        pains.append(call_loss + put_loss)
    return strikes[np.argmin(pains)]

# ---------------------------------------------------------
# 4. SIDEBAR CONTROLS & DATA SYNC STATE
# ---------------------------------------------------------
st.sidebar.header("⚙️ Dashboard Controls")
data_mode = st.sidebar.radio(
    "Select Data Source",
    [
        "NIFTY 50 (Sample)",
        "Infosys Ltd - INFY (Sample)",
        "Live Ticker (Yahoo Finance)",
        "Upload Custom Option Chain CSV"
    ]
)

currency = "₹"
active_label = data_mode
expiry_label = "Weekly / Near-Term Expiry"

if data_mode == "Live Ticker (Yahoo Finance)":
    currency = "$"
    symbol = st.sidebar.text_input("Enter Yahoo Ticker (e.g., INFY, AAPL, NVDA, MSFT)", value="INFY").upper().strip()
    try:
        spot_price, expiries = get_live_expiries(symbol)
        if spot_price and expiries:
            selected_expiry = st.sidebar.selectbox("Select Expiry Date", expiries)
            chain_df = get_live_chain(symbol, selected_expiry, spot_price)
            active_label = f"{symbol} (Live Yahoo Finance)"
            expiry_label = selected_expiry
            if chain_df.empty:
                st.sidebar.warning("No strikes near spot found; showing NIFTY sample.")
                spot_price, chain_df = get_sample_chain("NIFTY 50 (Sample)")
                currency = "₹"
                active_label = "NIFTY 50 (Sample)"
        else:
            st.sidebar.warning("Options data unavailable for this ticker. Showing Infosys sample.")
            spot_price, chain_df = get_sample_chain("Infosys Ltd - INFY (Sample)")
            currency = "₹"
            active_label = "Infosys Ltd - INFY (Sample)"
    except Exception:
        st.sidebar.warning("Could not fetch live feed right now. Showing Infosys sample.")
        spot_price, chain_df = get_sample_chain("Infosys Ltd - INFY (Sample)")
        currency = "₹"
        active_label = "Infosys Ltd - INFY (Sample)"

elif data_mode == "Upload Custom Option Chain CSV":
    _, sample_template = get_sample_chain("NIFTY 50 (Sample)")
    st.sidebar.download_button(
        label="📥 Download Sample CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="sample_option_chain.csv",
        mime="text/csv"
    )
    uploaded_file = st.sidebar.file_uploader("Upload Formatted CSV", type=["csv"])
    spot_price = st.sidebar.number_input("Current Spot Price", value=24250.0, step=10.0)
    if uploaded_file is not None:
        chain_df = pd.read_csv(uploaded_file)
        active_label = f"Custom CSV ({uploaded_file.name})"
    else:
        spot_price, chain_df = get_sample_chain("NIFTY 50 (Sample)")
        active_label = "NIFTY 50 (Sample)"
else:
    spot_price, chain_df = get_sample_chain(data_mode)

# ---------------------------------------------------------
# 5. CORE METRICS, ANALYST COMMENTARY & EXPORTABLE NOTE
# ---------------------------------------------------------
total_call_oi = chain_df["Call_OI"].sum()
total_put_oi = chain_df["Put_OI"].sum()
pcr = round(total_put_oi / max(total_call_oi, 1), 2)
max_pain = calculate_max_pain(chain_df)

atm_idx = (chain_df["Strike"] - spot_price).abs().idxmin()
atm_strike = float(chain_df.loc[atm_idx, "Strike"])
atm_call_ltp = float(chain_df.loc[atm_idx, "Call_LTP"])
atm_put_ltp = float(chain_df.loc[atm_idx, "Put_LTP"])
atm_iv = float(round((chain_df.loc[atm_idx, "Call_IV"] + chain_df.loc[atm_idx, "Put_IV"]) / 2, 1))
atm_straddle = atm_call_ltp + atm_put_ltp
implied_move_pct = round((atm_straddle / spot_price) * 100, 2)

call_wall = float(chain_df.loc[chain_df["Call_OI"].idxmax(), "Strike"])
put_wall = float(chain_df.loc[chain_df["Put_OI"].idxmax(), "Strike"])

# Sync widget defaults whenever user switches ticker/dataset
sync_key = f"{active_label}_{expiry_label}_{spot_price}"
if st.session_state.get("last_sync_key") != sync_key:
    st.session_state["last_sync_key"] = sync_key
    st.session_state["bs_spot_input"] = float(spot_price)
    st.session_state["bs_strike_input"] = float(atm_strike)
    st.session_state["bs_iv_input"] = float(min(max(atm_iv, 5.0), 80.0))

st.markdown(f"**Active Underlying:** `{active_label}` &nbsp;|&nbsp; **Expiry:** `{expiry_label}`")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Spot Price", f"{currency}{spot_price:,.2f}")
col2.metric("Put-Call Ratio (PCR)", f"{pcr}", delta="Bullish Bias" if pcr > 1.0 else "Bearish/Cautious")
col3.metric("Max Pain Strike", f"{currency}{max_pain:,.0f}")
