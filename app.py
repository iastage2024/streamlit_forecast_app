
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

st.set_page_config(page_title="Time Series Forecasting", page_icon="📈", layout="wide")

# ----------------------------
# Utilities
# ----------------------------
def detect_separator(uploaded_file) -> str:
    common_separators = [",", ";", "\t", "|", ":"]
    first_line = uploaded_file.readline().decode("utf-8", errors="ignore")
    uploaded_file.seek(0)
    for sep in common_separators:
        if sep in first_line:
            return sep
    return ","

def load_dataframe(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith((".csv", ".txt")):
        sep = detect_separator(uploaded_file)
        df = pd.read_csv(uploaded_file, sep=sep, encoding="utf-8", engine="python", on_bad_lines="skip")
    elif name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file, engine="openpyxl")
    elif name.endswith(".xls"):
        df = pd.read_excel(uploaded_file, engine="xlrd")
    else:
        raise ValueError("Unsupported file type.")
    return df

def parse_dates(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], format="mixed", dayfirst=True, errors="coerce")
    df = df.dropna(subset=[date_col])
    return df

def coerce_value_column(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    df = df.copy()
    df[value_col] = df[value_col].astype(str).str.replace(",", ".", regex=False)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    return df

def adf_test(series: pd.Series) -> str:
    s = series.dropna()
    if len(s) < 10:
        return "ℹ️ Not enough data for ADF test."
    try:
        result = adfuller(s)
        p_value = result[1]
        return f"✅ Stationary (p-value={p_value:.4f})" if p_value < 0.05 else f"❌ Non-stationary (p-value={p_value:.4f})"
    except Exception as e:
        return f"⚠️ ADF test failed: {e}"

# ----------------------------
# App UI
# ----------------------------
st.title("📈 Analyse et prévision de séries temporelles (ARIMA / SARIMA): ONANA Joel")

uploaded_file = st.file_uploader("Upload a CSV/TXT/Excel file", type=["csv", "txt", "xlsx", "xls"])

if uploaded_file:
    try:
        df = load_dataframe(uploaded_file)
    except Exception as e:
        st.error(f"Error loading file: {e}")
        st.stop()

    st.subheader("🔎 Data Preview")
    st.dataframe(df.head(20), use_container_width=True)

    columns = df.columns.tolist()
    date_col = st.selectbox("Date column", options=columns)
    value_col = st.selectbox("Value column", options=columns)

    df = parse_dates(df, date_col)
    df = coerce_value_column(df, value_col)

    # Checkbox for grouping
    st.subheader("🧮 Handle duplicate dates")
    do_group = st.checkbox("Group by date (aggregate duplicates)", value=False)
    if do_group:
        agg_func = st.selectbox("Aggregation method", ["mean", "sum", "median", "max", "min"], index=0)
        df = df.groupby(date_col, as_index=False)[value_col].agg(agg_func)

    df = df.sort_values(by=date_col)
    ts = df.set_index(date_col)[value_col]

    # Original series chart
    st.subheader("📉 Original series")
    fig0, ax0 = plt.subplots(figsize=(11, 4))
    ax0.plot(ts.index, ts.values, color="#1f77b4", label="Series")
    ax0.grid(True, alpha=0.3)
    ax0.legend()
    st.pyplot(fig0)

    # STL decomposition
    st.subheader("🔧 STL Decomposition")
    stl_period = st.number_input("STL season length (period)", min_value=2, value=12)
    ts_clean = ts.dropna()
    try:
        stl = STL(ts_clean, period=stl_period).fit()
        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        fig.subplots_adjust(hspace=0.4)
        colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
        axes[0].plot(ts_clean.index, ts_clean.values, color=colors[0]); axes[0].set_title("Original")
        axes[1].plot(stl.trend.index, stl.trend.values, color=colors[1]); axes[1].set_title("Trend")
        axes[2].plot(stl.seasonal.index, stl.seasonal.values, color=colors[2]); axes[2].set_title("Seasonal")
        axes[3].plot(stl.resid.index, stl.resid.values, color=colors[3]); axes[3].set_title("Residual")
        for ax in axes: ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    except Exception as e:
        st.warning(f"STL decomposition failed: {e}")

    # ADF test
    st.markdown("**Stationarity (ADF test)**")
    st.write(adf_test(ts_clean))

    # ACF and PACF plots
    st.subheader("📊 ACF and PACF Analysis")
    fig_acf, ax_acf = plt.subplots(figsize=(8, 4))
    plot_acf(ts_clean, ax=ax_acf, lags=40)
    ax_acf.set_title("Autocorrelation (ACF)")
    st.pyplot(fig_acf)

    fig_pacf, ax_pacf = plt.subplots(figsize=(8, 4))
    plot_pacf(ts_clean, ax=ax_pacf, lags=40, method='ywm')
    ax_pacf.set_title("Partial Autocorrelation (PACF)")
    st.pyplot(fig_pacf)

    # Model selection
    st.subheader("🧠 Model & Forecast")
    model_choice = st.radio("Model:", ["ARIMA", "SARIMA"], horizontal=True)
    p = st.number_input("p", min_value=0, value=1)
    d = st.number_input("d", min_value=0, value=1)
    q = st.number_input("q", min_value=0, value=1)
    if model_choice == "SARIMA":
        P = st.number_input("P", min_value=0, value=1)
        D = st.number_input("D", min_value=0, value=1)
        Q = st.number_input("Q", min_value=0, value=1)
        m = st.number_input("m (season length)", min_value=1, value=stl_period)
    horizon = st.number_input("Forecast horizon (steps ahead)", min_value=1, value=12)

    if st.button("Train & Forecast", type="primary"):
        try:
            if model_choice == "ARIMA":
                model = ARIMA(ts_clean, order=(p, d, q))
            else:
                model = SARIMAX(ts_clean, order=(p, d, q), seasonal_order=(P, D, Q, m))
            fitted = model.fit()
            forecast = fitted.forecast(steps=horizon)
        except Exception as e:
            st.error(f"Model fitting or forecast failed: {e}")
            st.stop()

        st.subheader("📊 Forecast")
        fig2, ax2 = plt.subplots(figsize=(11, 5))
        ax2.plot(ts.index, ts.values, label="Observed", color="#1f77b4")
        ax2.plot(forecast.index, forecast.values, label="Forecast", color="#d62728")
        ax2.legend(); ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)

        compare_df = pd.concat([ts.tail(min(horizon, len(ts))).rename("Observed"), forecast.rename("Forecast")], axis=1)
        st.markdown("**Observed vs Forecast**")
        st.dataframe(compare_df, use_container_width=True)

        with st.expander("Show model summary"):
            st.text(fitted.summary())
