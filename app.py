import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# ---------------------------------------------------------
# 🎨 CSS — Sidebar sombre + bannière foncée + right side clair
# ---------------------------------------------------------
custom_css = """
<style>

html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}

/* ----------------------------- */
/* 🎨 BACKGROUND PRINCIPAL CLAIR */
/* ----------------------------- */
.stApp {
    background: linear-gradient(135deg, #E3F2FD 0%, #FFFFFF 40%, #E8F5E9 100%);
    color: #0D47A1;
}

/* ----------------------------- */
/* 🎨 SIDEBAR BLEU SOMBRE + OR  */
/* ----------------------------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #001428 0%, #000A1A 100%) !important;
    border-right: 1px solid #0D47A1;
    color: #FACC15 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p {
    color: #FACC15 !important;
    font-weight: 600;
}

section[data-testid="stSidebar"] .stSelectbox select,
section[data-testid="stSidebar"] .stNumberInput input,
section[data-testid="stSidebar"] .stTextInput input {
    background-color: #001428 !important;
    color: #FFFFFF !important;
    border: 1px solid #0D47A1 !important;
    border-radius: 999px !important;
}

/* ----------------------------- */
/* 🎨 BANNIÈRE "Fait par Onana Joel" */
/* ----------------------------- */
.banner {
    text-align: center;
    font-size: 22px;
    font-weight: 800;
    color: #FACC15;
    padding: 10px 0;
    margin-bottom: 10px;
    letter-spacing: 3px;
    background: #001428;
    border-radius: 12px;
}

.banner-line {
    height: 2px;
    background: linear-gradient(90deg, transparent, #FACC15, transparent);
    margin: 6px 0 12px 0;
}

/* ----------------------------- */
/* 🎨 TITRES PRINCIPAUX          */
/* ----------------------------- */
h1, h2, h3 {
    font-weight: 700;
    color: #0D47A1 !important;
}

/* ----------------------------- */
/* 🎨 CARDS (right side clair)   */
/* ----------------------------- */
.card {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 22px 26px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.08);
    border: 1px solid #E3F2FD;
    margin-bottom: 24px;
}

.plot-card {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.10);
    border: 1px solid #E0E0E0;
    margin-bottom: 24px;
}

/* ----------------------------- */
/* 🎨 BOUTONS ORANGE             */
/* ----------------------------- */
.stButton>button {
    background: linear-gradient(135deg, #FB8C00, #F4511E);
    color: white;
    border-radius: 999px;
    padding: 10px 26px;
    border: none;
    font-weight: 700;
    box-shadow: 0 8px 20px rgba(244, 81, 30, 0.35);
    transition: all 0.18s ease-in-out;
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(251, 140, 0, 0.45);
}

/* ----------------------------- */
/* 🎨 ONGLET ACTIF ORANGE        */
/* ----------------------------- */
.stTabs [aria-selected="true"] {
    color: #FB8C00 !important;
    border-bottom: 3px solid #FB8C00 !important;
}

/* ----------------------------- */
/* 🎨 TABLEAU                    */
/* ----------------------------- */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 10px 25px rgba(0,0,0,0.08);
}

/* ----------------------------- */
/* 🎨 INPUTS GÉNÉRAUX            */
/* ----------------------------- */
.stNumberInput input, .stSelectbox select, .stTextInput input {
    border-radius: 999px !important;
    background-color: #FFFFFF !important;
    border: 1px solid #BBDEFB !important;
}

/* ----------------------------- */
/* 🎨 PARAMÈTRES ORANGE (p, d, q...) */
/* ----------------------------- */
.orange-label label {
    color: #FB8C00 !important;
    font-weight: 800 !important;
    font-size: 16px !important;
}

</style>
"""

st.set_page_config(page_title="Prévision de Séries Temporelles", page_icon="📈", layout="wide")
st.markdown(custom_css, unsafe_allow_html=True)

# ---------------------------------------------------------
# UTILITAIRES
# ---------------------------------------------------------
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
        raise ValueError("Format de fichier non supporté.")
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
        return "ℹ️ Pas assez de données pour effectuer le test ADF."
    try:
        result = adfuller(s)
        p_value = result[1]
        if p_value < 0.05:
            return f"<span style='color:#2E7D32;font-weight:700;'>✔ Série stationnaire (p-value={p_value:.4f})</span>"
        else:
            return f"<span style='color:#F4511E;font-weight:700;'>❌ Série non stationnaire (p-value={p_value:.4f})</span>"
    except Exception as e:
        return f"⚠️ Échec du test ADF : {e}"

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
st.sidebar.title("📁 Données & Paramètres")

uploaded_file = st.sidebar.file_uploader("Importer un fichier (CSV / TXT / Excel)", type=["csv", "txt", "xlsx", "xls"])

if uploaded_file:
    df = load_dataframe(uploaded_file)

    columns = df.columns.tolist()
    placeholder = "-- Sélectionner une colonne --"

    st.sidebar.subheader("Colonnes")
    date_col = st.sidebar.selectbox("Colonne de dates", [placeholder] + columns)
    value_col = st.sidebar.selectbox("Colonne de valeurs", [placeholder] + columns)

    if date_col == placeholder or value_col == placeholder:
        st.warning("Veuillez sélectionner une colonne de dates et une colonne de valeurs pour continuer.")
        st.stop()

    df = parse_dates(df, date_col)
    df = coerce_value_column(df, value_col)

    st.sidebar.subheader("Doublons")
    do_group = st.sidebar.checkbox("Regrouper par date")
    if do_group:
        agg_func = st.sidebar.selectbox("Méthode d’agrégation", ["mean", "sum", "median", "max", "min"])
        df = df.groupby(date_col, as_index=False)[value_col].agg(agg_func)

    df = df.sort_values(by=date_col)
    ts = df.set_index(date_col)[value_col]
    ts_clean = ts.dropna()

# ---------------------------------------------------------
# PAGE PRINCIPALE
# ---------------------------------------------------------

# Bannière Onana Joel
st.markdown("""
<div class="banner">✦ FAIT PAR ONANA JOEL ✦</div>
<div class="banner-line"></div>
""", unsafe_allow_html=True)

st.title("📈 Analyse & Prévision de Séries Temporelles (ARIMA / SARIMA)")

if not uploaded_file:
    st.info("Commencez par importer un fichier dans la barre latérale.")
    st.stop()

tabs = st.tabs(["📊 Aperçu", "🔧 Décomposition STL", "📉 ACF / PACF", "🤖 Prévision"])

# ---------------------------------------------------------
# ONGLET 1 : APERÇU
# ---------------------------------------------------------
with tabs[0]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔎 Aperçu des données")
    st.dataframe(df.head(20), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="plot-card">', unsafe_allow_html=True)
    st.subheader("📉 Série temporelle originale")
    fig0, ax0 = plt.subplots(figsize=(11, 4))
    ax0.plot(ts.index, ts.values, color="#0D47A1")
    ax0.grid(True, alpha=0.3)
    st.pyplot(fig0)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# ONGLET 2 : STL
# ---------------------------------------------------------
with tabs[1]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔧 Décomposition STL")

    stl_period = st.number_input("Période saisonnière (STL)", min_value=2, value=12)

    try:
        stl = STL(ts_clean, period=stl_period).fit()
        fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        labels = ["Originale", "Tendance", "Saisonnalité", "Résidus"]
        colors = ["#0D47A1", "#2E7D32", "#FB8C00", "#F4511E"]
        data = [ts_clean, stl.trend, stl.seasonal, stl.resid]

        for ax, label, series, col in zip(axes, labels, data, colors):
            ax.plot(series.index, series.values, color=col)
            ax.set_title(label)
            ax.grid(True, alpha=0.3)

        st.pyplot(fig)
    except Exception as e:
        st.warning(f"Échec de la décomposition STL : {e}")

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📌 Test de stationnarité (ADF)")
    st.markdown(adf_test(ts_clean), unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# ONGLET 3 : ACF / PACF
# ---------------------------------------------------------
with tabs[2]:
    st.markdown('<div class="plot-card">', unsafe_allow_html=True)
    st.subheader("📊 Autocorrélation (ACF)")
    fig_acf, ax_acf = plt.subplots(figsize=(8, 4))
    plot_acf(ts_clean, ax=ax_acf, lags=40)
    st.pyplot(fig_acf)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="plot-card">', unsafe_allow_html=True)
    st.subheader("📉 Autocorrélation partielle (PACF)")
    fig_pacf, ax_pacf = plt.subplots(figsize=(8, 4))
    plot_pacf(ts_clean, ax=ax_pacf, lags=40, method='ywm')
    st.pyplot(fig_pacf)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# ONGLET 4 : PRÉVISION
# ---------------------------------------------------------
with tabs[3]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🤖 Modélisation & Prévision")

    model_choice = st.radio("Modèle :", ["ARIMA", "SARIMA"], horizontal=True)

    # PARAMÈTRES ORANGE + GRAS
    if model_choice == "ARIMA":
        c1, c2, c3 = st.columns(3)
        with c1:
            p = st.number_input("**:orange[p]**", min_value=0, value=1)
        with c2:
            d = st.number_input("**:orange[d]**", min_value=0, value=1)
        with c3:
            q = st.number_input("**:orange[q]**", min_value=0, value=1)

    else:
        c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
        with c1:
            p = st.number_input("**:orange[p]**", min_value=0, value=1)
        with c2:
            d = st.number_input("**:orange[d]**", min_value=0, value=1)
        with c3:
            q = st.number_input("**:orange[q]**", min_value=0, value=1)
        with c4:
            P = st.number_input("**:orange[P]**", min_value=0, value=1)
        with c5:
            D = st.number_input("**:orange[D]**", min_value=0, value=1)
        with c6:
            Q = st.number_input("**:orange[Q]**", min_value=0, value=1)
        with c7:
            m = st.number_input("**:orange[m]**", min_value=1, value=12)

    horizon = st.number_input("Horizon de prévision (pas en avant)", min_value=1, value=12)

    if st.button("Entraîner & Prévoir"):
        try:
            if model_choice == "ARIMA":
                model = ARIMA(ts_clean, order=(p, d, q))
            else:
                model = SARIMAX(ts_clean, order=(p, d, q), seasonal_order=(P, D, Q, m))

            fitted = model.fit()
            forecast = fitted.forecast(steps=horizon)

            st.markdown('<div class="plot-card">', unsafe_allow_html=True)
            st.subheader("📈 Résultat de la prévision")
            fig2, ax2 = plt.subplots(figsize=(11, 5))
            ax2.plot(ts.index, ts.values, label="Observé", color="#0D47A1")
            ax2.plot(forecast.index, forecast.values, label="Prévision", color="#FB8C00")
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            st.pyplot(fig2)
            st.markdown('</div>', unsafe_allow_html=True)

            compare_df = pd.concat([
                ts.tail(min(horizon, len(ts))).rename("Observé"),
                forecast.rename("Prévision")
            ], axis=1)

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("📋 Observé vs Prévision")
            st.dataframe(compare_df, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            with st.expander("Résumé du modèle"):
                st.text(fitted.summary())

        except Exception as e:
            st.error(f"Erreur lors de l’ajustement du modèle ou de la prévision : {e}")

    st.markdown('</div>', unsafe_allow_html=True)
