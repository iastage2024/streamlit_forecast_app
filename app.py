
# app.py
import streamlit as st
import pandas as pd
import numpy as np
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

def infer_and_set_freq(ts: pd.Series) -> pd.Series:
    """
    Tente d'inférer et de fixer la fréquence pour éviter les erreurs de prévision (index sans freq).
    """
    if not isinstance(ts.index, pd.DatetimeIndex):
        return ts
    inferred = pd.infer_freq(ts.index)
    if inferred is not None:
        try:
            return ts.asfreq(inferred)
        except Exception:
            return ts
    # Fallback : si espacements réguliers, force la freq via date_range
    diffs = np.diff(ts.index.view('int64'))
    if len(diffs) > 0 and np.all(diffs == diffs[0]):
        step_ns = diffs[0]
        try:
            new_index = pd.date_range(start=ts.index[0], periods=len(ts), freq=pd.to_timedelta(step_ns, unit='ns'))
            ts2 = ts.copy()
            ts2.index = new_index
            return ts2
        except Exception:
            return ts
    return ts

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
    ts_clean = infer_and_set_freq(ts_clean)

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

# Onglets
tabs = st.tabs(["📊 Aperçu", "🔧 Décomposition STL", "📉 ACF / PACF", "📈 Stationnarité", "🤖 Prévision"])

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
    ax0.set_title("Série originale")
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
# ONGLET 4 : STATIONNARITÉ
# ---------------------------------------------------------
with tabs[3]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📈 Analyse de stationnarité")

    st.write("Une série temporelle doit être stationnaire pour appliquer correctement les modèles ARIMA / SARIMA.")

    # Série originale
    st.markdown("### 🔹 Série originale")
    fig_s, ax_s = plt.subplots(figsize=(11, 4))
    ax_s.plot(ts.index, ts.values, color="#0D47A1")
    ax_s.grid(True, alpha=0.3)
    st.pyplot(fig_s)

    # Test ADF sur la série originale
    st.markdown("### 🔹 Test Dickey-Fuller Augmenté (ADF) — Série originale")
    st.markdown(adf_test(ts_clean), unsafe_allow_html=True)

    # Série différenciée
    st.markdown("### 🔹 Série différenciée (1ère différence)")
    ts_diff = ts_clean.diff().dropna()
    fig_d, ax_d = plt.subplots(figsize=(11, 4))
    ax_d.plot(ts_diff.index, ts_diff.values, color="#FB8C00")
    ax_d.grid(True, alpha=0.3)
    st.pyplot(fig_d)

    # Test ADF sur la série différenciée
    st.markdown("### 🔹 Test ADF — Série différenciée")
    st.markdown(adf_test(ts_diff), unsafe_allow_html=True)

    # Interprétation automatique
    st.markdown("### 🔍 Interprétation automatique")

    try:
        result = adfuller(ts_clean.dropna())
        pval = result[1]

        if pval < 0.05:
            st.success("✔ La série originale est stationnaire. Vous pouvez utiliser ARIMA sans différenciation.")
        else:
            st.warning("❌ La série originale n'est pas stationnaire. Une différenciation est recommandée (d = 1).")

    except Exception as e:
        st.error(f"Erreur lors du test ADF : {e}")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# ONGLET 5 : PRÉVISION
# ---------------------------------------------------------
with tabs[4]:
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
        P = D = Q = 0
        m = 0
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

    # Évaluation optionnelle
    with st.expander("🧪 Évaluation hors-échantillon (optionnel)"):
        test_steps = st.number_input("Taille du jeu de test (nombre de pas en fin de série)", min_value=0, value=0)
        st.caption("Si > 0, le modèle est entraîné sur l'historique hors les derniers pas, puis évalué sur ces derniers.")

    if st.button("Entraîner & Prévoir"):
        try:
            # Préparation train/test si demandé
            if test_steps > 0 and test_steps < len(ts_clean) - 10:
                train = ts_clean.iloc[:-test_steps]
                test = ts_clean.iloc[-test_steps:]
            else:
                train = ts_clean
                test = None

            # (Re)fixer la fréquence sur le jeu d'entraînement
            train = infer_and_set_freq(train)

            # Sélection du modèle
            if model_choice == "ARIMA":
                model = ARIMA(train, order=(p, d, q))
            else:
                model = SARIMAX(
                    train,
                    order=(p, d, q),
                    seasonal_order=(P, D, Q, m),
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )

            with st.spinner("Entraînement du modèle en cours..."):
                results = model.fit()

            # Résumé & critères
            aic, bic = results.aic, results.bic
            with st.expander("📄 Résumé du modèle"):
                st.text(results.summary())
            st.info(f"Critères du modèle — AIC: **{aic:.2f}** | BIC: **{bic:.2f}**")

            # Évaluation si test > 0
            if test is not None and len(test) > 0:
                pred_test = results.get_forecast(steps=len(test))
                yhat_test = pred_test.predicted_mean
                y_true = test

                # Ajuste index si besoin
                if not isinstance(yhat_test.index, type(y_true.index)) or len(yhat_test) != len(y_true):
                    # Si besoin, recrée un index à partir du dernier point 'train'
                    freq = train.index.freq or pd.infer_freq(train.index)
                    if isinstance(train.index, pd.DatetimeIndex) and freq is not None:
                        yhat_test.index = pd.date_range(start=train.index[-1], periods=len(test)+1, freq=freq)[1:]
                    else:
                        yhat_test.index = y_true.index

                mae = np.mean(np.abs(y_true.values - yhat_test.values))
                rmse = np.sqrt(np.mean((y_true.values - yhat_test.values) ** 2))
                mape = np.mean(np.abs((y_true.values - yhat_test.values) / np.maximum(np.abs(y_true.values), 1e-9))) * 100

                st.success(f"🧪 Évaluation (sur {len(test)} pas) — MAE: **{mae:.4f}**, RMSE: **{rmse:.4f}**, MAPE: **{mape:.2f}%**")

                # Graphe comparaison test
                st.markdown('<div class="plot-card">', unsafe_allow_html=True)
                st.subheader("📊 Prédiction vs Réel (jeu de test)")
                fig_t, ax_t = plt.subplots(figsize=(11, 4))
                ax_t.plot(train.index, train.values, label="Entraînement", color="#90CAF9")
                ax_t.plot(y_true.index, y_true.values, label="Réel (test)", color="#2E7D32")
                ax_t.plot(yhat_test.index, yhat_test.values, label="Prédiction (test)", color="#F4511E")
                ci_t = pred_test.conf_int()
                ci_lower_t = ci_t.iloc[:, 0]
                ci_upper_t = ci_t.iloc[:, 1]
                ax_t.fill_between(yhat_test.index, ci_lower_t.values, ci_upper_t.values, color="#F4511E", alpha=0.2, label="IC 95% (test)")
                ax_t.grid(True, alpha=0.3)
                ax_t.legend()
                st.pyplot(fig_t)
                st.markdown('</div>', unsafe_allow_html=True)

            # Prévision future (horizon)
            pred = results.get_forecast(steps=horizon)
            fc_series = pred.predicted_mean
            ci = pred.conf_int()

            # Index de prévision robuste
            if not isinstance(fc_series.index, pd.DatetimeIndex) and isinstance(train.index, pd.DatetimeIndex):
                freq = train.index.freq or pd.infer_freq(train.index)
                if freq is not None:
                    new_index = pd.date_range(start=train.index[-1], periods=horizon+1, freq=freq)[1:]
                    fc_series.index = new_index
                    ci.index = new_index

            ci_lower = ci.iloc[:, 0]
            ci_upper = ci.iloc[:, 1]

            # Graphe final (historique + prévision)
            st.markdown('<div class="plot-card">', unsafe_allow_html=True)
            st.subheader("🔮 Prévision (avec intervalles de confiance)")
            fig_f, ax_f = plt.subplots(figsize=(12, 5))
            ax_f.plot(ts_clean.index, ts_clean.values, label="Historique", color="#0D47A1")
            ax_f.plot(fc_series.index, fc_series.values, label="Prévision", color="#FB8C00")
            ax_f.fill_between(fc_series.index, ci_lower.values, ci_upper.values, color="#FB8C00", alpha=0.2, label="IC 95%")
            ax_f.grid(True, alpha=0.3)
            ax_f.legend()
            st.pyplot(fig_f)
            st.markdown('</div>', unsafe_allow_html=True)

            # Résidus
            resid = results.resid
            st.markdown('<div class="plot-card">', unsafe_allow_html=True)
            st.subheader("🩺 Diagnostic des résidus")
            fig_r, ax_r = plt.subplots(1, 2, figsize=(12, 4))
            ax_r[0].plot(resid.index, resid.values, color="#6D4C41")
            ax_r[0].axhline(0, color="black", linewidth=1)
            ax_r[0].set_title("Résidus dans le temps")
            ax_r[0].grid(True, alpha=0.3)

            plot_acf(resid.dropna(), ax=ax_r[1], lags=40)
            ax_r[1].set_title("ACF des résidus")
            st.pyplot(fig_r)
            st.markdown('</div>', unsafe_allow_html=True)

            # Export CSV
            forecast_df = pd.DataFrame({
                "date": fc_series.index if isinstance(fc_series.index, pd.DatetimeIndex) else np.arange(1, horizon+1),
                "yhat": fc_series.values,
                "yhat_lower": ci_lower.values,
                "yhat_upper": ci_upper.values
            })
            csv = forecast_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Télécharger la prévision (CSV)",
                data=csv,
                file_name="prevision_arima_sarima.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"❌ Échec de l'entraînement ou de la prévision : {e}")

    st.markdown('</div>', unsafe_allow_html=True)
