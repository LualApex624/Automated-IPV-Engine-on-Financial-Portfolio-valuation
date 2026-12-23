import numpy as np
import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from src.data_loader import fetch_raw, TICKERS
from src.features import add_features
from src.models import MIN_TRAIN, MODEL_REGISTRY, RESIDUAL_HORIZON_SCALE
from src.detector import detect_anomalies
from src.diagnostics import distribution_stats, tail_frequencies

st.set_page_config(page_title="IPV Anomaly Detector", layout="wide")

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("Paramètres")
ticker = st.sidebar.selectbox("Actif", TICKERS)
model_name = st.sidebar.selectbox("Modèle de prix théorique", list(MODEL_REGISTRY.keys()))

st.title(" IPV Automated: Détection d'Anomalies de Prix")
st.caption(f"Actif : **{ticker}** · Modèle : **{model_name}** · Horizon : 5 ans daily")

# ── Data pipeline ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Chargement des données…", ttl="1d")
def build_dataset(ticker: str, model_name: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    raw = fetch_raw(ticker)
    enriched = add_features(raw)
    predict_fn = MODEL_REGISTRY[model_name]

    # XGBoost walk-forward is slow — show a warning
    expected = predict_fn(enriched)
    scale = RESIDUAL_HORIZON_SCALE.get(model_name, 1.0)
    return detect_anomalies(enriched, expected, scale), enriched.index[MIN_TRAIN]

with st.spinner("Calcul en cours…"):
    df, oos_start = build_dataset(ticker, model_name)

anomalies = df[df["is_anomaly"] == 1]
critical = df[df["severity"] == "critical"]

# ── KPIs ───────────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Jours analysés", len(df))
col2.metric("Anomalies détectées", len(anomalies))
col3.metric("Anomalies critiques", len(critical))
col4.metric("Taux d'anomalie", f"{len(anomalies)/len(df)*100:.1f}%")

# ── Main chart ─────────────────────────────────────────────────────────────────
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df.index, y=df["Close"],
    mode="lines",
    name="Prix réel",
    line=dict(color="#1f77b4", width=1.5),
))

fig.add_trace(go.Scatter(
    x=df.index, y=df["expected"],
    mode="lines",
    name="Prix théorique",
    line=dict(color="#ff7f0e", width=1.5, dash="dash"),
))

if not anomalies.empty:
    warn_only = anomalies[anomalies["severity"] == "warning"]
    fig.add_trace(go.Scatter(
        x=warn_only.index, y=warn_only["Close"],
        mode="markers",
        name="Anomalie (|Z|>2)",
        marker=dict(color="orange", size=7, symbol="circle"),
    ))

if not critical.empty:
    fig.add_trace(go.Scatter(
        x=critical.index, y=critical["Close"],
        mode="markers",
        name="Anomalie critique (|Z|>3)",
        marker=dict(color="red", size=9, symbol="x"),
    ))

fig.update_layout(
    title=f"{ticker} — Prix réel vs théorique ({model_name})",
    xaxis_title="Date",
    yaxis_title="Prix (USD)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
    height=520,
)
st.plotly_chart(fig, use_container_width=True)

# ── Anomaly table ──────────────────────────────────────────────────────────────
st.subheader("10 Dernières Anomalies")

if anomalies.empty:
    st.info("Aucune anomalie détectée sur la période.")
else:
    display_cols = ["Close", "expected", "z_score", "severity"]
    table = (
        anomalies[display_cols]
        .tail(10)
        .sort_index(ascending=False)
        .rename(columns={
            "Close": "Prix réel",
            "expected": "Prix théorique",
            "z_score": "Z-score",
            "severity": "Sévérité",
        })
    )
    table["Prix réel"] = table["Prix réel"].map("{:.2f}".format)
    table["Prix théorique"] = table["Prix théorique"].map("{:.2f}".format)
    table["Z-score"] = table["Z-score"].map("{:+.3f}".format)

    def color_severity(val):
        if val == "critical":
            return "background-color: #ffcccc"
        elif val == "warning":
            return "background-color: #fff3cd"
        return ""

    st.dataframe(
        table.style.applymap(color_severity, subset=["Sévérité"]),
        use_container_width=True,
    )

# ── Out-of-sample residual study ───────────────────────────────────────────────
st.subheader("Distribution des Z-scores hors échantillon")

z_oos = df.loc[oos_start:, "z_score"]
stats = distribution_stats(z_oos)
st.caption(
    f"{stats['n']} prédictions walk-forward depuis le {oos_start:%d/%m/%Y} · "
    f"moyenne {stats['mean']:+.2f} · écart-type {stats['std']:.2f} · "
    f"asymétrie {stats['skew']:+.2f} · kurtosis en excès {stats['excess_kurtosis']:.2f} "
    "(loi normale standard : 0, 1, 0, 0)"
)

freq = tail_frequencies(z_oos)
st.table(pd.DataFrame({
    "Seuil": [f"|Z| > {t:.0f}" for t in freq.index],
    "Fréquence observée": freq["observed"].map("{:.2%}".format).values,
    "Loi normale (théorique)": freq["theoretical"].map("{:.2%}".format).values,
    "Observé / théorique": freq["ratio"].map("{:.1f}×".format).values,
}).set_index("Seuil"))

bound = max(4.0, np.ceil(z_oos.abs().max()))
grid = np.linspace(-bound, bound, 400)
hist = go.Figure()
hist.add_trace(go.Histogram(
    x=z_oos, histnorm="probability density",
    xbins=dict(start=-bound, end=bound, size=0.25),
    name="Z-scores observés", marker_color="#1f77b4", opacity=0.7,
))
hist.add_trace(go.Scatter(
    x=grid, y=np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi),
    mode="lines", name="Loi normale standard", line=dict(color="#ff7f0e", width=2),
))
for threshold in freq.index:
    for x in (-threshold, threshold):
        hist.add_vline(x=x, line_dash="dot", line_color="gray", line_width=1)
hist.update_layout(
    xaxis_title="Z-score", yaxis_title="Densité", height=360,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
st.plotly_chart(hist, use_container_width=True)

st.divider()
st.caption(
    "**Interprétation du Z-score** : un Z-score mesure l'écart entre le prix observé et le "
    "prix théorique prédit, exprimé en unités de volatilité du prix (prix théorique × "
    "volatilité des rendements sur les 20 jours précédents, ajustée à l'horizon du modèle pour la "
    "SMA). Les seuils |Z|>2 et |Z|>3 sont des "
    "niveaux d'alerte indicatifs, pas des probabilités : les Z-scores ne suivent pas forcément "
    "une loi normale, et leur fréquence de dépassement dépend du modèle et de l'actif. Une alerte "
    "peut refléter une news, un choc de liquidité, ou simplement une erreur du modèle."
)
