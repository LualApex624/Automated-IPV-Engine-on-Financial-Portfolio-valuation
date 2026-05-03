# IPV Automated — Détection d'Anomalies de Prix

Système de surveillance de prix d'actifs financiers basé sur la détection statistique d'outliers via Z-score.

## Lancement

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Architecture

```
project/
├── src/
│   ├── data_loader.py   # Récupération yfinance (AAPL, MSFT, NVDA — 5 ans daily)
│   ├── features.py      # Log-returns, SMA-20, volatilité roulante, lags
│   ├── models.py        # SMA baseline, Régression linéaire, XGBoost
│   └── detector.py      # Calcul Z-score et seuils d'alerte
├── app.py               # Dashboard Streamlit + Plotly
└── requirements.txt
```

## Interprétation financière du Z-score

Le Z-score mesure l'écart entre le prix observé et le prix théorique prédit par le modèle, normalisé par la volatilité roulante sur 20 jours :

```
Z = (P_actual - P_expected) / σ_rolling
```

| Valeur | Signification | Probabilité (loi normale) |
|--------|--------------|--------------------------|
| \|Z\| < 2 | Mouvement normal | > 95% |
| \|Z\| > 2 | Anomalie (orange) | < 5% |
| \|Z\| > 3 | Anomalie critique (rouge) | < 0.3% |

Un Z-score élevé peut indiquer : publication de résultats surprise, choc de liquidité, événement macro, ou manipulation de marché.

## Modèles disponibles

- **SMA Baseline** : Le prix attendu est la moyenne mobile à 20 jours du jour précédent. Rapide, robuste, mais ignore la tendance.
- **Régression Linéaire** : Entraîné en walk-forward sur les 5 derniers prix de clôture. Capture les tendances linéaires à court terme.
- **XGBoost** : Utilise les lags (j-1 à j-5), la volatilité et le volume pour capturer les non-linéarités. Plus précis, mais plus lent à calculer.
