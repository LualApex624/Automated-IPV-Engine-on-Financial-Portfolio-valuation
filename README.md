# IPV Automated: Détection d'Anomalies de Prix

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
│   ├── features.py      # Log-returns, SMA-20, volatilité des rendements, lags
│   ├── models.py        # SMA baseline, Régression linéaire, XGBoost
│   ├── detector.py      # Calcul Z-score et seuils d'alerte
│   └── diagnostics.py   # Étude out-of-sample de la distribution des Z-scores
├── tests/               # Tests anti-leakage (pytest)
├── app.py               # Dashboard Streamlit + Plotly
└── requirements.txt
```

## Interprétation financière du Z-score

Le Z-score mesure l'écart entre le prix observé et le prix théorique prédit par le modèle, normalisé par une estimation de la volatilité du prix :

```
Z_t = (P_t - P_expected,t) / (|P_expected,t| × σ_t × h)
```

où `σ_t` est l'écart-type des rendements logarithmiques sur les 20 jours précédents (jusqu'à t-1, sans le rendement du jour t), et `h` un facteur d'horizon propre au modèle :

- **Régression linéaire et XGBoost** : `h = 1`, car ils prédisent à partir de la dernière clôture.
- **SMA** : `h ≈ 2,68`. L'écart à la moyenne des 20 clôtures précédentes est approximativement une somme pondérée des 20 derniers rendements (poids 1, 19/20, …, 1/20). Si ces rendements sont non corrélés et de même variance, son écart-type vaut `√(Σ poids²) ≈ 2,68` fois la volatilité à un jour.

| Valeur | Niveau d'alerte (indicatif) |
|--------|-----------------------------|
| \|Z\| ≤ 2 | Normal |
| \|Z\| > 2 | Anomalie (orange) |
| \|Z\| > 3 | Anomalie critique (rouge) |

Ces seuils sont des conventions, pas des probabilités : rien ne garantit que les Z-scores suivent une loi normale standard (voir l'étude ci-dessous).

Un Z-score élevé peut indiquer : publication de résultats surprise, choc de liquidité, événement macro, ou manipulation de marché. Il peut aussi venir d'une simple erreur du modèle.

## Étude out-of-sample des Z-scores

Fréquences de dépassement observées sur 1 172 prédictions walk-forward par actif (5 ans de données daily, extraites le 23/12/2026), après exclusion des 60 premiers jours :

| Modèle | Écart-type de Z | Kurtosis en excès | \|Z\| > 2 | \|Z\| > 3 |
|--------|-----------------|-------------------|---------|---------|
| *Loi normale standard* | *1* | *0* | *4,55 %* | *0,27 %* |
| SMA Baseline | 1,0 à 1,1 | -0,2 à 0,4 | 3,7 à 7,3 % | 0,2 à 0,7 % |
| Régression Linéaire | 1,1 à 1,2 | 4,0 à 9,7 | 6,8 à 7,7 % | 1,5 à 2,4 % |
| XGBoost | 1,4 à 1,5 | 2,3 à 3,8 | 14 à 16 % | 4,9 à 5,3 % |

(Étendue des valeurs sur AAPL, MSFT et NVDA.)

- **Régression linéaire et XGBoost s'écartent nettement de la loi normale.** Les dépassements de 3 sont environ 6 à 9 fois plus fréquents que prévu pour la régression linéaire, et 18 à 20 fois pour XGBoost, avec des queues épaisses (kurtosis en excès positif).
- **SMA : fréquences proches de la loi normale, mais variables selon l'actif.** Sans le facteur `h`, 47 à 51 % des jours dépassaient 2. Les écarts de jours consécutifs partagent l'essentiel de leurs rendements : les alertes arrivent donc par grappes et ne sont pas des événements indépendants. Elles signalent un mouvement cumulé sur plusieurs semaines plutôt qu'un choc d'un jour.

Pour reproduire l'étude (les chiffres évoluent avec la fenêtre de 5 ans) :

```bash
python -m src.diagnostics              # tous les actifs
python -m src.diagnostics AAPL         # un seul actif
```

## Absence de data leakage

Les features utilisées pour prédire le prix du jour t (lags de prix, volatilité, volume) sont toutes connues en t-1, et les modèles sont ré-entraînés chaque jour sur le passé uniquement. `tests/test_no_leakage.py` le vérifie en modifiant les données à partir du jour t : les prédictions jusqu'à t ne doivent pas changer.

```bash
pip install pytest
python -m pytest
```

## Modèles disponibles

- **SMA Baseline** : Le prix attendu est la moyenne mobile à 20 jours du jour précédent. Rapide, robuste, mais ignore la tendance.
- **Régression Linéaire** : Prédit à partir des 5 derniers prix de clôture, entraînée en walk-forward sur tout l'historique disponible. Capture les tendances linéaires à court terme.
- **XGBoost** : Utilise les lags (j-1 à j-5), la volatilité et le volume de la veille pour capturer les non-linéarités. Plus lent à calculer.
