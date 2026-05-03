import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

LAG_COLS = [f"lag_{i}" for i in range(1, 6)]
XGB_FEATURES = LAG_COLS + ["volatility_20", "Volume"]


def predict_sma(df: pd.DataFrame) -> pd.Series:
    """Baseline: expected price = previous day's SMA-20."""
    return df["sma_20"].shift(1).rename("expected")


def predict_linear(df: pd.DataFrame) -> pd.Series:
    """Walk-forward linear regression trained on all available history up to t-1."""
    close = df["Close"].values
    lags = df[LAG_COLS].values
    predictions = np.full(len(df), np.nan)

    # Need at least lag_5 rows of history before the first prediction
    for i in range(len(df)):
        if i < 5:
            continue
        X_train = lags[:i]
        y_train = close[:i]
        model = LinearRegression()
        model.fit(X_train, y_train)
        predictions[i] = model.predict(lags[i : i + 1])[0]

    return pd.Series(predictions, index=df.index, name="expected")


def predict_xgboost(df: pd.DataFrame) -> pd.Series:
    """Walk-forward XGBoost with lag, volatility, and volume features."""
    close = df["Close"].values
    X = df[XGB_FEATURES].values
    predictions = np.full(len(df), np.nan)

    # Minimum training window before first prediction
    MIN_TRAIN = 60
    for i in range(MIN_TRAIN, len(df)):
        X_train = X[:i]
        y_train = close[:i]
        model = XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            verbosity=0,
            random_state=42,
        )
        model.fit(X_train, y_train)
        predictions[i] = model.predict(X[i : i + 1])[0]

    return pd.Series(predictions, index=df.index, name="expected")


MODEL_REGISTRY = {
    "SMA (Baseline)": predict_sma,
    "Régression Linéaire": predict_linear,
    "XGBoost": predict_xgboost,
}
