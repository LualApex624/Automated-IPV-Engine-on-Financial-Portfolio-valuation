import numpy as np
import pandas as pd

SMA_WINDOW = 20
VOL_WINDOW = 20


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]

    df["log_return"] = np.log(close / close.shift(1))
    df["sma_20"] = close.rolling(window=SMA_WINDOW).mean()
    df["volatility_20"] = close.rolling(window=VOL_WINDOW).std()

    # Lag features used by regression and XGBoost
    for lag in range(1, 6):
        df[f"lag_{lag}"] = close.shift(lag)

    df.dropna(inplace=True)
    return df
