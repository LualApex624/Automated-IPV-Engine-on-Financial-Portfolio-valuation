import numpy as np
import pandas as pd

SMA_WINDOW = 20
VOL_WINDOW = 20


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]

    df["log_return"] = np.log(close / close.shift(1))
    df["sma_20"] = close.rolling(window=SMA_WINDOW).mean()

    # Volatility of returns (not prices), shifted so that row t only uses returns up to t-1
    df["volatility_20"] = (
        df["log_return"]
        .rolling(window=VOL_WINDOW)
        .std()
        .shift(1)
    )

    # Lag features used by regression and XGBoost
    for lag in range(1, 6):
        df[f"lag_{lag}"] = close.shift(lag)

    # Same-day volume is unknown when predicting the close of day t
    df["volume_lag_1"] = df["Volume"].shift(1)

    df.dropna(inplace=True)
    return df
