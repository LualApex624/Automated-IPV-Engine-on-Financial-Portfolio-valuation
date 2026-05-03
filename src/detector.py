import pandas as pd

THRESHOLD_WARN = 2.0
THRESHOLD_CRIT = 3.0


def detect_anomalies(df: pd.DataFrame, expected: pd.Series) -> pd.DataFrame:
    """
    Compute the Z-score of (actual - expected) normalised by rolling volatility.
    Flags rows where |Z| > 2 (warning) or |Z| > 3 (critical).
    """
    result = df.copy()
    result["expected"] = expected

    residual = result["Close"] - result["expected"]
    rolling_std = result["volatility_20"]

    result["z_score"] = residual / rolling_std
    result["is_anomaly"] = (result["z_score"].abs() > THRESHOLD_WARN).astype(int)
    result["severity"] = pd.cut(
        result["z_score"].abs(),
        bins=[0, THRESHOLD_WARN, THRESHOLD_CRIT, float("inf")],
        labels=["normal", "warning", "critical"],
    )

    return result.dropna(subset=["expected", "z_score"])
