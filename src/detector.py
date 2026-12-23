import pandas as pd

THRESHOLD_WARN = 2.0
THRESHOLD_CRIT = 3.0


def detect_anomalies(
    df: pd.DataFrame, expected: pd.Series, horizon_scale: float = 1.0
) -> pd.DataFrame:
    """
    Compute the Z-score of (actual - expected) normalised by an estimate of
    the price volatility: |expected| * rolling volatility of past returns * horizon_scale.
    horizon_scale converts one-day volatility to the horizon of the model's residual
    (see RESIDUAL_HORIZON_SCALE in models.py); 1 for models predicting from the last close.
    Flags rows where |Z| > 2 (warning) or |Z| > 3 (critical).
    """
    result = df.copy()
    result["expected"] = expected

    residual = result["Close"] - result["expected"]
    scale = result["expected"].abs() * result["volatility_20"] * horizon_scale

    result["z_score"] = residual / scale.where(scale > 0)
    result["is_anomaly"] = (result["z_score"].abs() > THRESHOLD_WARN).astype(int)
    result["severity"] = pd.cut(
        result["z_score"].abs(),
        bins=[0, THRESHOLD_WARN, THRESHOLD_CRIT, float("inf")],
        labels=["normal", "warning", "critical"],
    )

    return result.dropna(subset=["expected", "z_score"])
