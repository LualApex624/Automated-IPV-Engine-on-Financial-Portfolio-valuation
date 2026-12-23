"""Out-of-sample study of the Z-scores: observed alert rates vs the standard normal.

Usage: python -m src.diagnostics [TICKER ...]
"""
import math
import sys

import pandas as pd

from src.detector import THRESHOLD_CRIT, THRESHOLD_WARN


def normal_tail_prob(threshold: float) -> float:
    """P(|Z| > threshold) for a standard normal variable."""
    return math.erfc(threshold / math.sqrt(2))


def tail_frequencies(z: pd.Series) -> pd.DataFrame:
    """Observed frequency of |Z| > threshold next to the theoretical normal one."""
    rows = []
    for threshold in (THRESHOLD_WARN, THRESHOLD_CRIT):
        observed = (z.abs() > threshold).mean()
        theoretical = normal_tail_prob(threshold)
        rows.append({
            "threshold": threshold,
            "observed": observed,
            "theoretical": theoretical,
            "ratio": observed / theoretical,
        })
    return pd.DataFrame(rows).set_index("threshold")


def distribution_stats(z: pd.Series) -> dict[str, float]:
    """Moments of the Z-scores; a standard normal has mean 0, std 1, skew 0, excess kurtosis 0."""
    return {
        "n": len(z),
        "mean": z.mean(),
        "std": z.std(),
        "skew": z.skew(),
        "excess_kurtosis": z.kurt(),
    }


def main(tickers: list[str]) -> None:
    from src.data_loader import fetch_raw
    from src.detector import detect_anomalies
    from src.features import add_features
    from src.models import MIN_TRAIN, MODEL_REGISTRY, RESIDUAL_HORIZON_SCALE

    rows = []
    for ticker in tickers:
        enriched = add_features(fetch_raw(ticker))
        oos_start = enriched.index[MIN_TRAIN]
        for model_name, predict_fn in MODEL_REGISTRY.items():
            scale = RESIDUAL_HORIZON_SCALE.get(model_name, 1.0)
            scored = detect_anomalies(enriched, predict_fn(enriched), scale)
            z = scored.loc[oos_start:, "z_score"]
            freq = tail_frequencies(z)["observed"]
            rows.append({
                "ticker": ticker,
                "model": model_name,
                **distribution_stats(z),
                "|Z|>2 (%)": freq[THRESHOLD_WARN] * 100,
                "|Z|>3 (%)": freq[THRESHOLD_CRIT] * 100,
            })
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(
        f"Normal(0,1): |Z|>2 {normal_tail_prob(THRESHOLD_WARN):.2%}, "
        f"|Z|>3 {normal_tail_prob(THRESHOLD_CRIT):.2%}"
    )


if __name__ == "__main__":
    from src.data_loader import TICKERS

    main(sys.argv[1:] or TICKERS)
