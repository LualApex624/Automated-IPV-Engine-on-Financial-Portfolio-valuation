"""Changing the data from day t onwards must not change anything predicted up to day t."""
import numpy as np
import pandas as pd
import pytest

from src.detector import detect_anomalies
from src.features import add_features
from src.models import MODEL_REGISTRY, RESIDUAL_HORIZON_SCALE, XGB_FEATURES

T = 110


@pytest.fixture
def raw() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 130
    return pd.DataFrame(
        {
            "Close": 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))),
            "Volume": rng.integers(1_000, 10_000, n).astype(float),
        },
        index=pd.bdate_range("2024-01-01", periods=n),
    )


@pytest.fixture
def tampered(raw: pd.DataFrame) -> pd.DataFrame:
    changed = raw.copy()
    changed.iloc[T:] *= [3.0, 50.0]
    return changed


def test_features_at_t_ignore_day_t(raw, tampered):
    day_t = raw.index[T]
    a, b = add_features(raw.copy()), add_features(tampered)
    pd.testing.assert_frame_equal(a.loc[:day_t, XGB_FEATURES], b.loc[:day_t, XGB_FEATURES])


@pytest.mark.parametrize("name", MODEL_REGISTRY)
def test_predictions_up_to_t_ignore_data_from_t(raw, tampered, name):
    day_t = raw.index[T]
    predict = MODEL_REGISTRY[name]
    a = predict(add_features(raw.copy())).loc[:day_t]
    b = predict(add_features(tampered)).loc[:day_t]
    assert not np.isnan(a.iloc[-1])
    pd.testing.assert_series_equal(a, b)


def test_z_score_is_scale_invariant(raw):
    """Same returns at a different price level must give the same Z-scores."""
    scaled = raw.assign(Close=raw["Close"] * 10)
    predict = MODEL_REGISTRY["SMA (Baseline)"]
    z = [detect_anomalies(d, predict(d))["z_score"] for d in map(add_features, (raw.copy(), scaled))]
    pd.testing.assert_series_equal(*z)


def test_sma_z_score_has_unit_std_on_random_walk():
    """On a driftless random walk the SMA residual, once rescaled, has a std close to 1."""
    rng = np.random.default_rng(1)
    n = 20_000
    walk = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), "Volume": 1.0})
    df = add_features(walk)
    name = "SMA (Baseline)"
    z = detect_anomalies(df, MODEL_REGISTRY[name](df), RESIDUAL_HORIZON_SCALE[name])["z_score"]
    assert z.std() == pytest.approx(1, abs=0.1)
