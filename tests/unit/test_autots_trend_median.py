"""The vectorised rolling median must give exactly what the python loop gave."""

import numpy as np
import pandas as pd
import pytest

from lightautoml.addons.autots.base import TrendModel


def make_model(window=10, rolling=4, threshold=0.3):
    return TrendModel(
        params={
            "trend": True,
            "trend_type": "rolling",
            "rolling_size": rolling,
            "detect_step_quantile": 0.05,
            "detect_step_window": window,
            "detect_step_threshold": threshold,
            "decompose_period": 12,
            "train_on_trend": False,
            "trend_size": 100,
        }
    )


def reference_detect_step(model, x):
    """The loop as it was before the change, kept here as the reference."""
    x_min, x_max = tuple(
        np.quantile(x, [model.params["detect_step_quantile"], 1 - model.params["detect_step_quantile"]])
    )
    x_range = x_max - x_min
    window = model.params["detect_step_window"]
    diff = np.zeros(len(x) - 2 * window)
    for i in range(len(x) - 2 * window):
        diff[i] = np.median(x[i + window : i + 2 * window]) - np.median(x[i : i + window])
    diff = np.abs(diff) / x_range
    diff = np.concatenate((diff[0] * np.ones(window), diff, diff[-1] * np.ones(window)))
    return np.any(diff > model.params["detect_step_threshold"])


def test_detect_step_matches_the_loop():
    rng = np.random.default_rng(42)
    cases = [
        np.ones(2000) * 5,
        rng.normal(size=2000),
        np.r_[np.zeros(1000), np.ones(1000) * 3],
        np.where(rng.random(2000) < 0.002, np.nan, rng.normal(size=2000)),
    ]
    for x in cases:
        for window in (10, 50, 100):
            for threshold in (0.05, 0.3):
                model = make_model(window=window, threshold=threshold)
                assert bool(model._detect_step(x)) == bool(reference_detect_step(model, x))


def test_rolling_median_matches_the_callback():
    rng = np.random.default_rng(42)
    values = np.where(rng.random(5000) < 0.001, np.nan, rng.normal(size=5000))
    frame = pd.DataFrame({"y": values})
    model = make_model(rolling=24)

    expected = frame["y"].rolling(24).apply(np.median)
    expected = expected.fillna(expected[~expected.isna()].values[0]).values
    got = model._get_rolling_median(frame, {"target": "y"})

    assert np.array_equal(expected, got, equal_nan=True)


def test_detect_step_keeps_float32_arithmetic():
    """float32 input must take the same branch as the old loop (regression)."""
    x = pd.Series(np.r_[np.full(100, -0.5), np.tile([0.5] + [0.2] * 9, 10)], dtype="float32")
    model = make_model(window=7, threshold=0.7)

    assert bool(model._detect_step(x)) == bool(reference_detect_step(model, x))


def test_detect_step_short_history_raises_value_error():
    model = make_model(window=7)
    x = np.arange(13, dtype="float64")

    with pytest.raises(ValueError):
        model._detect_step(x)
