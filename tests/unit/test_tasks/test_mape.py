"""Regression tests for MAPE with zero target values."""

import numpy as np
import pytest
import xgboost as xgb

from lightautoml.dataset.np_pd_dataset import NumpyDataset
from lightautoml.dataset.roles import NumericRole
from lightautoml.ml_algo.boost_lgbm import BoostLGBM
from lightautoml.ml_algo.boost_xgb import BoostXGB
from lightautoml.tasks import Task
from lightautoml.tasks.common_metric import mean_absolute_percentage_error
from lightautoml.validation.base import HoldoutIterator


@pytest.mark.parametrize("weights", [None, np.array([3.0, 0.0, 1.0, 2.0, 1.0])])
def test_mape_handles_zero_and_near_zero_targets(weights):
    """Use finite relative errors for zero, near-zero, and negative targets."""
    eps = np.finfo(np.float64).eps
    target = np.array([0.0, 0.0, -2.0, eps / 4, 4.0])
    predicted = np.array([0.0, 0.5, -1.0, 5 * eps / 4, 5.0])
    expected = np.average([0.0, 0.5 / eps, 0.5, 1.0, 0.25], weights=weights)
    task = Task("reg", metric="mape")
    dataset = NumpyDataset(predicted[:, None], ["prediction"], NumericRole(), task, target=target, weights=weights)

    assert not task.greater_is_better
    assert mean_absolute_percentage_error(target, predicted, sample_weight=weights) == pytest.approx(expected)
    assert task.get_dataset_metric()(dataset) == pytest.approx(-expected)


@pytest.mark.parametrize("algo_class", [BoostLGBM, BoostXGB])
@pytest.mark.parametrize("small_target", [0.0, np.finfo(np.float64).eps / 4])
def test_boosting_uses_finite_mape_for_early_stopping(algo_class, small_target):
    """Use the task's MAPE during validation and for model selection."""
    features = np.arange(60, dtype=np.float32).reshape(-1, 1)
    target = (features[:, 0] % 5) - 2
    target[target == 0] = small_target
    weights = np.linspace(1, 2, len(target), dtype=np.float32)
    task = Task("reg", metric="mape")
    train = NumpyDataset(features[:40], ["a"], NumericRole(), task, target=target[:40], weights=weights[:40])
    valid = NumpyDataset(features[40:], ["a"], NumericRole(), task, target=target[40:], weights=weights[40:])
    common_params = {"early_stopping_rounds": 2, "verbose_eval": 0}
    if algo_class is BoostLGBM:
        params = {**common_params, "num_trees": 5, "num_threads": 1, "min_data_in_leaf": 2}
    else:
        params = {**common_params, "n_estimators": 5, "nthread": 1}
    algo = algo_class(default_params=params)
    predictions = algo.fit_predict(HoldoutIterator(train, valid))
    booster = algo.models[0]

    if algo_class is BoostLGBM:
        best_predictions = booster.predict(valid.data)
        assert booster.best_score["valid"].keys() == {"Opt metric"}
        best_score = booster.best_score["valid"]["Opt metric"]
    else:
        best_predictions = booster.predict(xgb.DMatrix(valid.data), iteration_range=(0, booster.best_iteration + 1))
        best_score = booster.best_score

    expected = task.metric_func(valid.target, best_predictions, sample_weight=valid.weights)
    assert np.isfinite(algo.score(predictions))
    assert np.isfinite(best_score)
    assert best_score == pytest.approx(expected)


def test_xgboost_early_stopping_preserves_small_mape_improvements():
    """Use native MAPE when validation targets need no denominator clamp."""
    features = np.arange(256, dtype=np.float32).reshape(-1, 1) / 255
    target = 1_000_000 + 1.5 * features[:, 0]
    task = Task("reg", metric="mape")
    train = NumpyDataset(features[::2], ["a"], NumericRole(), task, target=target[::2])
    valid = NumpyDataset(features[1::2], ["a"], NumericRole(), task, target=target[1::2])
    algo = BoostXGB(
        default_params={
            "n_estimators": 40,
            "early_stopping_rounds": 5,
            "nthread": 1,
            "learning_rate": 0.1,
            "max_depth": 4,
            "reg_lambda": 0,
            "reg_alpha": 0,
            "subsample": 1,
            "colsample_bytree": 1,
            "verbose_eval": False,
        }
    )
    algo.fit_predict(HoldoutIterator(train, valid))
    booster = algo.models[0]
    dval = xgb.DMatrix(valid.data)
    first_pred = booster.predict(dval, iteration_range=(0, 1))
    best_pred = booster.predict(dval, iteration_range=(0, booster.best_iteration + 1))

    first_score = task.metric_func(valid.target, first_pred)
    assert 0 < booster.best_score < first_score < 5e-7
    assert booster.best_iteration > 0
    assert task.metric_func(valid.target, best_pred) < first_score
